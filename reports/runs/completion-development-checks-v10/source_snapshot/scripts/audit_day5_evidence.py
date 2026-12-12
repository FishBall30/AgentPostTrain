"""Read-only evidence audit of a formal Day 5 run; no network/model inference.

Reuses the source-verified business replay, but independently aggregates its
results and checks logs, messages, embeddings, assets and Git blobs. This is an
AI-assisted engineering audit, not human review or independent model retraining.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
LIVE = {'get_order', 'get_policy', 'check_inventory', 'quote_change', 'apply_change', 'get_change'}
MODELS = {
    'qwen': ('Qwen/Qwen2.5-1.5B-Instruct', '989aa7980e4cf806f80c7fef2b1adb7bc71aa306', 'apache-2.0'),
    'bge': ('BAAI/bge-small-zh-v1.5', '7999e1d3359715c523056ef9478215996d62a620', 'mit'),
}
WEIGHTS = {
    'qwen': 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee',
    'bge': '354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026',
}
ARMS = {
    'react_full': (False, 'full', False), 'plan_full': (True, 'full', False),
    'plan_window': (True, 'window', False), 'plan_summary': (True, 'summary', False),
    'plan_summary_bge': (True, 'summary', True),
}
DAY3 = ROOT / 'reports/runs/20261206T123429164852+0800-day3'
DAY4 = ROOT / 'reports/runs/20261207T122854613770+0800-day4'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024):
            value.update(block)
    return value.hexdigest()


def strict_json(text):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, 'duplicate JSON key')
            value[key] = item
        return value

    def constant(_):
        raise ValueError('nonfinite JSON constant')

    value = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    canonical(value)  # Also rejects exponent overflow such as 1e999.
    return value


def read_json(path):
    require(Path(path).stat().st_size <= 64 * 1024 * 1024, 'JSON input exceeds audit bound')
    return strict_json(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    require(Path(path).stat().st_size <= 64 * 1024 * 1024, 'JSONL input exceeds audit bound')
    rows = [strict_json(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]
    require(all(type(row) is dict for row in rows), 'JSONL must contain objects')
    return rows


def safe_path(base, name):
    require(type(name) is str and bool(name) and '\\' not in name, 'invalid relative path')
    relative = PurePosixPath(name)
    require(not relative.is_absolute() and '..' not in relative.parts and ':' not in name, 'unsafe evidence path')
    path = Path(base) / Path(*relative.parts)
    require(path.resolve().is_relative_to(Path(base).resolve()), 'evidence escapes directory')
    require(not path.is_symlink(), 'symlink evidence is not supported')
    return path


def directory_hashes(directory):
    return {path.relative_to(directory).as_posix(): sha(path)
            for path in sorted(Path(directory).rglob('*')) if path.is_file()}


def git(*arguments):
    result = subprocess.run(['git', *arguments], cwd=ROOT, capture_output=True, timeout=30, check=False)
    require(result.returncode == 0, 'Git read failed: ' + arguments[0])
    return result.stdout


def literal(path, name):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('missing source literal: ' + name)


def equivalent(left, right, message):
    require(digest(left) == digest(right), message)  # Preserve bool/int distinctions.


def rate(numerator, denominator):
    return {'numerator': numerator, 'denominator': denominator,
            'value': numerator / denominator if denominator else None,
            'undefined_reason': None if denominator else 'no_applicable_samples'}


def aggregate(rows):
    planning = [row for row in rows if row['difficulty'] == 3 and row['plan']['required_steps']]
    errors, issues = Counter(), Counter()
    for row in rows:
        errors.update(row['tool_errors_by_code'])
        issues.update(issue['code'] for issue in row['issues'])
    return {
        'tasks': len(rows),
        'tool_schema_rate': rate(sum(row['schema_valid_calls'] for row in rows), sum(row['tool_calls'] for row in rows)),
        'episode_success_rate': rate(sum(row['l2_pass'] for row in rows), len(rows)),
        'plan_milestone_rate': rate(sum(row['plan']['completed_steps'] for row in planning),
                                    sum(row['plan']['required_steps'] for row in planning)),
        'unfounded_argument_rate': rate(sum(row['unfounded_calls'] for row in rows),
                                       sum(row['provenance_checked_calls'] for row in rows)),
        'provenance_unscored_calls': sum(row['tool_calls'] - row['provenance_checked_calls'] for row in rows),
        'tool_error_counts': dict(sorted(errors.items())), 'issue_counts': dict(sorted(issues.items())),
    }


def observed_state(visible, pairs):
    """Reconstruct permitted summary facts from prior concrete messages only."""
    state = {'slots': deepcopy(visible['slots']), 'idempotency_key': visible['idempotency_key'],
             'observations': {}, 'pending_change': None,
             'sources': {'slots.' + key: {'role': 'user', 'source': 'initial_input'} for key in visible['slots']}}
    state['sources']['idempotency_key'] = {'role': 'user', 'source': 'initial_input'}
    for index, pair in enumerate(pairs):
        if len(pair) == 1:
            continue
        action, message = strict_json(pair[0]['content']), strict_json(pair[1]['content'])
        if message['kind'] == 'user_reply':
            for key, value in message['slots'].items():
                state['slots'][key] = value
                state['sources']['slots.' + key] = {'pair_index': index, 'role': 'user'}
            continue
        tool, response = message['tool'], message['response']
        state['observations'][tool] = response
        state['sources']['observations.' + tool] = {'pair_index': index, 'role': 'tool'}
        pending = state['pending_change']
        if pending is not None and response['ok'] is True:
            matches = (tool == 'apply_change' and digest(action['arguments']) == digest(pending['arguments']))
            if tool == 'get_change':
                matches = all(key in pending['arguments'] and
                              digest(pending['arguments'][key]) == digest(response['data'].get(key))
                              for key in ('order_id', 'quote_id'))
            if matches:
                state['pending_change'] = None
                state['pending_resolution'] = {'pair_index': index, 'tool': tool,
                                               'matches_pending_pair': pending['pair_index']}
        if (tool == 'apply_change' and response['ok'] is False and
                response['error']['code'] == 'EXECUTION_UNKNOWN' and state['pending_change'] is None):
            state['pending_change'] = {'arguments': action['arguments'], 'response': response, 'pair_index': index}
    return state


def check_messages(episode, task, schemas, protocol, phase_instructions, retrieval_enabled=False):
    """Exact public-prefix/suffix checks, without keyword-based leakage guesses."""
    require(type(phase_instructions) is dict and
            set(phase_instructions) == {'plan', 'execute_planned', 'execute_direct'} and
            all(type(value) is str and bool(value) for value in phase_instructions.values()),
            'invalid public phase instruction literal')
    visible = deepcopy(task['visible'])
    pairs, plan, completed, pending, action = [], [], set(), None, None
    replies = [event for event in episode['trajectory']['events'] if event['role'] == 'user']
    reply_cursor, requests = 0, 0
    assistant_events = [event for event in episode['trajectory']['events'] if event['role'] == 'assistant']
    assistant_cursor = 0
    tool_events = [event for event in episode['trajectory']['events'] if event['role'] == 'tool']
    tool_cursor = 0
    config = episode['config']
    for entry in episode['runtime_trace']:
        kind = entry['type']
        if kind == 'plan':
            equivalent(entry['steps'], action['steps'], 'plan trace differs from model output')
            plan = entry['steps']
        elif kind == 'model':
            request, phase = entry['request'], entry['phase']
            require(phase in {'plan', 'execute'} and type(config['planner']) is bool,
                    'invalid public response phase or planner setting')
            require(phase != 'plan' or config['planner'], 'direct mode cannot request a plan')
            instruction_key = ('plan' if phase == 'plan' else
                               'execute_planned' if config['planner'] else 'execute_direct')
            tools = request['tools']
            names = [item['function']['name'] for item in tools]
            require(len(names) == len(set(names)) and set(names) <= LIVE, 'untrusted or duplicate tool')
            equivalent(tools, [schemas[name] for name in names], 'tool schema changed in prompt')
            if retrieval_enabled:
                retrieval = episode['retrieval_calls'][requests]
                query = visible['instruction']
                if phase == 'execute' and plan:
                    query += '\n' + '\n'.join(step['goal'] + ' ' + step['tool'] for step in plan
                                              if step['step_id'] not in completed and set(step['depends_on']) <= completed)
                require(retrieval['query'] == query, 'retrieval query includes unobserved/private input')
                equivalent(names, retrieval['selected_executable'], 'retrieved tools differ from model request')
            else:
                equivalent(names, list(schemas), 'non-retrieval arm changed available tools')
            expected = [{'role': 'system', 'content': protocol + '\n可信工具定义：' + canonical(tools) +
                         '\n本次响应约束：' + phase_instructions[instruction_key]},
                        {'role': 'user', 'content': canonical(visible)}]
            retained = pairs if config['memory_mode'] == 'full' else pairs[-config['window_pairs']:]
            dropped = len(pairs) - len(retained)
            if config['memory_mode'] == 'summary' and dropped:
                expected.append({'role': 'user', 'content': canonical({'kind': 'observed_state_summary',
                    'data_only': True, 'state': observed_state(visible, pairs), 'dropped_pairs': dropped})})
            expected.extend(message for pair in retained for message in pair)
            expected.append({'role': 'user', 'content': canonical({
                'kind': 'runtime_plan_state', 'data_only': True, 'phase': phase,
                'planner_enabled': config['planner'], 'plan': plan, 'completed_step_ids': sorted(completed),
                'pending_clarification': pending, 'remaining_execute_steps': config['max_steps'] - entry['step_index'],
                'max_plan_steps': config['max_plan_steps'], 'direct_mode_step_id': None if config['planner'] else 'direct'})})
            equivalent(request['messages'], expected, 'request includes unobserved/altered history or metadata')
            requests += 1
            action = entry.get('response')
            recorded = False
            if phase == 'execute' and type(action) is dict:
                event = {'role': 'assistant', **action}
                if action.get('kind') == 'tool_call':
                    event.pop('step_id', None)
                if assistant_cursor < len(assistant_events) and digest(event) == digest(assistant_events[assistant_cursor]):
                    recorded = True
                    assistant_cursor += 1
            # Invalid model JSON/actions legitimately stop before an event is
            # accepted. Do not invent a reply or crash while auditing a failure.
            if recorded and action.get('kind') == 'clarify':
                assistant = {'role': 'assistant', 'content': canonical(action)}
                pair = [assistant]
                pending = action.get('requested_slots')
                if reply_cursor < len(replies):
                    actual = replies[reply_cursor]
                    if set(actual['slots']) == set(pending):
                        authorized = task['private']['user_replies'][reply_cursor]
                        equivalent({'text': actual['text'], 'slots': actual['slots']},
                                   {key: authorized[key] for key in ('text', 'slots')}, 'reply differs from authorized harness response')
                        pair.append({'role': 'user', 'content': canonical({'kind': 'user_reply',
                                     'text': actual['text'], 'slots': actual['slots']})})
                        reply_cursor += 1
                        pending = None
                pairs.append(pair)
            elif recorded and action.get('kind') == 'final':
                pairs.append([{'role': 'assistant', 'content': canonical(action)}])
        elif kind == 'tool':
            require(type(action) is dict and action.get('kind') == 'tool_call', 'tool without model action')
            equivalent({key: entry[key] for key in ('tool', 'arguments')},
                       {key: action[key] for key in ('tool', 'arguments')}, 'tool differs from requested action')
            equivalent({'role': 'tool', 'tool': entry['tool'], 'response': entry['response']},
                       tool_events[tool_cursor], 'tool trace differs from actual trajectory')
            tool_cursor += 1
            pairs.append([{'role': 'assistant', 'content': canonical(action)},
                          {'role': 'user', 'content': canonical({'kind': 'tool_observation',
                           'tool': entry['tool'], 'response': entry['response']})}])
            if config['planner'] and entry['response']['ok']:
                completed.add(entry['step_id'])
    require(tool_cursor == len(tool_events), 'unaccounted tool observation')
    require(reply_cursor == len(replies), 'unaccounted user reply')
    require(assistant_cursor == len(assistant_events), 'unaccounted assistant event')
    if retrieval_enabled:
        extra = len(episode['retrieval_calls']) - requests
        require(extra == 0 or (extra == 1 and episode['stop_reason'] in
                              {'retrieval_error', 'retrieval_invalid', 'prompt_size_limit'}),
                'retrieval/model request counts differ')
    return requests


class Audit:
    def __init__(self, run_path, output):
        self.run_path, self.output = run_path, output
        self.folder = run_path.parent
        self.run = read_json(run_path)
        self.inference = read_json(self.folder / 'inference/run.json')
        self.source = read_json(self.folder / 'source_manifest.json')
        self.config = read_json(self.folder / 'inference/config.json')
        self.source_verified = False
        self.episodes = {}

    def formal_identity(self):
        run, inference = self.run, self.inference
        require(run['status'] == inference['status'] == 'completed' and run['exit_code'] == inference['exit_code'] == 0, 'not a completed run')
        require(run['working_tree_clean'] is True and run['source_unchanged_during_run'] is True, 'formal clean source gate failed')
        require(run['source_snapshot_path'] is None and run['checks_only'] is False, 'development or checks-only run')
        require(run['evaluation_split'] == inference['split'] == 'test' and run['limit'] == inference['limit'] == 0, 'not the full test protocol')
        for record in (run, inference, self.config):
            require(record['training_performed'] is False and record['vllm_served'] is False, 'unsupported training/serving claim')
        require(run['model_inference_performed'] is True and inference['model_inference_performed'] is True, 'no recorded model inference')
        require(inference['backend_kind'] == 'transformers', 'this audit requires local verified CUDA inference')
        equivalent(run['inference_summary'], inference, 'recorder inference copy differs')
        start, end = datetime.fromisoformat(run['started_at']), datetime.fromisoformat(run['finished_at'])
        require(start.tzinfo is not None and end.tzinfo is not None and start <= end, 'invalid run timestamps')
        return {'run_id': run['run_id'], 'code_commit': run['code_commit'], 'training_performed': False, 'vllm_served': False}

    def source_identity(self):
        commit = self.run['code_commit']
        require(re.fullmatch('[0-9a-f]{40}', commit) is not None, 'invalid commit SHA')
        require(git('cat-file', '-t', commit).strip() == b'commit', 'source is not a Git commit')
        names = git('ls-tree', '-r', '--name-only', '-z', commit).decode('utf-8').split('\0')
        expected = {name for name in names if name and not name.startswith('reports/')}
        require(set(self.source) == expected, 'source manifest differs from complete A tree')
        differences = []
        for name, expected_hash in self.source.items():
            path = safe_path(ROOT, name)
            require(hashlib.sha256(git('show', commit + ':' + name)).hexdigest() == expected_hash, 'A blob hash mismatch: ' + name)
            if not path.is_file() or sha(path) != expected_hash:
                differences.append(name)
        executable_changes = [name for name in differences if name.endswith(('.py', '.json', '.txt')) and
                              name.startswith(('src/', 'scripts/', 'tests/', 'configs/', 'requirements/', 'data/'))]
        require(not executable_changes, 'current executable/config inputs differ from A: ' + ', '.join(executable_changes))
        self.source_verified = True
        return {'verified_git_blobs': len(self.source), 'current_nonexecuting_differences': differences}

    def artifact_integrity(self):
        expected = self.run['artifacts_sha256']
        actual = directory_hashes(self.folder)
        actual.pop('run.json', None)
        actual = {name: value for name, value in actual.items() if not name.startswith('source_snapshot/')}
        for name in expected:
            safe_path(self.folder, name)
        equivalent(actual, expected, 'recorded artifact bytes/set changed')
        return {'files': len(actual)}

    def steps_and_logs(self):
        steps = self.run['steps']
        expected = ['tests', 'day2_demo', 'day3_regression', 'day4_preparation']
        if self.run['environment']['os'].startswith('Windows'):
            expected.append('vllm_platform_preflight')
        expected += ['inference', 'scaffold']
        require([step['name'] for step in steps] == expected, 'missing/reordered/duplicate steps')
        for step in steps:
            code = 3 if step['name'] == 'vllm_platform_preflight' else 0
            require(step['exit_code'] == step['expected_exit'] == code and step['passed'] is True, 'step exit mismatch')
            require(type(step['command']) is list and step['command'], 'missing actual command')
            for stream in ('stdout_path', 'stderr_path'):
                require(safe_path(self.folder, step[stream]).is_file(), 'missing raw stream')
            if step['name'] == 'vllm_platform_preflight':
                state = read_json(self.folder / step['stdout_path'])
                require(state['status'] == 'blocked' and state['server_started'] is False, 'vLLM block misreported')
        stderr = (self.folder / steps[0]['stderr_path']).read_text(encoding='utf-8')
        matches = re.findall(r'Ran (\d+) tests? in', stderr)
        require(len(matches) == 1 and int(matches[0]) == steps[0]['tests_run'] > 0 and re.search(r'^OK\s*$', stderr, re.M), 'test count/status differs')
        scaffold = read_json(self.folder / 'scaffold.stdout.txt')
        require(scaffold['status'] == 'passed' and scaffold['errors'] == [], 'scaffold did not pass')
        demo = read_json(self.folder / 'day2_demo.stdout.txt')
        require(demo['passed'] is True and len(demo['scenarios']) == 4 and all(s['passed'] is True for s in demo['scenarios']), 'Day2 regression failed')
        return {'tests': int(matches[0]), 'steps': len(steps), 'scaffold_links': scaffold['local_links_checked']}

    def day3_regression(self):
        old, new = DAY3 / 'dataset', self.folder / 'day3_regression'
        expected = read_json(DAY3 / 'run.json')['artifacts_sha256']
        equivalent(directory_hashes(old), expected, 'historical Day3 bytes changed')
        actual = directory_hashes(new)
        require(set(actual) == set(expected), 'Day3 artifact set changed')
        require(all(actual[name] == expected[name] for name in expected if name != 'summary.json'), 'Day3 non-summary bytes changed')
        left, right = read_json(old / 'summary.json'), read_json(new / 'summary.json')
        left.pop('source_sha256')
        provenance = right.pop('source_sha256')
        equivalent(left, right, 'Day3 behavior changed')
        equivalent(provenance, {name: value for name, value in self.source.items()
                               if name.startswith(('src/', 'scripts/')) and name.endswith('.py')}, 'Day3 new source provenance differs')
        return {'unchanged_files': len(expected) - 1, 'summary_behavior_identical': True}

    def day4_regression(self):
        actual = directory_hashes(self.folder / 'day4_regression')
        equivalent(actual, directory_hashes(DAY4 / 'dataset'), 'Day4 preparation differs')
        require(len(actual) == 11 and self.run['day4_regression']['byte_identical_files'] == 11, 'unexpected Day4 count')
        return {'byte_identical_files': len(actual)}

    def assets_and_cuda(self):
        local = {}
        for name, (model_id, revision, license_id) in MODELS.items():
            manifest_path = ROOT / f'data/manifests/day5_{name}.json'
            manifest = read_json(manifest_path)
            require((manifest['model_id'], manifest['revision'], manifest['license']) == (model_id, revision, license_id), 'unpinned asset identity')
            expected = {entry['path']: entry['sha256'] for entry in manifest['files']}
            require(len(expected) == len(manifest['files']) and 'model.safetensors' in expected, 'invalid asset allowlist')
            require(expected['model.safetensors'] == WEIGHTS[name], 'unexpected pinned model weights')
            identity = {'model_id': model_id, 'revision': revision, 'license': license_id,
                        'files_sha256': expected, 'manifest_sha256': sha(manifest_path)}
            equivalent(identity, self.inference['assets'][name], 'inference asset identity differs')
            require(self.inference[name + '_assets_unchanged'] is True, 'asset changed during inference')
            folder = ROOT / 'artifacts/models' / name
            local[name] = {'available': folder.exists(), 'verified_files': 0}
            if folder.exists():
                require({path.name for path in folder.iterdir()} == set(expected), 'unmanifested model content')
                for entry in manifest['files']:
                    path = safe_path(folder, entry['path'])
                    require(path.is_file() and path.stat().st_size == entry['size_bytes'] and sha(path) == entry['sha256'], 'local asset hash/size mismatch')
                local[name]['verified_files'] = len(expected)
        metadata = self.inference['qwen_backend']
        require(metadata['loaded'] is True and metadata['device'] == 'cuda' and metadata['precision'] == 'bfloat16', 'CUDA model was not loaded')
        require(metadata['model'] == MODELS['qwen'][0] and metadata['revision'] == MODELS['qwen'][1], 'backend model identity differs')
        require(metadata['backend'] == 'transformers_local_cuda' and metadata['do_sample'] is False, 'unsupported model backend/decoding')
        require(metadata['runtime']['cuda'] and metadata['runtime']['device_name'], 'missing actual CUDA runtime')
        require(all(metadata['runtime'][key] == [] for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys')), 'Qwen weights did not fully load')
        require(metadata['seed'] == self.config['seed'] and metadata['max_new_tokens'] == self.config['max_new_tokens'] and
                metadata['max_context_tokens'] == self.config['max_context_tokens'], 'Qwen decoding config differs')
        bge = self.inference['bge_backend']
        require((bge['model_id'], bge['revision']) == MODELS['bge'][:2], 'BGE model identity differs')
        require(bge['device'] == 'cuda' and bge['dtype'] == 'float32' and bge['dimension'] == 512,
                'BGE device/precision/dimension differs')
        require(bge['training'] is False and bge['attention'] == 'eager' and bge['pooling'] == 'normalized CLS', 'BGE execution scope differs')
        require(all(type(value) is int and value == 0 for value in bge['loading_info'].values()) and len(bge['loading_info']) == 4,
                'BGE checkpoint did not fully load')
        return {'local_assets': local, 'cuda_device': metadata['runtime']['device_name'], 'scope': 'byte verification, no forward'}

    def complete_task_matrix(self):
        require(self.source_verified, 'source check required before project imports')
        sys.path.insert(0, str(ROOT / 'src'))
        from agentposttrain.tasks import validate_splits
        source = DAY3 / 'dataset/tasks.private.jsonl'
        expected = read_json(ROOT / 'data/manifests/day4_inputs.json')['files']['tasks.private.jsonl']['sha256']
        require(sha(source) == self.inference['task_source_sha256'] == expected, 'task source hash differs')
        all_tasks = read_jsonl(source)
        validate_splits(all_tasks)
        self.tasks = [task for task in all_tasks if task['split'] == 'test']
        ids = [task['task_id'] for task in self.tasks]
        require(len(ids) == len(set(ids)) == 12, 'expected exactly 12 frozen test tasks')
        equivalent(ids, self.inference['task_ids'], 'task order/subset changed')
        equivalent(self.config, read_json(ROOT / 'configs/day5.json'), 'executed config differs')
        require(set(self.inference['arms']) == set(ARMS), 'missing/extra arms')
        require(len(self.config['arms']) == 5, 'arm config count differs')
        require({arm['name'] for arm in self.config['arms']} == set(ARMS), 'arm config names differ')
        for arm in self.config['arms']:
            name = arm['name']
            require((arm['planner'], arm['memory_mode'], arm['retrieval']) == ARMS[name], 'arm definition changed')
            folder = self.folder / 'inference' / name
            candidates = read_jsonl(folder / 'trajectories.jsonl')
            require([candidate['task_id'] for candidate in candidates] == ids, 'arm omitted/duplicated/reordered a task')
            require(len({candidate['trajectory_id'] for candidate in candidates}) == 12, 'duplicate trajectory ID')
            episodes = [read_json(folder / (identity + '.json')) for identity in ids]
            require({path.name for path in folder.iterdir()} == {identity + '.json' for identity in ids} | {'evaluation.json', 'trajectories.jsonl'}, 'unexpected episode file set')
            for task, candidate, episode in zip(self.tasks, candidates, episodes):
                equivalent(candidate, episode['trajectory'], 'episode/trajectory mismatch')
                require(episode['task_sha256'] == digest(task) and candidate['producer'] == 'external_candidate', 'task/producer mismatch')
                equivalent(episode['config'], {'planner': arm['planner'], 'memory_mode': arm['memory_mode'],
                           'top_k': self.config['retrieval_top_k'], 'max_steps': self.config['max_steps'],
                           'max_plan_steps': self.config['max_plan_steps'],
                           'max_repeated_calls': self.config['max_repeated_calls'], 'window_pairs': 2}, 'episode config differs')
            self.episodes[name] = episodes
        return {'arms': 5, 'tasks_per_arm': 12, 'total_attempts': 60, 'all_failures_retained': True}

    def replay_and_metrics(self):
        require(self.source_verified and len(self.episodes) == 5, 'source/task checks required')
        from agentposttrain.replay import replay
        successes = {}
        for name, episodes in self.episodes.items():
            rows = [replay(task, episode['trajectory']) for task, episode in zip(self.tasks, episodes)]
            saved = read_json(self.folder / 'inference' / name / 'evaluation.json')
            equivalent(rows, saved['results'], 'fresh business replay differs: ' + name)
            total = aggregate(rows)
            equivalent(total, saved['overall'], 'independent overall aggregation differs')
            equivalent(total, self.inference['arms'][name]['metrics'], 'run summary metrics differ')
            for split in ('train', 'validation', 'test'):
                equivalent(aggregate([row for row in rows if row['split'] == split]), saved['by_split'][split], 'split aggregate differs')
            for family in sorted({task['scenario_family'] for task in self.tasks}):
                equivalent(aggregate([row for row in rows if row['scenario_family'] == family]), saved['by_family'][family], 'family aggregate differs')
            self.write(name + '.recomputed.json', {'results': rows, 'overall': total})
            successes[name] = total['episode_success_rate']
        return {'replayed_attempts': 60, 'successes': successes, 'shared_component': 'business replay only; aggregation independently implemented'}

    def backend_and_usage(self):
        calls_total, invalid_json = 0, 0
        for name, episodes in self.episodes.items():
            calls = []
            for episode in episodes:
                model_trace = [entry for entry in episode['runtime_trace'] if entry['type'] == 'model']
                require(len(model_trace) == len(episode['backend_calls']) == episode['model_calls'], 'model call count differs')
                for trace, call in zip(model_trace, episode['backend_calls']):
                    require(call['call_index'] == calls_total + len(calls), 'backend call index missing/repeated')
                    require(call['input_sha256'] == digest({**trace['request'], 'phase': trace['phase']}), 'backend request binding differs')
                    raw = call.get('raw_response')
                    parsed = None
                    if raw is not None:
                        require(type(raw) is str and hashlib.sha256(raw.encode('utf-8')).hexdigest() == call['response_sha256'], 'raw output hash differs')
                        try:
                            parsed = strict_json(raw)
                            require(type(parsed) is dict, 'model output is not an object')
                        except (ValueError, TypeError, RecursionError):
                            parsed = None
                            invalid_json += 1
                    if call['success'] is True:
                        require(parsed is not None and trace['status'] == 'received' and call['error_code'] is None, 'successful call has invalid raw JSON')
                        equivalent(parsed, trace['response'], 'raw output differs from action')
                    else:
                        require(trace['status'] == 'failed' and call['error_code'], 'backend failure was repaired or omitted')
                    usage = call.get('usage')
                    if usage is not None:
                        require(all(type(usage[key]) is int and usage[key] >= 0 for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')), 'invalid token units')
                        require(usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'], 'token sum differs')
                    require(type(call['latency_ms']) in (int, float) and call['latency_ms'] >= 0, 'invalid call latency')
                    calls.append(call)
            summary = self.inference['arms'][name]
            usages = [call.get('usage') for call in calls]
            complete = all(type(usage) is dict for usage in usages)
            require(summary['usage_complete'] is complete, 'unknown token usage treated as known')
            for key in ('prompt_tokens', 'completion_tokens'):
                expected = sum(usage[key] for usage in usages) if complete else None
                equivalent(summary[key], expected, 'aggregate tokens differ')
            require(summary['episodes'] == len(episodes) == 12 and summary['model_calls'] == len(calls), 'summary denominator differs')
            equivalent(summary['stop_reasons'], dict(Counter(episode['stop_reason'] for episode in episodes)), 'stop reasons differ')
            times = sorted(episode['wall_seconds'] for episode in episodes)
            require(all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in times), 'invalid wall seconds')
            equivalent(summary['episode_seconds_median'], statistics.median(times), 'median differs')
            equivalent(summary['episode_seconds_p95'], times[int((len(times) - 1) * .95)], 'declared p95 convention differs')
            calls_total += len(calls)
        require(calls_total > 0, 'no real model requests')
        return {'model_calls': calls_total, 'preserved_nonobject_or_invalid_json_outputs': invalid_json,
                'scope': 'saved raw/usage consistency, not independent tokenization or GPU regeneration'}

    def message_provenance(self):
        require(self.source_verified and len(self.episodes) == 5, 'source/task checks required')
        from agentposttrain.schema import tool_schemas
        schemas = {schema['function']['name']: schema for schema in tool_schemas()}
        protocol = literal(ROOT / 'src/agentposttrain/runtime.py', 'PROTOCOL')
        phase_instructions = literal(ROOT / 'src/agentposttrain/runtime.py', 'PHASE_INSTRUCTIONS')
        count = sum(check_messages(episode, task, schemas, protocol, phase_instructions,
                                   name == 'plan_summary_bge')
                    for name, episodes in self.episodes.items() for episode, task in zip(episodes, self.tasks))
        return {'requests_reconstructed': count, 'policy': 'exact public input and previously observed message reconstruction; no goal keyword blacklist'}

    def retrieval_geometry(self):
        require(self.source_verified, 'source check required')
        from agentposttrain.schema import tool_schemas
        folder = self.folder / 'inference'
        index = read_json(folder / 'retrieval_index.json')
        entries, vectors = index['entries'], index['vectors']
        require(len(entries) == len(vectors) == 54 and len({entry['tool_id'] for entry in entries}) == 54, 'catalog size/IDs differ')
        require({entry['tool_id'] for entry in entries if entry['executable'] is True} == LIVE, 'executable boundary differs')
        schemas = {schema['function']['name']: schema for schema in tool_schemas()}
        source = ROOT / 'src/agentposttrain/retrieval.py'
        core = literal(source, 'CORE_TEXT')
        topics = literal(source, 'DISCOVERY_TOPICS')
        expected_entries = [{'tool_id': name, 'text': name + ' ' + core[name],
                             'executable': True, 'schema': schema} for name, schema in schemas.items()]
        expected_entries.extend({'tool_id': name, 'text': name + ' ' + description,
                                 'executable': False, 'schema': None} for name, description in topics)
        equivalent(entries, expected_entries, 'catalog text/schema differs from frozen source')
        for entry in entries:
            require(type(entry['executable']) is bool, 'executable flag must be bool')
            equivalent(entry['schema'], schemas.get(entry['tool_id']), 'discovery document gained schema')
        require(index['catalog_sha256'] == digest(entries), 'catalog hash differs')
        dimension = len(vectors[0])
        require(dimension == self.inference['bge_backend']['dimension'] == 512, 'saved BGE dimension differs')

        def vector(value):
            require(type(value) is list and len(value) == dimension > 0, 'vector shape differs')
            require(all(type(x) in (int, float) and math.isfinite(x) for x in value), 'invalid vector')
            require(abs(math.hypot(*value) - 1) <= 1e-6, 'cosine input is not unit norm')

        for value in vectors:
            vector(value)

        def ranking(row):
            query = row['query_vector']
            vector(query)
            values = [{'tool_id': entry['tool_id'], 'score': sum(a*b for a, b in zip(query, item)),
                       'executable': entry['executable']} for entry, item in zip(entries, vectors)]
            ranked = sorted(values, key=lambda value: (-value['score'], value['tool_id']))[:self.config['retrieval_top_k']]
            require([value['tool_id'] for value in ranked] == [value['tool_id'] for value in row['ranked']], 'dot-product ranking differs')
            for actual, saved in zip(ranked, row['ranked']):
                require(abs(actual['score'] - saved['score']) <= 1e-12 and actual['executable'] is saved['executable'], 'retrieval score/flag differs')
            return ranked

        rows = read_jsonl(folder / 'retrieval_results.jsonl')
        frozen = literal(ROOT / 'src/agentposttrain/retrieval.py', 'RETRIEVAL_QUERIES')
        require(len(rows) == len(frozen) == 12, 'query set differs')
        hits = 0
        for row, (identity, query, relevant) in zip(rows, frozen):
            equivalent([row['id'], row['query'], row['expected']], [identity, query, relevant], 'frozen retrieval query/label differs')
            ranked = ranking(row)
            actual_hits = len(set(relevant) & {item['tool_id'] for item in ranked})
            require(row['hits'] == actual_hits and row['relevant'] == len(relevant), 'retrieval numerator/denominator differs')
            hits += actual_hits
        equivalent(self.inference['retrieval']['recall_at_k'], hits / 12, 'retrieval recall differs')
        episode_queries = 0
        for name, episodes in self.episodes.items():
            for episode in episodes:
                require(name == 'plan_summary_bge' or not episode['retrieval_calls'], 'retrieval used in a disabled arm')
                for row in episode['retrieval_calls']:
                    ranked = ranking(row)
                    require(row['k'] == self.config['retrieval_top_k'], 'retrieval k differs')
                    equivalent(row['selected_executable'], [item['tool_id'] for item in ranked if item['executable']], 'filter replenished or added a tool')
                    episode_queries += 1
        return {'catalog_documents': 54, 'executable_tools': 6, 'discovery_only_documents': 48,
                'dimension': dimension, 'benchmark_queries': 12, 'episode_queries': episode_queries, 'recall_at_k': hits / 12,
                'scope': 'saved vectors only; no new BGE forward or production generalization claim'}

    def write(self, name, value):
        with (self.output / name).open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Formal record_day5 run.json, or its directory.')
    parser.add_argument('--output', type=Path, required=True, help='New audit directory; never overwritten.')
    args = parser.parse_args()
    run_path = args.run.resolve()
    if run_path.is_dir():
        run_path /= 'run.json'
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(run_path.parent):
        parser.error('output must be a new directory outside the input run')
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    checks = []
    result = {'schema_version': 1, 'status': 'running', 'started_at': started,
              'run_path': str(run_path), 'audit_script_sha256': sha(__file__), 'checks': checks,
              'human_review': False, 'model_inference_performed': False, 'network_used': False,
              'scope': 'source/byte/protocol/metric audit; shared business replay; no training, clone or GPU rerun'}
    try:
        audit = Audit(run_path, output)
        initial = directory_hashes(run_path.parent)
        initial_source = {name: sha(safe_path(ROOT, name)) for name in audit.source if safe_path(ROOT, name).is_file()}
        names = ['formal_identity', 'source_identity', 'artifact_integrity', 'steps_and_logs',
                 'day3_regression', 'day4_regression', 'assets_and_cuda', 'complete_task_matrix',
                 'replay_and_metrics', 'backend_and_usage', 'message_provenance', 'retrieval_geometry']
        for name in names:
            entry = {'name': name}
            try:
                entry.update(passed=True, details=getattr(audit, name)())
            except Exception as error:
                entry.update(passed=False, error_type=type(error).__name__, error=str(error))
            checks.append(entry)
            print(name + ': ' + ('passed' if entry['passed'] else 'FAILED'), flush=True)
        final_source = {name: sha(safe_path(ROOT, name)) for name in audit.source if safe_path(ROOT, name).is_file()}
        checks.append({'name': 'input_unchanged',
                       'passed': directory_hashes(run_path.parent) == initial and initial_source == final_source})
        result['code_commit'] = audit.run['code_commit']
    except Exception as error:
        checks.append({'name': 'load_inputs', 'passed': False, 'error_type': type(error).__name__, 'error': str(error)})
    result.update(status='completed' if all(entry['passed'] for entry in checks) else 'failed',
                  exit_code=0 if all(entry['passed'] for entry in checks) else 1,
                  checks_passed=sum(entry['passed'] for entry in checks), checks_total=len(checks),
                  finished_at=datetime.now(timezone.utc).isoformat())
    with (output / 'audit_result.json').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (output / 'audit_script.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'status': result['status'], 'checks_passed': result['checks_passed'],
                      'checks_total': result['checks_total'], 'result': str(output / 'audit_result.json')}))
    return result['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
