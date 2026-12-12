"""Split-safe union of authentic serial, parallel and no-tool candidates.

Candidate identity is (original task_id, variant). Shared fixtures in one split
are not independent tasks. Historical source changes retain their own rejection
category. This module runs no model and never imports caller-supplied code.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from .completion_clean import conversation, encode_chat, normalize, parse_judgement
from .completion_evidence import action_structure_valid, read_jsonl
from .completion_tasks import canonical, digest, generate_tasks, validate_splits
from .historical_replay import CommittedRun, SamplingEvidence
from .parallel_replay import replay_parallel, digest as parallel_digest
from .no_tool import (CONTRACT as NO_TOOL_CONTRACT, generate_no_tool_tasks, validate_no_tool_tasks,
                     replay_no_tool, no_tool_conversation)

SERIAL = "serial_dialogue"
PARALLEL = "parallel_order_shipping_payment"
NO_TOOL = "no_tool_terminal"


def candidate_id(task, variant):
    if variant not in (SERIAL, PARALLEL, NO_TOOL):
        raise ValueError("unknown candidate variant")
    return task["task_id"] + "::" + variant


def validate_candidates(candidates, *, require_complete=False):
    if not candidates:
        raise ValueError("nonempty candidate collection required")
    identities, tasks, variants = set(), {}, {v: {"train": [], "validation": []} for v in (SERIAL, PARALLEL, NO_TOOL)}
    for item in candidates:
        task, variant = item["task"], item["variant"]
        cid = candidate_id(task, variant)
        if item["candidate_id"] != cid or cid in identities or task["split"] not in ("train", "validation"):
            raise ValueError("duplicate candidate or invalid non-test identity")
        identities.add(cid)
        previous = tasks.get(task["task_id"])
        if previous is not None and digest(previous) != digest(task):
            raise ValueError("same original task identity has different fixture or split")
        tasks[task["task_id"]] = task
        variants[variant][task["split"]].append(task)
    commerce = [task for task in tasks.values() if task["schema_version"] == "completion-task-v1"]
    no_tool = [task for task in tasks.values() if task["schema_version"] == "completion-no-tool-task-v1"]
    if len(commerce) + len(no_tool) != len(tasks):
        raise ValueError("unknown union task schema")
    if any((item["variant"] == NO_TOOL) != (item["task"]["schema_version"] == "completion-no-tool-task-v1") for item in candidates):
        raise ValueError("task schema and candidate variant disagree")
    validate_splits(commerce)
    validate_no_tool_tasks(no_tool)
    if {t["group_id"] for t in commerce} & {t["group_id"] for t in no_tool}:
        raise ValueError("no-tool accounts must be independent of commerce accounts")
    if require_complete:
        planned = generate_tasks()
        for split in ("train", "validation"):
            expected = {t["task_id"]: digest(t) for t in planned if t["split"] == split}
            actual = {t["task_id"]: digest(t) for t in variants[SERIAL][split]}
            if actual != expected:
                raise ValueError("all exact frozen 1500 train and 100 validation serial tasks required")
            parallel_expected = [t for t in planned if t["split"] == split and t["family"] == "order"][:8]
            if {t["task_id"]: digest(t) for t in variants[PARALLEL][split]} != {t["task_id"]: digest(t) for t in parallel_expected}:
                raise ValueError("all exact fixed eight parallel variants per split required")
            no_tool_expected = [t for t in generate_no_tool_tasks() if t["split"] == split]
            if {t["task_id"]: digest(t) for t in variants[NO_TOOL][split]} != {t["task_id"]: digest(t) for t in no_tool_expected}:
                raise ValueError("all exact fixed sixteen/eight no-tool teacher candidates required")
    return {"candidate_count": len(candidates), "unique_source_tasks": len(tasks),
            "variant_counts": {variant: {split: len(rows) for split, rows in splits.items()} for variant, splits in variants.items()},
            "shared_source_task_count": len(candidates) - len(tasks),
            "identity_rule": "original task_id plus explicit variant; repeated variants share a fixture only within their original split"}


def verify_teacher_identity(model, manifest):
    expected = {"model_id": manifest["model_id"], "revision": manifest["revision"],
                "files_sha256": {row["path"]: row["sha256"] for row in manifest["files"]}}
    if any(model.get("assets", {}).get(k) != v for k, v in expected.items()):
        raise ValueError("teacher assets differ from pinned base Qwen7B")
    health = model.get("server_identity")
    if (type(health) is not dict or health.get("status") != "ready" or health.get("assets") != expected
            or model.get("adapter_files_sha256") != {} or health.get("adapter_files_sha256") != {}):
        raise ValueError("actual base vLLM teacher identity required")
    if health.get("identity_sha256") != digest({k: v for k, v in health.items() if k not in {"status", "identity_sha256"}}):
        raise ValueError("teacher server identity digest mismatch")
    return health["identity_sha256"]


def verify_serial_tokens(row, tokenizer, identity):
    """Recompute actual input token hash and output decoding for exportable rows."""
    for event in row["events"]:
        meta = event["model_metadata"]
        raw = meta["server_response"]
        ids = meta["output_ids"]
        if (not ids or type(ids) is not list or any(type(t) is not int for t in ids)
                or meta["finish_reason"] != "stop" or ids[-1] != tokenizer.eos_token_id
                or tokenizer.eos_token_id in ids[:-1] or raw["identity_sha256"] != identity):
            raise ValueError("serial export lacks actual stopped token evidence")
        if (meta["text"] != event["raw_response"] or tokenizer.decode(ids[:-1], skip_special_tokens=False) != meta["text"]
                or tokenizer.decode(ids, skip_special_tokens=False) != meta["raw_generated_text"]
                or raw["raw_text"] != meta["raw_generated_text"]):
            raise ValueError("serial raw response/token decoding mismatch")
        prompt = tokenizer.apply_chat_template(event["messages"], tokenize=True, return_dict=False, add_generation_prompt=True)
        for key in ("output_ids", "input_tokens", "output_tokens", "finish_reason", "temperature"):
            if canonical(raw[key]) != canonical(meta[key]):
                raise ValueError("serial server response metadata mismatch")
        if (len(ids) != meta["output_tokens"] or len(prompt) != meta["input_tokens"]
                or digest(prompt) != raw["prompt_ids_sha256"] or len(ids) > raw["max_new_tokens"]):
            raise ValueError("serial input/output token count or hash mismatch")


def load_serial_candidates(root, folder, tokenizer, manifest, *, allow_partial=False):
    evidence = SamplingEvidence(root, folder, allow_partial=allow_partial)
    identity = verify_teacher_identity(evidence.run["model"], manifest)
    unused_tasks, unchanged, deltas = evidence.partition()
    kept = {r["task_id"] for r in unchanged}
    changed = {r["task_id"]: r for r in deltas}
    result = []
    for task, row in zip(evidence.tasks, evidence.records):
        item = {"candidate_id": candidate_id(task, SERIAL), "task": task, "variant": SERIAL,
                "source_run_sha256": evidence.binding["run_sha256"], "record_sha256": digest(row),
                "record": row, "l1_pass": None, "l2_pass": False, "initial_stage": None,
                "assistant_text": "\n".join(e["raw_response"] for e in row["events"]),
                "judge_payload": {"request": task["visible"], "events": [
                    {key: event[key] for key in ("action", "tool_response", "user_reply", "user_update") if key in event}
                    for event in row["events"]]}}
        if task["task_id"] in changed:
            item.update(initial_stage="NEW_CONTRACT_REJECTION", contract_delta=changed[task["task_id"]])
        elif task["task_id"] in kept:
            item["l1_pass"] = bool(row["events"]) and all(action_structure_valid(e, row["tools"]) for e in row["events"])
            if not item["l1_pass"]:
                item["initial_stage"] = "L1_STRUCTURE"
            elif not row["evaluation"]["success"]:
                item["initial_stage"] = "L2_EXECUTION_OR_FACTS"
            else:
                verify_serial_tokens(row, tokenizer, identity)
                item.update(l2_pass=True, conversation=conversation(task, row))
        else:
            raise ValueError("historical partition lost an input")
        result.append(item)
    return result, evidence


def load_parallel_candidates(root, folder, tokenizer, manifest):
    evidence = CommittedRun(root, folder)
    identity = verify_teacher_identity(evidence.run["model"], manifest)
    tasks = read_jsonl(Path(folder) / "source_tasks.private.jsonl")
    if (len(tasks) != evidence.run["task_count"] or digest(tasks) != evidence.run["source_task_manifest_sha256"]
            or {t["split"] for t in tasks} != {evidence.run["split"]}):
        raise ValueError("parallel source task manifest changed")
    paths = sorted((Path(folder) / "episodes").glob("*.json"))
    if len(paths) != len(tasks):
        raise ValueError("all fixed parallel candidates must be retained, including failures")
    result = []
    for task, path in zip(tasks, paths):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("schema_version") != "parallel-read-episode-v2":
            raise ValueError("primary parallel cleaning requires frozen v2 prompt records; v1 train attempts are development evidence only")
        if (row.get("task_id") != task["task_id"] or row.get("split") != task["split"]
                or row.get("source_task_sha256") != digest(task)):
            raise ValueError("parallel candidate/task ordering or identity mismatch")
        for call in row.get("model_calls", []):
            for raw in call.get("raw_engine_response", []):
                if raw.get("server_response", {}).get("identity_sha256") != identity:
                    raise ValueError("parallel model response server identity drift")
        replay = replay_parallel(task, row, expected_record_sha256=parallel_digest(row),
                                 tokenizer=tokenizer, model_provenance_verified=True)
        # Genuine failed attempts remain failures. A claimed completed row that
        # cannot replay is an integrity error, not a silently dropped sample.
        if row.get("status") == "completed" and not replay["consistent"]:
            raise ValueError("completed parallel record does not independently replay: " + str(replay["reason_codes"]))
        stage = None if replay["eligible_for_sft"] else ("L1_STRUCTURE" if not replay["l1_pass"] else "L2_EXECUTION_OR_FACTS")
        result.append({"candidate_id": candidate_id(task, PARALLEL), "task": task, "variant": PARALLEL,
            "source_run_sha256": evidence.binding["run_sha256"], "record_sha256": parallel_digest(row),
            "record": row, "l1_pass": replay["l1_pass"], "l2_pass": replay["l2_pass"], "initial_stage": stage,
            "parallel_replay": replay,
            "assistant_text": "\n".join(output["text"] for call in row.get("model_calls", []) for output in call.get("raw_engine_response", [])),
            "judge_payload": {"request": row["public_input"], "actual_model_outputs": [
                [out["text"] for out in call.get("raw_engine_response", [])] for call in row["model_calls"]],
                "actual_read_observations": [{k: result[k] for k in ("tool", "arguments", "response")}
                    for result in (row.get("batch") or {}).get("results", []) if result.get("status") == "completed"]}})
    evidence.verify_current_bytes()
    return result, evidence


def load_no_tool_candidates(root, folder, tokenizer, manifest):
    evidence = CommittedRun(root, folder)
    run = evidence.run
    if (run.get("mode") != "teacher" or run.get("split") not in ("train", "validation")
            or run.get("temperature") != .7 or run.get("max_new_tokens") != 256
            or run.get("evaluation_contract") != NO_TOOL_CONTRACT):
        raise ValueError("fixed base no-tool teacher source required; heldout diagnostics cannot enter cleaning")
    identity = verify_teacher_identity(run["model"], manifest)
    tasks = read_jsonl(Path(folder) / "tasks.private.jsonl")
    expected = [t for t in generate_no_tool_tasks() if t["split"] == run["split"]]
    if len(tasks) != run["task_count"] or digest(tasks) != digest(expected) or digest(tasks) != run["task_manifest_sha256"]:
        raise ValueError("exact fixed no-tool task manifest changed")
    paths = sorted((Path(folder) / "episodes").glob("*.json"))
    if len(paths) != len(tasks):
        raise ValueError("all no-tool outcomes must remain in the denominator")
    result = []
    for task, path in zip(tasks, paths):
        row = json.loads(path.read_text(encoding="utf-8"))
        replay = replay_no_tool(task, row)
        if not replay["consistent"]:
            raise ValueError("no-tool raw record does not replay under the exact current contract")
        stage = None if replay["success"] else ("L1_STRUCTURE" if not replay["l1_action_valid"] else "L2_EXECUTION_OR_FACTS")
        item = {"candidate_id": candidate_id(task, NO_TOOL), "task": task, "variant": NO_TOOL,
            "source_run_sha256": evidence.binding["run_sha256"], "record_sha256": digest(row), "record": row,
            "l1_pass": replay["l1_action_valid"], "l2_pass": replay["success"], "initial_stage": stage,
            "assistant_text": "\n".join(e["raw_response"] for e in row["events"]),
            "judge_payload": {"request": task["visible"], "available_capabilities": "本地模拟订单换货与取消，无真实外部权限；取消必填order_id，换货必填order_id/target_sku/quantity；本轮仅前置判断不执行工具。公开策略拒绝码为UNSUPPORTED_OPERATION，不是工具观察；拒绝输出final/rejected，澄清输出ask且本轮立即结束。",
                "actual_model_outputs": [e["raw_response"] for e in row["events"]], "actual_tool_calls": 0, "actual_user_replies": 0}}
        if stage is None:
            verify_serial_tokens(row, tokenizer, identity)
            item["conversation"] = no_tool_conversation(task, row)
        result.append(item)
    evidence.verify_current_bytes()
    return result, evidence


def clean_union(candidates, vectors, judgements, *, threshold=.92, comparison_keys=None):
    validate_candidates(candidates)
    if type(threshold) not in (float, int) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("finite cosine threshold required")
    eligible = {c["candidate_id"] for c in candidates if c["initial_stage"] is None}
    if set(vectors) != eligible or set(judgements) != eligible:
        raise ValueError("one actual embedding and judge result for every L2-passing candidate required")
    if comparison_keys is not None and (set(comparison_keys) != eligible or any(
            type(value) is not str or not value for value in comparison_keys.values())):
        raise ValueError("one explicit nonempty behavior comparison key per L2-passing candidate required")
    representatives = {}
    decisions, accepted, dimension = [], [], None
    for item in sorted(candidates, key=lambda c: c["candidate_id"]):
        cid, split = item["candidate_id"], item["task"]["split"]
        decision = {"candidate_id": cid, "task_id": item["task"]["task_id"], "variant": item["variant"], "split": split,
                    "candidate_sha256": item["record_sha256"], "source_run_sha256": item["source_run_sha256"],
                    "accepted": False, "stage": item["initial_stage"], "l1_pass": item["l1_pass"], "l2_pass": item["l2_pass"],
                    "duplicate_of": None, "max_cosine": None}
        if "contract_delta" in item:
            decision["contract_delta"] = deepcopy(item["contract_delta"])
        if item["initial_stage"] is None:
            comparison_key = comparison_keys[cid] if comparison_keys is not None else "all"
            group = representatives.setdefault((split, comparison_key), [])
            if comparison_keys is not None:
                decision["comparison_key"] = comparison_key
            vector = normalize(vectors[cid])
            dimension = len(vector) if dimension is None else dimension
            if len(vector) != dimension:
                raise ValueError("embedding dimensions differ")
            best, previous_id = -1., None
            for previous, pv in group:
                score = max(-1., min(1., math.fsum(a * b for a, b in zip(vector, pv))))
                if score > best:
                    best, previous_id = score, previous
            decision["max_cosine"] = best if previous_id else None
            if previous_id and best > threshold:
                decision.update(stage="L3_BGE_SIMILARITY", duplicate_of=previous_id)
            else:
                group.append((cid, vector))
                judge = parse_judgement(judgements[cid])
                decision["judge"] = judge
                if judge["accept"]:
                    decision.update(stage="accepted", accepted=True)
                    accepted.append(item)
                else:
                    decision["stage"] = "L3_MODEL_JUDGE"
        decisions.append(decision)
    summary = {"input": len(candidates), "accepted": len(accepted), "cosine_threshold_strict_greater_than": threshold,
        "embedding_dimension": dimension, "deduplication": ("one deterministic greedy union per original split, sorted (task_id, variant); representatives fixed before judge" if comparison_keys is None else
            "split- and public-behavior-shape-local greedy, sorted (task_id, variant); representatives fixed before judge"),
        "judge_is_human_ground_truth": False, "new_contract_rejections": sum(d["stage"] == "NEW_CONTRACT_REJECTION" for d in decisions),
        "l1_scored": sum(d["l1_pass"] is not None for d in decisions), "l1_pass": sum(d["l1_pass"] is True for d in decisions),
        "l2_pass": sum(d["l2_pass"] is True for d in decisions),
        "bge_representatives": sum(d["stage"] in ("accepted", "L3_MODEL_JUDGE") for d in decisions),
        "judge_accepted": len(accepted),
        "rejections": {stage: sum(d["stage"] == stage for d in decisions) for stage in sorted({d["stage"] for d in decisions if not d["accepted"]})}}
    return {"decisions": decisions, "accepted": accepted, "summary": summary}


def encode_target(messages, tokenizer, *, last_only=False, max_length=4096):
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("complete actual assistant target required")
    encoded = encode_chat(messages, tokenizer, max_length=max_length)
    encoded["context_assistant_turns"] = encoded["assistant_turns"]
    if last_only:
        prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, return_dict=False, add_generation_prompt=True)
        if encoded["input_ids"][:len(prefix)] != prefix:
            raise ValueError("last-only actual request token prefix mismatch")
        encoded["labels"][:len(prefix)] = [-100] * len(prefix)
        encoded["supervised_tokens"] = sum(x != -100 for x in encoded["labels"])
        encoded["assistant_turns"] = 1
        if not encoded["supervised_tokens"]:
            raise ValueError("last actual response has no supervised tokens")
    return encoded


def export_views(candidate):
    if candidate["initial_stage"] is not None:
        raise ValueError("failed candidate cannot supply training messages")
    if candidate["variant"] in (SERIAL, NO_TOOL):
        return [{"turn_index": None, "messages": deepcopy(candidate["conversation"]), "last_only": False}]
    replay = candidate["parallel_replay"]
    if not replay["eligible_for_sft"]:
        raise ValueError("parallel provenance/token gates not passed")
    return [{"turn_index": target["turn_index"], "messages": deepcopy(target["messages"]) + [
                {"role": "assistant", "content": target["raw_response"]}], "last_only": True}
            for target in replay["assistant_targets"]]


def general_count(task_encoded_examples):
    if type(task_encoded_examples) is not int or task_encoded_examples < 1:
        raise ValueError("positive final task encoded row count required")
    choices = range(math.ceil(task_encoded_examples * .15 / .85), math.floor(task_encoded_examples * .20 / .80) + 1)
    if not choices:
        raise ValueError("too few accepted encoded rows for a 15–20% general mixture")
    return min(choices, key=lambda n: (abs(n / (task_encoded_examples + n) - .18), n))
