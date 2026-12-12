"""Authenticate committed real sampling evidence before changing its contract.

Only two explicit local implementations are supported: current dialogue and
the exact seven-file historical v1 archive. No code from caller-supplied paths
is imported or executed. Old records and their old scores are never rewritten.
"""
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

from .completion_tasks import digest
from .dialogue import replay_dialogue, EVALUATION_CONTRACT
from ._contracts.v1.dialogue import replay_dialogue as legacy_replay

MODULES=('__init__.py','commerce.py','sandbox.py','schema.py','errors.py','completion_tasks.py','dialogue.py')
_TREES={}


def _file_hashes(path):
    size=path.stat().st_size
    git=hashlib.sha1(f'blob {size}\0'.encode());sha=hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda:stream.read(1024*1024),b''):
            git.update(data);sha.update(data)
    return sha.hexdigest(),git.hexdigest()


def _tree(root,commit):
    if type(commit) is not str or re.fullmatch('[0-9a-f]{40}',commit) is None:
        raise ValueError('full Git commit identity required')
    key=(str(root),commit)
    if key not in _TREES:
        raw=subprocess.check_output(['git','ls-tree','-r','-z','--full-tree',commit],cwd=root)
        found={}
        for entry in raw.split(b'\0'):
            if not entry:continue
            header,name=entry.split(b'\t',1);mode,kind,oid=header.split()
            if kind==b'blob' and mode in (b'100644',b'100755'):
                found[name.decode('utf-8')]=oid.decode('ascii')
        _TREES[key]=found
    return _TREES[key]


def _safe_file(base,name):
    if type(name) is not str or not name or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError('unsafe evidence-relative filename')
    result=(base/name).resolve()
    if not result.is_relative_to(base.resolve()) or not result.is_file():
        raise ValueError('missing or escaped evidence file')
    return result


def _rows(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


class CommittedRun:
    """Bind original bytes to artifact Git B and source bytes to Git A.

    Duplicate source snapshots need not themselves be tracked twice: they are
    authenticated against the exact Git A blob and recorded SHA256. Every raw
    result, request, task and original run manifest must be committed in B.
    """
    def __init__(self,root,folder,*,allow_partial=False):
        self.root=Path(root).resolve();self.folder=Path(folder).resolve()
        if not self.folder.is_relative_to(self.root/'reports/runs'):
            raise ValueError('sampling evidence must be inside this repository reports/runs')
        self.artifact_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=self.root,text=True).strip()
        artifact_tree=_tree(self.root,self.artifact_commit)
        self._expected={}
        def authenticate(path,expected_sha=None):
            relative=path.relative_to(self.root).as_posix();sha,blob=_file_hashes(path)
            if artifact_tree.get(relative)!=blob or (expected_sha is not None and sha!=expected_sha):
                raise ValueError('sampling evidence is uncommitted or differs from committed bytes')
            self._expected[str(path)]=sha
            return sha
        runpath=_safe_file(self.folder,'run.json')
        run_sha=authenticate(runpath)
        self.run=json.loads(runpath.read_text(encoding='utf-8'))
        completed=self.run.get('status')=='completed' and type(self.run.get('exit_code')) is int and self.run['exit_code']==0
        partial=allow_partial is True and self.run.get('status')=='failed' and type(self.run.get('exit_code')) is int and self.run['exit_code']>0
        if type(allow_partial) is not bool or not (completed or partial) or self.run.get('source_unchanged') is not True:
            raise ValueError('completed or explicitly selected failed-partial source-stable run required')
        source_tree=_tree(self.root,self.run['code_commit'])
        source_root=self.folder/'source_snapshot'
        for name,expected in self.run['source_manifest'].items():
            if source_root.exists():
                snapshot=_safe_file(source_root,name)
                sha,blob=_file_hashes(snapshot)
                if sha!=expected or source_tree.get(name)!=blob:
                    raise ValueError('historical source snapshot differs from Git A bytes')
                self._expected[str(snapshot)]=sha
            else:
                # Clean standalone runs do not require a duplicate snapshot.
                blob=source_tree.get(name)
                if blob is None:raise ValueError('source absent from Git A')
                data=subprocess.check_output(['git','cat-file','blob',blob],cwd=self.root)
                if hashlib.sha256(data).hexdigest()!=expected:
                    raise ValueError('recorded source hash differs from Git A')
        artifacts=self.run['artifacts_sha256']
        actual={p.relative_to(self.folder).as_posix() for p in self.folder.rglob('*')
                if p.is_file() and p.name!='run.json'}
        if actual!=set(artifacts):raise ValueError('incomplete original artifact manifest')
        for name,expected in artifacts.items():
            path=_safe_file(self.folder,name)
            if name.startswith('source_snapshot/'):
                original=name[len('source_snapshot/'):]
                if self.run['source_manifest'].get(original)!=expected or self._expected.get(str(path))!=expected:
                    raise ValueError('unbound duplicate source snapshot artifact')
            else:authenticate(path,expected)
        self.binding={'path':str(self.folder),'run_sha256':run_sha,'code_commit':self.run['code_commit'],
            'artifact_commit':self.artifact_commit,'model':self.run['model'],
            'original_run_status':self.run['status'],'original_run_exit_code':self.run['exit_code'],
            'partial_evidence_selected':partial,
            'artifact_files_verified':len(artifacts),'source_files_verified':len(self.run['source_manifest']),
            'source_snapshot_binding':'exact Git A blob and SHA256; raw evidence exact artifact Git B blob and SHA256'}
        if self.run['model']['assets']['model_id']!='Qwen/Qwen2.5-7B-Instruct':
            raise ValueError('actual pinned Qwen7B teacher evidence required')

    def verify_current_bytes(self):
        if any(_file_hashes(Path(path))[0]!=expected for path,expected in self._expected.items()):
            raise ValueError('authenticated sampling input changed during this operation')
        return True


class SamplingEvidence(CommittedRun):
    """A committed dialogue input, checked with its historical contract first."""
    def __init__(self,root,folder,*,allow_partial=False):
        super().__init__(root,folder,allow_partial=allow_partial)
        package=Path(__file__).resolve().parent
        supplied={name:self.run['source_manifest'].get('src/agentposttrain/'+name) for name in MODULES}
        current={name:_file_hashes(package/name)[0] for name in MODULES}
        legacy={name:_file_hashes(package/'_contracts/v1'/name)[0] for name in MODULES}
        if supplied==current:self._replay=replay_dialogue;contract=EVALUATION_CONTRACT
        elif supplied==legacy:self._replay=legacy_replay;contract='completion-dialogue-v1-historical'
        else:raise ValueError('unsupported historical contract; do not reinterpret arbitrary source versions')
        all_tasks=_rows(self.folder/'tasks.private.jsonl')
        self.records=[row for path in sorted((self.folder/'episodes').glob('batch-*.jsonl.gz')) for row in _rows(path)]
        if (len(all_tasks)!=self.run['task_count'] or digest(all_tasks)!=self.run['task_manifest_sha256']
                or any(t['split']=='test' for t in all_tasks)):
            raise ValueError('original ordered non-test task coverage/hash required')
        if len({t['task_id'] for t in all_tasks})!=len(all_tasks):raise ValueError('duplicate task')
        self.tasks=all_tasks[:len(self.records)]
        if (not self.records or [t['task_id'] for t in self.tasks]!=[r['task_id'] for r in self.records]
                or (not self.binding['partial_evidence_selected'] and len(self.records)!=len(all_tasks))):
            raise ValueError('complete run or explicit contiguous persisted prefix required')
        self.binding.update(original_task_count=len(all_tasks),selected_persisted_terminal_count=len(self.records),
                            selection='all complete episodes' if not self.binding['partial_evidence_selected'] else
                                      'persisted contiguous terminal prefix only; all original failure/raw files retained and authenticated')
        self.binding.update(source_contract=contract,source_contract_files_sha256=supplied)

    def partition(self):
        """Keep only records unchanged under the new contract; retain deltas.

        A legitimate old execution rejected by the new contract is not called
        forgery. Counterfactual new re-execution never replaces its old events.
        """
        tasks,records,rejections=[],[],[]
        for task,row in zip(self.tasks,self.records):
            original=self._replay(task,row)
            if original.get('consistent') is not True:
                raise ValueError('committed historical record does not reproduce under its own source contract')
            current=replay_dialogue(task,row)
            if current['consistent']:
                tasks.append(task);records.append(row);continue
            reasons=[]
            if current.get('stop_reason')=='USER_CONFIRMATION_REQUIRED':
                reasons.append('MUTATION_BEFORE_USER_CONFIRMATION')
            if row['evaluation'].get('answer_grounded') is True and current.get('answer_grounded') is False:
                reasons.append('FINAL_FIELD_NAME_OR_TYPED_VALUE_NOT_OBSERVED')
            if not reasons:reasons.append('OTHER_CURRENT_CONTRACT_REPLAY_DELTA')
            rejections.append({'task_id':task['task_id'],'split':task['split'],'candidate_sha256':digest(row),
                'accepted':False,'stage':'NEW_CONTRACT_REJECTION','duplicate_of':None,'max_cosine':None,
                'new_contract_rejection':True,'replay_delta':True,'reasons':reasons,
                'source_contract':self.binding['source_contract'],'source_code_commit':self.binding['code_commit'],
                'source_run_sha256':self.binding['run_sha256'],'original_contract_replay_consistent':True,
                'original_evaluation':row['evaluation'],'current_contract_evaluation':current,
                'current_contract':EVALUATION_CONTRACT,
                'interpretation':'authentic historical observation retained; stricter current-contract counterfactual rejection, not a forgery claim'})
        self.verify_current_bytes()
        return tasks,records,rejections

