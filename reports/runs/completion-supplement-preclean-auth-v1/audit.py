"""Authenticate real supplemental train/validation inputs before GPU cleaning."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src'))
from agentposttrain.completion_evidence import source_identity,verify_source,write_json
from agentposttrain.unified_clean import load_parallel_candidates,load_no_tool_candidates
folder=root/'reports/runs/completion-supplement-preclean-auth-v1';folder.mkdir(exist_ok=False)
identity=source_identity(root)
record={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),**identity,
        'scope':'actual committed raw/token/task provenance and independent replay only; no BGE/Judge/optimization/model inference', 'inputs':[]}
write_json(folder/'run.json',record);(folder/'audit.py').write_bytes(Path(__file__).read_bytes())
try:
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(root/'artifacts/models/qwen7b'),local_files_only=True,trust_remote_code=False,use_fast=True)
    manifest=json.loads((root/'data/manifests/completion_qwen7b.json').read_text(encoding='utf8'))
    for name,loader in [('parallel-train-v2',load_parallel_candidates),('no-tool-train-v1',load_no_tool_candidates),('no-tool-validation-v1',load_no_tool_candidates)]:
        path=root/'reports/runs'/('completion-'+name)/('completion-'+name+'-execution')
        candidates,evidence=loader(root,path,tokenizer,manifest)
        record['inputs'].append({'name':name,'candidate_count':len(candidates),
            'l1_passes':sum(c['l1_pass'] is True for c in candidates),'l2_passes':sum(c['l2_pass'] is True for c in candidates),
            'binding':evidence.binding,'input_bytes_unchanged':evidence.verify_current_bytes()})
        write_json(folder/'run.json',record)
    record.update(status='completed',exit_code=0)
except Exception as exc:
    record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc));traceback.print_exc()
record.update(finished_at=datetime.now(timezone.utc).isoformat(),source_unchanged=verify_source(root,identity['source_manifest']))
write_json(folder/'run.json',record)
print(json.dumps({'status':record['status'],'inputs':[{k:v for k,v in row.items() if k!='binding'} for row in record['inputs']]}))
raise SystemExit(record['exit_code'])
