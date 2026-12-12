"""Prepare a bounded selected-DPO deployment probe; does not launch it."""
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / 'src'))
from agentposttrain.model_assets import sha256
selection_path = root / 'reports/runs/completion-dpo-selection-v1/run.json'
selection = json.loads(selection_path.read_text(encoding='utf8'))
if selection.get('status') != 'completed' or selection.get('exit_code') != 0 or selection.get('stage') != 'dpo':
    raise ValueError('actual validation-only DPO selection required')
trained_path = Path(selection['selected_training_run'])
if sha256(trained_path) != selection['selected_training_run_sha256']:
    raise ValueError('selected run changed')
trained = json.loads(trained_path.read_text(encoding='utf8'))
adapter = Path(trained['adapter_directory'])
for name, value in selection['selected_adapter_files_sha256'].items():
    if sha256(adapter / name) != value:
        raise ValueError('selected adapter changed')
folder = Path(__file__).parent / 'trained-adapter-throughput-v1'
folder.mkdir(exist_ok=False)
command = [str(root.parent / 'portfolio_delivery/vllm_local/runtime/python.exe'), '-X', 'utf8',
           str(root.parent / 'portfolio_delivery/vllm_local/record_probe.py'),
           '--model', str(root / 'artifacts/models/qwen7b'), '--adapter', str(adapter),
           '--output', str(root / 'reports/runs/completion-trained-adapter-vllm-throughput-v1'),
           '--quantization', 'bitsandbytes', '--dtype', 'bfloat16', '--memory', '.75', '--context', '4096',
           '--startup-seconds', '300']
config = {'cwd': str(root), 'command': command, 'timeout_seconds': 3600,
          'scope': 'actual selected trained adapter deployment, one warmup and serial/concurrency4 sixteen requests each; prefix caching false, maxnew64',
          'selection_run_sha256': sha256(selection_path), 'selected_training_run_sha256': sha256(trained_path),
          'selected_adapter_sha256': selection['selected_adapter_files_sha256'],
          'record_probe_sha256': sha256(root.parent / 'portfolio_delivery/vllm_local/record_probe.py')}
(folder / 'config.json').write_bytes((json.dumps(config, ensure_ascii=False, indent=2) + '\n').encode())
print(folder / 'config.json')
