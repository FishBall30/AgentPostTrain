import hashlib
import json
from pathlib import Path

stage = Path(__file__).resolve().parent
root = stage.parents[1]
source = root / 'artifacts/completion-grpo-dropout-control/fixed-v2/control.py'
value = source.read_text(encoding='utf8')
changes = [
    ('from pathlib import Path', "from pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent/'src'))"),
    ('from grpo_checkpointing import NonReentrantGRPOTrainer as GRPOTrainer',
     'from agentposttrain.grpo_checkpointing import NonReentrantGRPOTrainer as GRPOTrainer\n        from agentposttrain.frozen_base_preparation import prepare_frozen_bf16_base'),
    ('use_cache=False,attention_dropout=0.)).float()', 'use_cache=False,attention_dropout=0.)).to(dtype=torch.bfloat16)'),
    ('        model=get_peft_model(base,', "        record['base_preparation']=prepare_frozen_bf16_base(base)\n        model=get_peft_model(base,"),
    ('        model.enable_input_require_grads()\n', ''),
    ('use_cpu=True,bf16=False,fp16=False', 'use_cpu=True,bf16=True,fp16=False'),
    ("sha(Path(__file__).parent/'grpo_checkpointing.py')", "sha(Path(__file__).parent/'src/agentposttrain/grpo_checkpointing.py')"),
]
for old, new in changes:
    if value.count(old) != 1:
        raise ValueError('unexpected baseline replacement count: ' + old)
    value = value.replace(old, new)
target = stage / 'grpo_memory_control.py'
target.write_bytes(value.encode())
(stage / 'grpo_control_derivation.json').write_bytes((json.dumps({
    'baseline_path': str(source), 'baseline_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'derived_sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'replacements': changes,
    'scope': 'Existing real two-step CPU GRPO control with new BF16 base preparation; no CUDA/NF4 or business-quality claim'}, indent=2) + '\n').encode())
print(target)
