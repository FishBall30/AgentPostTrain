import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone

stage = Path(__file__).resolve().parent
root = stage.parents[1]
target = root / 'reports/runs/completion-memory-preparation-controls-v1'
target.mkdir(exist_ok=False)
for name in ('controls-v1','controls-v2','controls-v3','grpo-control-v1','grpo-control-v2','grpo-control-v3'):
    shutil.copytree(stage/name,target/name)
for name in ('record_controls.py','grpo_memory_control.py','prepare_grpo_control.py','grpo_control_derivation.json','archive_controls.py'):
    shutil.copyfile(stage/name,target/name)
sources = ('src/agentposttrain/frozen_base_preparation.py','src/agentposttrain/grpo_checkpointing.py',
           'scripts/train_completion_lf_dpo.py','scripts/train_completion_grpo.py','tests/test_frozen_base_preparation.py')
sha = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in sources:
    if (stage/name).read_bytes() != (root/name).read_bytes():raise ValueError('integrated source differs')
    dest=target/'final_source'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((root/name).read_bytes())
# Recover exactly the earlier class bytes from the known, isolated logging-only
# diff. Accept recovery only if it matches the SHA already stored by that run.
value=(stage/'src/agentposttrain/grpo_checkpointing.py').read_text(encoding='utf8')
new="""        with torch.autocast(self.accelerator.device.type,dtype=torch.bfloat16,enabled=bool(self.args.bf16)):
            self.gradient_forward_checks.append({'global_step':self.state.global_step,
                'grad_enabled':torch.is_grad_enabled(),'actual_use_reentrant':False,'checkpoint_modules':len(modes),
                'actual_autocast_enabled':torch.is_autocast_enabled(self.accelerator.device.type),
                'autocast_dtype':str(torch.get_autocast_dtype(self.accelerator.device.type))})
            return super()._get_per_token_logps_and_entropies(model,*args,**kwargs)"""
old="""        self.gradient_forward_checks.append({'global_step':self.state.global_step,
            'grad_enabled':torch.is_grad_enabled(),'actual_use_reentrant':False,'checkpoint_modules':len(modes)})
        with torch.autocast(self.accelerator.device.type,dtype=torch.bfloat16,enabled=bool(self.args.bf16)):
            return super()._get_per_token_logps_and_entropies(model,*args,**kwargs)"""
assert value.count(new)==1
reconstructed=value.replace(new,old)
expected=json.loads((stage/'grpo-control-v2/run/run.json').read_text())['checkpoint_extension_sha256']
variants=[reconstructed.encode(),reconstructed.replace('\n','\r\n').encode()]
matched=[b for b in variants if hashlib.sha256(b).hexdigest()==expected]
if len(matched)!=1:raise ValueError('historical class byte recovery does not match recorded SHA')
(target/'grpo-control-v2/grpo_checkpointing.recovered.py').write_bytes(matched[0])
v1=subprocess.check_output(['git','show','15cca20a82a677e122bb866a34b19b31660c6bce:src/agentposttrain/grpo_checkpointing.py'],cwd=root)
v1expected=json.loads((stage/'grpo-control-v1/run/run.json').read_text())['checkpoint_extension_sha256']
if hashlib.sha256(v1).hexdigest()!=v1expected:raise ValueError('historical class source differs')
(target/'grpo-control-v1/grpo_checkpointing.git-source.py').write_bytes(v1)
manifest={'recorded_at':datetime.now(timezone.utc).isoformat(),
          'scope':'Actual limited CPU controls, including preserved numerical-fixture confound and failed GRPO dtype attempt; no 7B memory or quality assertion',
          'primary_controls':'controls-v3: five passed, optional base environment one skipped module; grpo-control-v3: real two optimizer updates, two groups, eight continuations',
          'historical_recovery':'GRPO v2 class recovered from exact known logging diff and verified against its already-recorded SHA; v1 class recovered from immutable Git source. Creation time is this archive operation.',
          'integrated_sources_sha256':{name:sha(root/name) for name in sources},
          'matrix_sha256':sha(root/'data/manifests/completion_experiment_matrix.json'),
          'artifacts_sha256':{p.relative_to(target).as_posix():sha(p) for p in target.rglob('*') if p.is_file()}}
(target/'manifest.json').write_bytes((json.dumps(manifest,indent=2)+'\n').encode())
print(target)
