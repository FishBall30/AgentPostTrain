"""Explicitly restore a named LoRA checkpoint and verify every tensor.

This narrowly supports a single-process PEFT LoRA model. It does not restore
optimizer/RNG state or add an adapter. Those are separate resume operations.
"""
from __future__ import annotations
import hashlib,json
from pathlib import Path

def _sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def restore_named_lora(model, directory, *, adapter_name='policy'):
    import torch
    from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    if not isinstance(model,PeftModel) or adapter_name not in model.peft_config:
        raise ValueError('An existing named PEFT adapter is required')
    directory=Path(directory).resolve()
    config_path=directory/'adapter_config.json';weights_path=directory/'adapter_model.safetensors'
    before={p.name:_sha(p) for p in (config_path,weights_path)}
    saved_config=json.loads(config_path.read_text(encoding='utf-8'))
    current=model.peft_config[adapter_name].to_dict()
    for key in ('peft_type','r','lora_alpha','lora_dropout','bias','fan_in_fan_out','use_rslora','use_dora'):
        if saved_config.get(key)!=current.get(key):raise ValueError('LoRA configuration differs: '+key)
    if saved_config.get('peft_type')!='LORA' or set(saved_config.get('target_modules',[]))!=set(current.get('target_modules',[])):
        raise ValueError('Matching LoRA target modules required')
    expected=load_file(str(weights_path),device='cpu')
    actual=get_peft_model_state_dict(model,adapter_name=adapter_name)
    if set(expected)!=set(actual) or not expected:
        raise ValueError('Checkpoint tensor set differs from the existing adapter')
    for key,expected_tensor in expected.items():
        if actual[key].shape!=expected_tensor.shape or actual[key].dtype!=expected_tensor.dtype:
            raise ValueError('Checkpoint tensor shape/dtype differs: '+key)
        if not bool(torch.isfinite(expected_tensor).all()):raise ValueError('Nonfinite checkpoint tensor')
    result=set_peft_model_state_dict(model,expected,adapter_name=adapter_name)
    if result.unexpected_keys:raise ValueError('Unexpected adapter state keys')
    model.set_adapter(adapter_name)
    actual=get_peft_model_state_dict(model,adapter_name=adapter_name)
    for key,expected_tensor in expected.items():
        if not torch.equal(actual[key].detach().cpu(),expected_tensor):
            raise ValueError('Selected adapter did not reload exactly: '+key)
    if any(_sha(directory/name)!=value for name,value in before.items()):
        raise ValueError('Checkpoint files changed while loading')
    return {'adapter_name':adapter_name,'directory':str(directory),'files_sha256':before,
            'tensors_verified':len(expected),'elements_verified':sum(t.numel() for t in expected.values()),
            'all_loaded_tensors_identical':True,'optimizer_or_rng_restored':False}
