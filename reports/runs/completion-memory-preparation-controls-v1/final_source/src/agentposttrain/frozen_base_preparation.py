"""Frozen BF16 matrix storage, FP32 norms, and original HF nonreentrant GC.

PEFT's general k-bit preparation also upcasts large unquantized vocabulary
matrices. This narrow Qwen2 preparation retains their loaded BF16 storage.
It is a declared precision-layout change, not bitwise equivalence to that path.
"""
from collections import defaultdict
import importlib.metadata

import torch
from llamafactory.hparams import ModelArguments
from llamafactory.model.model_utils.checkpointing import prepare_model_for_training


def storage_inventory(model):
    groups = defaultdict(lambda: {'parameters': 0, 'elements': 0, 'storage_bytes': 0})
    for parameter in model.parameters():
        key = f'{type(parameter).__name__}:{parameter.dtype}'
        groups[key]['parameters'] += 1
        groups[key]['elements'] += parameter.numel()
        groups[key]['storage_bytes'] += parameter.numel() * parameter.element_size()
    return dict(sorted(groups.items()))


def prepare_frozen_bf16_base(model):
    if (importlib.metadata.version('llamafactory') != '0.9.5'
            or importlib.metadata.version('transformers') != '4.57.6'
            or model.config.model_type != 'qwen2'):
        raise ValueError('verified LF 0.9.5 / Transformers 4.57.6 Qwen2 preparation required')
    parameters = dict(model.named_parameters())
    if any('lora_' in name for name in parameters):
        raise ValueError('prepare frozen base before loading any adapter')
    matrices = {name: parameter for name, parameter in parameters.items()
                if parameter.ndim == 2 and parameter.is_floating_point()
                and type(parameter).__name__ != 'Params4bit'}
    if not matrices or any(p.dtype != torch.bfloat16 for p in matrices.values()):
        raise ValueError('original loaded floating matrices must already be BF16; never downcast arbitrary FP32 weights')
    original = {name: (p.data_ptr(), p.dtype, p.numel() * p.element_size()) for name, p in matrices.items()}
    before = storage_inventory(model)
    for parameter in parameters.values():
        parameter.requires_grad_(False)
    gc_function = model.gradient_checkpointing_enable.__func__
    args = ModelArguments(model_name_or_path='local-qwen2-frozen-base',
                          upcast_layernorm=True, disable_gradient_checkpointing=True,
                          upcast_lmhead_output=False, use_reentrant_gc=False)
    # Use only LF's norm-upcast preparation. Keep the original HF GC API so
    # the existing TRL restoration contract still inspects an actual partial.
    prepare_model_for_training(model, args)
    if model.gradient_checkpointing_enable.__func__ is not gc_function:
        raise ValueError('norm-only preparation unexpectedly replaced the original HF GC method')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    current = dict(model.named_parameters())
    records = []
    for name, (pointer, dtype, size) in original.items():
        parameter = current[name]
        if parameter.data_ptr() != pointer or parameter.dtype != dtype or parameter.requires_grad:
            raise ValueError('frozen original BF16 matrix storage changed')
        records.append({'name': name, 'shape': list(parameter.shape), 'dtype': str(parameter.dtype),
                        'storage_bytes': size, 'original_storage_unchanged': True})
    norms = {name: str(p.dtype) for name, p in current.items() if p.ndim == 1 and 'norm' in name}
    modes = {name: getattr(module._gradient_checkpointing_func, 'keywords', {}).get('use_reentrant')
             for name, module in model.named_modules() if hasattr(module, '_gradient_checkpointing_func')}
    if (any(p.requires_grad for p in current.values()) or not norms
            or any(dtype != 'torch.float32' for dtype in norms.values())
            or not modes or any(value is not False for value in modes.values())):
        raise ValueError('frozen base, FP32 norms, or real nonreentrant GC contract failed')
    return {'contract': 'qwen2-frozen-bf16-matrices-lf-norm-hf-gc-v1',
            'model_is_loaded_in_4bit': bool(getattr(model, 'is_loaded_in_4bit', False)),
            'before_storage': before, 'after_storage': storage_inventory(model),
            'storage_scope': 'Parameter tensor payload bytes only; excludes NF4 quant_state/scales, activations, gradients, optimizer state and allocator reservations. Not measured VRAM.',
            'frozen_float_matrices': records, 'norm_dtypes': norms,
            'all_base_parameters_frozen': True, 'original_hf_gc_method_preserved': True,
            'actual_use_reentrant': False, 'checkpoint_modules': len(modes),
            'input_embedding_forward_hooks': len(model.get_input_embeddings()._forward_hooks),
            'matrix_bytes_avoided_relative_to_fp32': sum(size for _, _, size in original.values()),
            'precision_scope': 'BF16 loaded matrix storage and residual activations can differ numerically from PEFT FP32 preparation; FP32 norms and loss retained, no bitwise equivalence claim'}
