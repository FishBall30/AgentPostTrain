"""Bounded allocator evidence; official Trainer still owns formal backward.

No global CUDA monkeypatch, loss rewrite, changed sampling, or dropped tail.
"""
from collections import Counter
import math
import random

from agentposttrain.resource_profiles import row_hash

CONTRACT = 'lf-dpo-resource-v4'
CACHE_POLICY = {'torch_empty_cache_steps': 1,
    'position': 'after train forward, before backward, every accumulation microbatch',
    'validation_empty_cache': False,
    'scope': 'releases unused allocator blocks, not live tensors; no universal fit guarantee'}


def batch_hash(batch):
    return row_hash({key: value.detach().cpu().tolist() for key, value in sorted(batch.items())})


def row_lookup(rows, collator):
    lookup = {}
    for index, row in enumerate(rows):
        key = batch_hash(collator([row]))
        entry = lookup.setdefault(key, {'pair_sha256': row_hash(row), 'matching_source_indices': []})
        if entry['pair_sha256'] != row_hash(row):
            raise ValueError('different encoded pairs have the same collated identity')
        entry['matching_source_indices'].append(index)
    return lookup


def capture_seeded_order(trainer, rows):
    """Fully exhaust a disposable prepared loader; restore all existing RNGs.

    An identical encoded pair may have multiple source positions. Its matching
    indices are explicit; we do not infer an unobservable index from tensor IDs.
    """
    import numpy as np
    import torch
    if (trainer.accelerator.num_processes != 1 or trainer.args.dataloader_num_workers != 0
            or trainer.args.per_device_train_batch_size != 1 or trainer.args.dataloader_drop_last):
        raise ValueError('single process, one pair, zero workers, no dropped rows required')
    state = trainer.accelerator.gradient_state
    active = state.active_dataloader
    if active is not None:
        raise ValueError('audit requires no active dataloader')
    py_state, np_state, cpu_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    lookup = row_lookup(rows, trainer.data_collator)
    loader = None
    try:
        loader = trainer.get_train_dataloader()
        loader.set_epoch(0)
        sampler = loader.batch_sampler.sampler
        if type(sampler).__name__ != 'SeedableRandomSampler' or sampler.initial_seed != trainer.args.data_seed:
            raise ValueError('actual seeded Accelerate sampler with explicit data_seed required')
        entries = []
        for position, batch in enumerate(loader):
            key = batch_hash(batch)
            if key not in lookup:
                raise ValueError('loader emitted unknown encoded pair')
            entries.append({'position': position, 'collated_sha256': key, **lookup[key]})
        if len(entries) != len(rows) or Counter(x['pair_sha256'] for x in entries) != Counter(row_hash(r) for r in rows):
            raise ValueError('loader did not visit every encoded row exactly once')
        if state.active_dataloader is not active:
            raise ValueError('fully exhausted audit loader retained active state')
        return {'epoch': 0, 'data_seed': trainer.args.data_seed,
                'loader_class': type(loader).__name__, 'sampler_class': type(sampler).__name__,
                'entries': entries, 'rows_exhausted': len(entries),
                'all_rng_states_restored': True, 'active_dataloader_restored': True,
                'scope': 'actual disposable Trainer.get_train_dataloader prepared order; formal first eight verified again'}
    finally:
        random.setstate(py_state); np.random.set_state(np_state); torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        # On an exception while iterating, explicitly undo this disposable loader.
        if loader is not None and state.active_dataloader is loader:
            loader.end()


def clear_unused_train_cache(torch):
    """Manual profile mirror of HF 4.57.6 training_step's cache position."""
    before = {'allocated_bytes': torch.cuda.memory_allocated(), 'reserved_bytes': torch.cuda.memory_reserved()}
    torch.cuda.empty_cache()
    after = {'allocated_bytes': torch.cuda.memory_allocated(), 'reserved_bytes': torch.cuda.memory_reserved()}
    return {'position': CACHE_POLICY['position'], 'before': before, 'after': after}


def validate_allocator_profile(profile, order):
    def verify_cache(cache):
        if cache.get('position') != CACHE_POLICY['position']:
            raise ValueError('wrong cache location')
        for point in ('before', 'after'):
            for key in ('allocated_bytes', 'reserved_bytes'):
                value = cache.get(point, {}).get(key)
                if type(value) is not int or value <= 0:
                    raise ValueError('real positive memory observation required')
    if profile.get('profile_contract') != CONTRACT or profile.get('allocator_policy') != CACHE_POLICY:
        raise ValueError('current versioned allocator profile required')
    if profile.get('seeded_train_order') != order or len(order.get('entries', [])) < 8:
        raise ValueError('exact actual prepared-loader order required')
    windows = profile.get('allocator_sequence_windows')
    if not isinstance(windows, list) or len(windows) != 2 or profile.get('allocator_optimizer_updates') != 2:
        raise ValueError('two complete four-row train windows required')
    for index, window in enumerate(windows):
        if (window.get('index') != index or window.get('status') != 'completed'
                or window.get('optimizer_update') is not True or window.get('microbatch_count') != 4
                or window.get('optimizer_state_bytes_before', 0) <= 0):
            raise ValueError('complete Adam-resident train-only window required')
        batches = window.get('microbatches', [])
        grad = window.get('gradient_norm_before_clip')
        if type(grad) not in (int, float) or not math.isfinite(grad) or grad <= 0:
            raise ValueError('finite nonzero allocator-window train gradient required')
        if len(batches) != 4:
            raise ValueError('incomplete allocator window')
        for offset, item in enumerate(batches):
            if item.get('row_identity') != order['entries'][4*index+offset] or item.get('status') != 'completed':
                raise ValueError('allocator window order or identity changed')
            verify_cache(item.get('empty_cache', {}))
        for key in ('peak_allocated_bytes', 'peak_reserved_bytes'):
            if type(window.get(key)) is not int or window[key] <= 0:
                raise ValueError('actual window peak required')
    # The original shape/validation case set remains separately exact.
    for case in profile['cases']:
        for item in case['microbatches']:
            if (case['split'] == 'train') != ('empty_cache' in item):
                raise ValueError('cache mirror must apply to train only')
            if case['split'] == 'train':
                verify_cache(item['empty_cache'])
    return {'allocator_windows': 2, 'allocator_train_microbatches': 8, 'allocator_optimizer_updates': 2}
