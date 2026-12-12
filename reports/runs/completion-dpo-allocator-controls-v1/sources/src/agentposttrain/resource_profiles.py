"""Shape-based finite resource-probe selection, never an OOM guarantee."""
import hashlib
import json
import math


def row_hash(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def pareto_candidates(rows, *, limit=16):
    """Keep non-dominated (padded tokens, projected positions) coordinates.

    Equal coordinates select the lowest input index, not a favorable loss.
    A bounded subset spans the frontier if it exceeds limit; omitted candidates
    remain explicit. Tensor values/backend behavior may still affect real memory.
    """
    if type(rows) is not list or not rows or type(limit) is not int or not 2<=limit<=128:
        raise ValueError('nonempty candidate list and bounded probe limit required')
    if any(type(r) is not dict or type(r.get('index')) is not int or r['index']<0
           or type(r.get('padded_tokens')) is not int or r['padded_tokens']<2
           or type(r.get('projected_positions')) is not int or not 1<=r['projected_positions']<r['padded_tokens']
           for r in rows) or len({r['index'] for r in rows})!=len(rows):
        raise ValueError('invalid or duplicate profile candidate')
    ordered=sorted(rows,key=lambda r:(-r['padded_tokens'],-r['projected_positions'],r['index']))
    frontier=[];largest=-1
    for row in ordered:
        if row['projected_positions']>largest:
            frontier.append(dict(row));largest=row['projected_positions']
    if len(frontier)<=limit:selected=frontier
    else:
        indices=sorted({i*(len(frontier)-1)//(limit-1) for i in range(limit)})
        selected=[frontier[i] for i in indices]
    return {'rows':len(rows),'frontier':frontier,'selected':selected,
            'entire_shape_frontier_probed':len(selected)==len(frontier),
            'scope':'finite shape risk probe; no guarantee of all-data OOM freedom'}


def sft_candidates(rows, *, limit=16):
    candidates=[]
    for index,row in enumerate(rows):
        ids,labels,attention=row['input_ids'],row['labels'],row['attention_mask']
        if (not ids or len(ids)!=len(labels) or len(ids)!=len(attention) or labels[0]!=-100
                or any(type(x) is not int or x<0 for x in ids)
                or any(type(x) is not int or (x!=-100 and x!=ids[i]) for i,x in enumerate(labels))
                or any(type(x) is not int or x!=1 for x in attention)):
            raise ValueError('invalid unpadded official SFT row')
        candidates.append({'index':index,'input_tokens':len(ids),'padded_tokens':((len(ids)+7)//8)*8,
                           'projected_positions':sum(x!=-100 for x in labels[1:])})
    return pareto_candidates(candidates,limit=limit)


def dpo_candidates(rows, *, limit=16):
    candidates=[]
    for index,row in enumerate(rows):
        prompt,chosen,rejected=(row[k] for k in ('prompt_ids','chosen_ids','rejected_ids'))
        if any(not values or any(type(x) is not int or x<0 for x in values) for values in (prompt,chosen,rejected)):
            raise ValueError('invalid frozen preference IDs')
        candidates.append({'index':index,'prompt_tokens':len(prompt),'chosen_tokens':len(chosen),
                           'rejected_tokens':len(rejected),'padded_tokens':len(prompt)+max(len(chosen),len(rejected)),
                           'projected_positions':max(len(chosen),len(rejected))})
    return pareto_candidates(candidates,limit=limit)


def validate_profile_coverage(profile, datasets, *, kind, accumulation):
    """Rebuild the complete finite case set from actual frozen input rows.

    This rejects missing, duplicate, changed-shape and validation-update cases.
    Source, package, asset and config identity remain the caller's responsibility.
    """
    if kind not in ('sft','dpo') or type(accumulation) is not int or accumulation<1:
        raise ValueError('known kind and exact accumulation required')
    if set(datasets)!= {'train','validation'}:
        raise ValueError('both exact frozen splits required')
    limit=profile.get('selection_limit')
    if type(limit) is not int or not 2<=limit<=128:
        raise ValueError('recorded finite selection limit required')
    candidates=sft_candidates if kind=='sft' else dpo_candidates
    expected_plans={split:candidates(data,limit=limit) for split,data in datasets.items()}
    if row_hash(profile.get('shape_plans'))!=row_hash(expected_plans):
        raise ValueError('profile shape selections differ from actual frozen data')
    expected=[]
    for split in ('train','validation'):
        selections=([dict(expected_plans['train']['selected'][0],warmup=True)] if split=='train' else [])+expected_plans[split]['selected']
        for selection in selections:
            expected.append({'split':split,**selection,'phase':'optimizer_state_warmup' if selection.get('warmup') else 'measured'})
    cases=profile.get('cases')
    if type(cases) is not list or len(cases)!=len(expected):
        raise ValueError('resource profile lacks the exact warmup/train/validation case set')
    required_updates=1+len(expected_plans['train']['selected'])
    allocator_updates=0
    if kind=='dpo' and profile.get('profile_contract')=='lf-dpo-resource-v4':
        from agentposttrain.dpo_allocator import validate_allocator_profile
        validate_allocator_profile(profile,profile.get('seeded_train_order',{}))
        allocator_updates=2
        if profile.get('shape_optimizer_updates')!=required_updates:
            raise ValueError('shape update count changed')
    if (profile.get('prepared_forward') is not True or profile.get('prepared_optimizer') is not True
            or type(profile.get('actual_gradient_accumulation_steps')) is not int
            or profile['actual_gradient_accumulation_steps']!=accumulation
            or profile.get('validation_used_for_optimization') is not False
            or type(profile.get('optimizer_updates')) is not int or profile['optimizer_updates']!=required_updates+allocator_updates):
        raise ValueError('prepared paths, exact train-only updates and accumulation required')
    hash_key='row_sha256' if kind=='sft' else 'pair_sha256'
    for case,wanted in zip(cases,expected):
        if type(case) is not dict or any(row_hash(case.get(k))!=row_hash(v) for k,v in wanted.items()):
            raise ValueError('resource cases changed order, shape, split, phase or identity')
        split=wanted['split']; warmup=wanted['phase']=='optimizer_state_warmup'
        row=datasets[split][wanted['index']]
        if case.get(hash_key)!=row_hash(row) or case.get('status')!='completed':
            raise ValueError('resource case row changed or did not complete')
        if case.get('optimizer_update') is not (split=='train'):
            raise ValueError('resource profile optimized validation or skipped train')
        iterations=accumulation if split=='train' else 1
        if type(case.get('microbatch_count')) is not int or case['microbatch_count']!=iterations:
            raise ValueError('resource probe did not perform the complete accumulated cycle')
        state_bytes=case.get('optimizer_state_bytes_before')
        if type(state_bytes) is not int or state_bytes<0 or (not warmup and state_bytes<=0):
            raise ValueError('resident Adam state missing during measured probe')
        for name in ('peak_allocated_bytes','peak_reserved_bytes'):
            if type(case.get(name)) is not int or case[name]<=0:
                raise ValueError('actual positive GPU memory measurements required')
        grad=case.get('gradient_norm_before_clip')
        if split=='validation' and grad is not None:
            raise ValueError('validation must have no gradient')
        if split=='train' and (type(grad) not in (int,float) or not math.isfinite(grad) or grad<=0):
            raise ValueError('finite nonzero train gradient required')
    return {'verified_cases':len(cases),'train_optimizer_updates':required_updates+allocator_updates,
            'shape_train_optimizer_updates':required_updates,'allocator_train_optimizer_updates':allocator_updates,
            'validation_forward_cases':len(expected_plans['validation']['selected'])}
