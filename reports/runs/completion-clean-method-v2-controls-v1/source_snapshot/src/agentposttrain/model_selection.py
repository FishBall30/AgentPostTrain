"""Predeclared model selection rules, never using final test or anchors."""
import math
import json


def _same_budget(rows,field,required,allowed_differences):
    configs=[r.get(field) for r in rows]
    if any(type(c) is not dict or any(k not in c for k in required) for c in configs):
        raise ValueError('complete actual configuration budget fields required')
    normalized=[{k:v for k,v in c.items() if k not in allowed_differences} for c in configs]
    serialized=[json.dumps(c,sort_keys=True,separators=(',',':'),allow_nan=False) for c in normalized]
    if len(set(serialized))!=1:raise ValueError('non-grid training configuration budgets differ')


def _completed(row):
    if (row.get('status')!='completed' or type(row.get('exit_code')) is not int or row.get('exit_code')!=0 or row.get('source_unchanged') is not True
            or row.get('training_performed') is not True or row.get('profile_only')
            or type(row.get('optimizer_updates')) is not int or row['optimizer_updates']<1):
        raise ValueError('completed real training required, not an unsuccessful or discarded profile')
    value=row.get('selected_validation_loss')
    if type(value) not in (int,float) or not math.isfinite(value) or value<0:
        raise ValueError('finite actual selected validation loss required')


def choose_sft(runs):
    if type(runs) is not list or len(runs)!=4:raise ValueError('all four predeclared SFT arms required')
    for row in runs:
        _completed(row)
        if row.get('framework')!='LLaMA-Factory' or row.get('selection_tensor_verification',{}).get('selected_export_matches_best_tensors') is not True:
            raise ValueError('verified actual LF SFT selected export required')
    grid=[(r['config']['lora_rank'],r['config']['learning_rate']) for r in runs]
    if len(set(grid))!=4 or set(grid)!={(16,1e-4),(16,2e-5),(32,1e-4),(32,2e-5)}:
        raise ValueError('rank/rate grid incomplete or changed')
    if len({r.get('data_run_sha256') for r in runs})!=1 or not runs[0].get('data_run_sha256'):
        raise ValueError('SFT data identity must be common')
    fixed=('num_train_epochs','gradient_accumulation_steps','per_device_train_batch_size','seed','data_seed','cutoff_len')
    _same_budget(runs,'config',fixed,{'lora_rank','lora_alpha','learning_rate','output_dir','logging_dir'})
    if any('lora_alpha' in r['config'] and r['config']['lora_alpha']!=2*r['config']['lora_rank'] for r in runs):
        raise ValueError('predeclared SFT alpha must be twice rank')
    return min(range(4),key=lambda i:(runs[i]['selected_validation_loss'],*grid[i]))


def choose_dpo(runs,evaluations):
    """Compare beta using full validation task success, not scaled DPO loss.

    evaluations must already have artifact/task/adapter hashes checked by caller.
    Metadata checking here does not authenticate arbitrary fabricated run files.
    """
    if type(runs) is not list or type(evaluations) is not list or len(runs)!=2 or len(evaluations)!=2:
        raise ValueError('both beta arms and corresponding validation results required')
    for row in runs:
        _completed(row)
        if row.get('framework') not in {'LLaMA-Factory DPO','TRL DPOTrainer'}:
            raise ValueError('actual DPO framework identity required')
        if (row.get('selected_export_matches_best_tensors') is not True
                or not row.get('reference_before') or row['reference_before']!=row.get('reference_after')):
            raise ValueError('exact selected export and unchanged SFT reference required')
    if {r.get('beta') for r in runs}!={.1,.2}:raise ValueError('exact beta grid required')
    for key in ('sft_run_sha256','preference_run_sha256','framework'):
        if not runs[0].get(key) or runs[0][key]!=runs[1].get(key):raise ValueError('DPO source or framework differs')
    required=('num_train_epochs','learning_rate','gradient_accumulation_steps','per_device_train_batch_size',
              'per_device_eval_batch_size','seed','data_seed','optim','weight_decay','lr_scheduler_type',
              'warmup_ratio','max_grad_norm','gradient_checkpointing','gradient_checkpointing_kwargs','bf16','fp16')
    _same_budget(runs,'training_config',required,{'output_dir','logging_dir','run_name'})
    _same_budget(runs,'finetuning_config',('stage','pref_loss','pref_beta'),{'pref_beta'})
    if any(r['finetuning_config']['pref_beta']!=r['beta'] for r in runs):
        raise ValueError('actual loss beta differs from reported arm')
    for row in evaluations:
        score=row.get('strict_pass_at_1',{})
        if (row.get('split')!='validation' or row.get('task_count')!=100 or score.get('denominator')!=100
                or type(score.get('numerator')) is not int or not 0<=score['numerator']<=100
                or row.get('temperature')!=0 or row.get('memory_mode')!='full'):
            raise ValueError('all 100 validation tasks at fixed deterministic budget required; never test')
    for key in ('task_manifest_sha256','inference_protocol_sha256'):
        if not evaluations[0].get(key) or evaluations[0][key]!=evaluations[1].get(key):raise ValueError('evaluation protocol or tasks differ')
    return min(range(2),key=lambda i:(-evaluations[i]['strict_pass_at_1']['numerator'],runs[i]['beta']))
