"""Actual LLaMA-Factory sigmoid DPO with exact selected-position projection.

Official LF loss and Trainer remain inherited; named SFT reference, selected
LM-head positions and named best-checkpoint restore are explicit local changes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentposttrain.completion_evidence import now, source_identity, verify_source, write_json, read_jsonl
from agentposttrain.local_model import LocalQuantizedModel
from agentposttrain.model_assets import sha256
from agentposttrain.lf_dpo import FrozenPairCollator,SelectedPositionDPOTrainer
from agentposttrain.resource_profiles import dpo_candidates,validate_profile_coverage
from agentposttrain.frozen_base_preparation import prepare_frozen_bf16_base
from agentposttrain.dpo_allocator import CONTRACT, CACHE_POLICY, capture_seeded_order, row_lookup, batch_hash, clear_unused_train_cache, validate_allocator_profile
from sample_preferences import verified_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-run",type=Path,required=True)
    parser.add_argument("--preferences",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--beta",type=float,choices=[.1,.2],required=True)
    parser.add_argument("--epochs",type=int,default=2)
    parser.add_argument('--profile-only',action='store_true',help='Finite Pareto shape train accumulation plus validation forward probes; discarded, never selected')
    parser.add_argument('--profile-run',type=Path,help='Completed prepared-model Adam-resident accumulated profile on exact inputs required before training')
    parser.add_argument("--allow-dirty",action="store_true")
    parser.add_argument("--max-profile-candidates",type=int,default=16)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 5: parser.error("epochs outside [1,5]")
    if not 2<=args.max_profile_candidates<=128:parser.error("profile candidate limit outside [2,128]")
    identity = source_identity(ROOT)
    if not identity["working_tree_clean"] and not args.allow_dirty: parser.error("commit code first")
    folder=args.output.resolve(); folder.mkdir(parents=True,exist_ok=False)
    record={"status":"running","started_at":now(),**identity,"framework":"LLaMA-Factory DPO",
            "training_performed":False,"beta":args.beta,
            "profile_only":args.profile_only,"selected_supervision_positions":True,
            "profile_contract":CONTRACT if args.profile_only else None,
            "local_extension":"selected LM-head positions; named frozen SFT reference; exact named best restore; official LF sigmoid loss",
            "scope":"episode-outcome heuristic preferences on first divergent assistant action; not trajectory-token DPO",
            "reference":"frozen exact selected SFT adapter, not the base model"}
    write_json(folder / "run.json",record)
    try:
        source=json.loads((args.preferences / "run.json").read_text(encoding="utf-8"))
        if source.get("status")!='completed' or not source.get("training_ready") or not source.get("source_unchanged"):
            raise ValueError("completed on-policy preference run with nonempty train/validation required")
        if source["sft_run_sha256"]!=sha256(args.sft_run): raise ValueError("SFT sampling policy differs")
        for name,value in source["artifacts_sha256"].items():
            if sha256(args.preferences / name)!=value: raise ValueError("preference artifact changed")
        if not args.profile_only:
            if args.profile_run is None:raise ValueError('actual longest-pair profile required before DPO training')
            profile=json.loads(args.profile_run.read_text(encoding='utf-8'))
            if (profile.get('status')!='completed' or not profile.get('profile_only') or not profile.get('source_unchanged')
                    or profile.get('sft_run_sha256')!=sha256(args.sft_run)
                    or profile.get('preference_run_sha256')!=sha256(args.preferences/'run.json')
                    or not profile.get('parameters_changed') or profile.get('reference_before')!=profile.get('reference_after')):
                raise ValueError('successful unchanged-reference profile on exact policy/data required')
            if (profile.get('profile_contract')!=CONTRACT or profile.get('framework')!='LLaMA-Factory DPO'
                    or profile.get('actual_gradient_accumulation_steps')!=4 or profile.get('validation_used_for_optimization') is not False
                    or not profile.get('cases')):raise ValueError('current LF Adam-resident resource profile required')
            for key in ('scripts/train_completion_lf_dpo.py','src/agentposttrain/lf_dpo.py',
                        'src/agentposttrain/named_lora_checkpoint.py','src/agentposttrain/resource_profiles.py',
                        'src/agentposttrain/local_model.py','src/agentposttrain/frozen_base_preparation.py',
                        'src/agentposttrain/dpo_allocator.py'):
                if profile['source_manifest'].get(key)!=identity['source_manifest'].get(key):raise ValueError('profile source differs')
            for key in ('torch','llamafactory','transformers','peft','bitsandbytes','accelerate'):
                if profile['packages'].get(key)!=identity['packages'].get(key):raise ValueError('profile environment differs')
            record['resource_profile_sha256']=sha256(args.profile_run)
        adapter=verified_adapter(args.sft_run)
        arrays={split:read_jsonl(args.preferences / f"{split}.encoded.jsonl.gz") for split in ('train','validation')}
        for rows in arrays.values():
            if not rows: raise ValueError("no lawful preference rows; cannot invent a pair")
            for row in rows:
                if set(row)!={'prompt_input_ids','chosen_input_ids','rejected_input_ids'}: raise ValueError("wrong token contract")
                if any(type(seq) is not list or not seq or any(type(v) is not int or v<0 for v in seq) for seq in row.values()):
                    raise ValueError("invalid preference tokens")
                if max(len(row['prompt_input_ids'])+len(row[k]) for k in ('chosen_input_ids','rejected_input_ids'))>4096:
                    raise ValueError("whole preference over context limit")
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_DISABLED='true',TOKENIZERS_PARALLELISM='false')
        import torch
        import importlib.metadata
        from datasets import Dataset
        from peft import PeftModel
        from transformers import TrainerCallback
        from transformers import Seq2SeqTrainingArguments
        from llamafactory.hparams import FinetuningArguments
        engine=LocalQuantizedModel(ROOT / 'artifacts/models/qwen7b',ROOT / 'data/manifests/completion_qwen7b.json')
        base=engine.model
        record['base_preparation']=prepare_frozen_bf16_base(base)
        if not record['base_preparation']['model_is_loaded_in_4bit']:
            raise ValueError('actual NF4 base required for this GPU experiment')
        write_json(folder/'run.json',record)
        model=PeftModel.from_pretrained(base,str(adapter),adapter_name='policy',is_trainable=True,local_files_only=True)
        model.load_adapter(str(adapter),adapter_name='reference',is_trainable=False,local_files_only=True)
        model.set_adapter('policy'); model.config.use_cache=False
        def phash(name):
            h=hashlib.sha256(); count=0
            for key,p in model.named_parameters():
                if 'lora_' in key and f'.{name}.' in key:
                    if not bool(torch.isfinite(p).all()): raise ValueError('nonfinite adapter')
                    h.update(key.replace(f'.{name}.','.ADAPTER.').encode());h.update(p.detach().float().cpu().numpy().tobytes());count+=p.numel()
            if not count: raise ValueError('adapter missing')
            return {'sha256':h.hexdigest(),'parameters':count}
        record['policy_before']=phash('policy');record['reference_before']=phash('reference')
        if record['policy_before']!=record['reference_before']: raise ValueError('policy and reference must initialize from same SFT')
        output=ROOT / 'checkpoints/completion' / folder.name
        if output.exists(): raise ValueError('checkpoint output exists')
        config=Seq2SeqTrainingArguments(output_dir=str(output),learning_rate=5e-6,
            num_train_epochs=args.epochs,per_device_train_batch_size=1,per_device_eval_batch_size=1,
            gradient_accumulation_steps=4,gradient_checkpointing=True,torch_empty_cache_steps=1,
            gradient_checkpointing_kwargs={"use_reentrant":False},bf16=True,fp16=False,
            optim='adamw_torch',weight_decay=0.,max_grad_norm=1.,warmup_ratio=.1,lr_scheduler_type='cosine',
            eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,
            metric_for_best_model='eval_loss',greater_is_better=False,logging_steps=1,
            report_to=['tensorboard'],logging_dir=str(output/'tensorboard'),
            seed=20261211,data_seed=20261211,dataloader_num_workers=0,dataloader_pin_memory=False,
            disable_tqdm=True,remove_unused_columns=False,save_safetensors=True)
        ft=FinetuningArguments(stage='dpo',finetuning_type='lora',pref_loss='sigmoid',pref_beta=args.beta,
            lora_rank=model.peft_config['policy'].r,lora_alpha=model.peft_config['policy'].lora_alpha,
            lora_dropout=model.peft_config['policy'].lora_dropout)
        record['training_config']=config.to_dict()
        record['finetuning_config']=vars(ft)
        if not args.profile_only:
            ignored={'output_dir','logging_dir','run_name'}
            same=lambda c:json.dumps({k:v for k,v in c.items() if k not in ignored},sort_keys=True,separators=(',',':'),allow_nan=False)
            if same(profile.get('training_config',{}))!=same(config.to_dict()):
                raise ValueError('profile did not use the actual frozen training memory configuration')
            left={k:v for k,v in profile.get('finetuning_config',{}).items() if k!='pref_beta'}
            right={k:v for k,v in vars(ft).items() if k!='pref_beta'}
            if json.dumps(left,sort_keys=True,allow_nan=False)!=json.dumps(right,sort_keys=True,allow_nan=False):
                raise ValueError('profile finetuning configuration differs beyond declared beta grid')
        write_json(folder/'llamafactory_training_config.json',config.to_dict())
        write_json(folder/'llamafactory_finetuning_config.json',vars(ft))
        converted={split:[{'prompt_ids':row['prompt_input_ids'],'chosen_ids':row['chosen_input_ids'],
                          'rejected_ids':row['rejected_input_ids']} for row in rows] for split,rows in arrays.items()}
        if not args.profile_only:
            record['resource_profile_coverage']=validate_profile_coverage(profile,converted,kind='dpo',accumulation=4)
        collator=FrozenPairCollator(pad_token_id=engine.tokenizer.pad_token_id,
            eos_token_id=engine.tokenizer.eos_token_id,vocab_size=model.config.vocab_size,max_length=4096)
        def verify_reference_gradients():
            if any(p.grad is not None and bool((p.grad!=0).any()) for name,p in model.named_parameters()
                   if 'lora_' in name and '.reference.' in name):
                raise ValueError('frozen reference acquired a nonzero gradient')
        class ReferenceAudit(TrainerCallback):
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                verify_reference_gradients()
                record['reference_gradient_checks']=record.get('reference_gradient_checks',0)+1
            def on_step_end(self,args,state,control,**kwargs):
                record.update(training_performed=state.global_step>0,optimizer_updates=state.global_step)
                write_json(folder/'run.json',record)
        class RecordedTrainer(SelectedPositionDPOTrainer):
            def training_step(self, model, inputs, num_items_in_batch=None):
                # Only incremental evidence around the inherited official step.
                key=batch_hash(inputs)
                if key not in formal_lookup:raise ValueError('unknown actual formal pair')
                index=len(record['formal_microbatches'])
                item={'index':index,'status':'started','started_at':now(),
                    'collated_sha256':key,**formal_lookup[key],
                    'global_step_before':self.state.global_step,
                    'actual_accumulation_window_size':self.current_gradient_accumulation_steps}
                if index<8 and {k:item[k] for k in ('collated_sha256','pair_sha256','matching_source_indices')}!={k:order['entries'][index][k] for k in ('collated_sha256','pair_sha256','matching_source_indices')}:
                    raise ValueError('formal first-eight prepared-loader order differs from profile')
                record['formal_microbatches'].append(item);write_json(folder/'run.json',record)
                result=super().training_step(model,inputs,num_items_in_batch)
                torch.cuda.synchronize()
                item.update(status='completed',finished_at=now(),allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved())
                write_json(folder/'run.json',record)
                return result
        trainer=RecordedTrainer(model=model,ref_model=None,args=config,
            finetuning_args=ft,processor=None,tokenizer=engine.tokenizer,
            data_collator=collator,train_dataset=Dataset.from_list(converted['train']),
            eval_dataset=Dataset.from_list(converted['validation']),callbacks=[ReferenceAudit()])
        formal_lookup=row_lookup(converted['train'],collator)
        order=capture_seeded_order(trainer,converted['train'])
        record.update(allocator_policy=CACHE_POLICY,seeded_train_order=order,formal_microbatches=[])
        if not args.profile_only:
            record['allocator_profile_coverage']=validate_allocator_profile(profile,order)
        record.update(model=engine.metadata(),framework_version=importlib.metadata.version('llamafactory'),
                      trl_dependency_version=importlib.metadata.version('trl'),
                      sft_run_sha256=sha256(args.sft_run),
                      preference_run_sha256=sha256(args.preferences/'run.json'),
                      input_counts={k:len(v) for k,v in arrays.items()})
        write_json(folder / 'run.json',record)
        if args.profile_only:
            plans={split:dpo_candidates(rows,limit=args.max_profile_candidates) for split,rows in converted.items()}
            record.update(shape_plans=plans,cases=[],selection_limit=args.max_profile_candidates,validation_used_for_optimization=False,
                profile_scope='finite Pareto shape risk probes; not an all-data no-OOM guarantee',
                actual_gradient_accumulation_steps=config.gradient_accumulation_steps)
            trainer.create_optimizer()
            if trainer.accelerator.num_processes!=1:raise ValueError('single-process resource contract required')
            model,trainer.optimizer=trainer.accelerator.prepare(trainer.model,trainer.optimizer)
            trainer.model_wrapped=model
            record.update(prepared_forward=True,prepared_optimizer=True,
                prepared_path='Accelerator.prepare(model,optimizer), native BF16 forward/FP32 outputs and official LF loss; repeated-pair manual accumulation',
                accelerator_gradient_accumulation_steps=trainer.accelerator.gradient_accumulation_steps)
            updates=0
            record.update(shape_optimizer_updates=0,allocator_optimizer_updates=0,allocator_sequence_windows=[])
            for split in ('train','validation'):
                selections=([dict(plans['train']['selected'][0],warmup=True)] if split=='train' else [])+plans[split]['selected']
                if split=='train':selections += [{'allocator_window':i} for i in range(2)]
                for selected_row in selections:
                    window=selected_row.get('allocator_window')
                    is_window=window is not None
                    row=converted[split][order['entries'][4*window]['matching_source_indices'][0] if is_window else selected_row['index']]
                    state_bytes=sum(t.numel()*t.element_size() for state in trainer.optimizer.state.values() for t in state.values() if isinstance(t,torch.Tensor))
                    if split=='train' and not selected_row.get('warmup') and state_bytes<=0:raise ValueError('Adam state warmup missing')
                    case={'split':split,**selected_row,'status':'running','optimizer_update':split=='train','microbatches':[],
                        'phase':'optimizer_state_warmup' if selected_row.get('warmup') else 'measured','optimizer_state_bytes_before':state_bytes,
                        'pair_sha256':hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
                    if is_window:
                        case.update(index=window,phase='seeded_variable_length_allocator_window')
                        record['allocator_sequence_windows'].append(case)
                    else:record['cases'].append(case)
                    write_json(folder/'run.json',record)
                    model.train(split=='train');trainer.optimizer.zero_grad(set_to_none=True)
                    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();tick=time.perf_counter()
                    iterations=config.gradient_accumulation_steps if split=='train' else 1;losses=[]
                    context=torch.enable_grad if split=='train' else torch.no_grad
                    with context():
                        for microbatch in range(iterations):
                            progress={'index':microbatch,'status':'forward_started','started_at':now()}
                            if is_window:
                                progress['row_identity']=order['entries'][4*window+microbatch]
                                row=converted['train'][progress['row_identity']['matching_source_indices'][0]]
                            batch=trainer._prepare_inputs(trainer.data_collator([row]))
                            case['microbatches'].append(progress);write_json(folder/'run.json',record)
                            with torch.autocast('cuda',dtype=torch.bfloat16):
                                loss,metrics=trainer.get_batch_loss_metrics(model,batch,train_eval='train' if split=='train' else 'eval')
                            if not bool(torch.isfinite(loss)):raise ValueError('nonfinite actual pair profile loss')
                            losses.append(float(loss.detach())/iterations)
                            torch.cuda.synchronize()
                            progress.update(status='forward_completed',forward_completed_at=now(),
                                allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved())
                            write_json(folder/'run.json',record)
                            if split=='train':
                                del batch
                                progress['empty_cache']=clear_unused_train_cache(torch)
                                loss=loss/iterations
                                progress.update(status='backward_started');write_json(folder/'run.json',record)
                                loss.backward();verify_reference_gradients()
                                torch.cuda.synchronize()
                                record['reference_gradient_checks']=record.get('reference_gradient_checks',0)+1
                            progress.update(status='completed',finished_at=now(),
                                allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved())
                            write_json(folder/'run.json',record)
                            if split!='train':del batch
                            del loss,metrics
                    grad=None
                    if split=='train':
                        grad=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.))
                        if not 0<grad<float('inf'):raise ValueError('no finite profile gradient')
                        trainer.optimizer.step();updates+=1
                        record['allocator_optimizer_updates' if is_window else 'shape_optimizer_updates']+=1
                        record.update(training_performed=True,optimizer_updates=updates)
                    trainer.optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize()
                    case.update(status='completed',microbatch_count=iterations,diagnostic_loss_not_for_selection=sum(losses),
                        gradient_norm_before_clip=grad,seconds=time.perf_counter()-tick,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                    write_json(folder/'run.json',record)
            record['coverage_verification']=validate_profile_coverage(record,converted,kind='dpo',accumulation=4)
            record['allocator_coverage_verification']=validate_allocator_profile(record,order)
            record['policy_after']=phash('policy');record['reference_after']=phash('reference')
            if record['reference_after']!=record['reference_before']:raise ValueError('profile changed frozen reference')
            if record['policy_after']==record['policy_before'] or not updates:raise ValueError('profile made no actual train-only update')
            record.update(status='completed',exit_code=0,training_performed=True,optimizer_updates=updates,
                parameters_changed=True,profile_adapter_excluded_from_all_experiments=True,
                peak_allocated_bytes=max(c['peak_allocated_bytes'] for c in record['cases']+record['allocator_sequence_windows']),
                peak_reserved_bytes=max(c['peak_reserved_bytes'] for c in record['cases']+record['allocator_sequence_windows']))
            record['source_unchanged']=verify_source(ROOT,identity['source_manifest']);record['finished_at']=now()
            if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
            write_json(folder/'run.json',record)
            print({'status':record['status'],'path':str(folder/'run.json'),'profile_only':True})
            return record['exit_code']
        record['training_attempted']=True;write_json(folder/'run.json',record)
        trainer.train(); trainer.save_state(); trainer.save_model(str(output))
        expected_updates=args.epochs*((len(converted['train'])+3)//4)
        if trainer.state.global_step!=expected_updates or len(record['formal_microbatches'])!=args.epochs*len(converted['train']):
            raise ValueError('actual full epochs/tail accumulation budget differs')
        record['formal_budget_verified']={'expected_updates':expected_updates,'actual_microbatches':len(record['formal_microbatches']),
            'first_eight_match_profile':True,'tail_window_size':len(converted['train'])%4 or 4}
        record['best_checkpoint_restore']=trainer.best_adapter_restore
        from agentposttrain.training_events import export_training_events
        record['tensorboard']=export_training_events(trainer,output/'tensorboard',folder/'tensorboard')
        # Preserve a simple selected policy adapter folder for the shared scorer.
        selected=output / 'selected_policy';model.save_pretrained(str(selected),selected_adapters=['policy'],safe_serialization=True)
        selected=selected / 'policy'
        from safetensors.torch import load_file
        best_weights=load_file(str(Path(trainer.state.best_model_checkpoint)/'policy/adapter_model.safetensors'),device='cpu')
        exported_weights=load_file(str(selected/'adapter_model.safetensors'),device='cpu')
        if set(best_weights)!=set(exported_weights) or any(not torch.equal(best_weights[k],exported_weights[k]) for k in best_weights):
            raise ValueError('exported policy differs from validation-selected checkpoint')
        record['selected_export_matches_best_tensors']=True
        record['policy_after']=phash('policy');record['reference_after']=phash('reference')
        if record['reference_before']!=record['reference_after']: raise ValueError('frozen SFT reference changed')
        if record['policy_before']==record['policy_after']: raise ValueError('DPO made no actual parameter change')
        if trainer.state.global_step<=0 or not trainer.state.best_model_checkpoint: raise ValueError('no validation-selected optimizer result')
        record.update(status='completed',exit_code=0,training_performed=True,optimizer_updates=trainer.state.global_step,
            selected_validation_loss=trainer.state.best_metric,selected_checkpoint=trainer.state.best_model_checkpoint,
            adapter_directory=str(selected),checkpoint_root=str(output),
            checkpoint_files_sha256={p.relative_to(selected).as_posix():sha256(p) for p in selected.rglob('*') if p.is_file()},
            full_checkpoint_files_sha256={p.relative_to(output).as_posix():sha256(p) for p in output.rglob('*') if p.is_file()},
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        (folder / 'trainer_state.json').write_bytes((output / 'trainer_state.json').read_bytes())
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc));traceback.print_exc()
    record['source_unchanged']=verify_source(ROOT,identity['source_manifest'])
    if not record['source_unchanged']: record.update(status='failed',exit_code=1,source_error='source changed')
    record['finished_at']=now();write_json(folder / 'run.json',record)
    print({'status':record['status'],'path':str(folder / 'run.json')})
    return record['exit_code']


if __name__=='__main__':
    raise SystemExit(main())
