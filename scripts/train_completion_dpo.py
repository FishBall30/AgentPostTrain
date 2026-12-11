"""Actual TRL DPO with frozen SFT reference adapter and audited action tokens."""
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
from agentposttrain.named_lora_checkpoint import restore_named_lora
from sample_preferences import verified_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-run",type=Path,required=True)
    parser.add_argument("--preferences",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--beta",type=float,choices=[.1,.2],required=True)
    parser.add_argument("--epochs",type=int,default=2)
    parser.add_argument('--profile-only',action='store_true',help='One longest real pair update; discarded, never a selected model')
    parser.add_argument('--profile-run',type=Path,help='Completed longest-pair profile on these exact inputs required before full training')
    parser.add_argument("--allow-dirty",action="store_true")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 5: parser.error("epochs outside [1,5]")
    identity = source_identity(ROOT)
    if not identity["working_tree_clean"] and not args.allow_dirty: parser.error("commit code first")
    folder=args.output.resolve(); folder.mkdir(parents=True,exist_ok=False)
    record={"status":"running","started_at":now(),**identity,"framework":"TRL DPOTrainer",
            "training_performed":False,"beta":args.beta,
            "profile_only":args.profile_only,"use_logits_to_keep":True,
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
            record['longest_pair_profile_sha256']=sha256(args.profile_run)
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
        import trl
        from datasets import Dataset
        from peft import PeftModel, prepare_model_for_kbit_training
        from transformers import TrainerCallback
        from trl import DPOConfig,DPOTrainer
        engine=LocalQuantizedModel(ROOT / 'artifacts/models/qwen7b',ROOT / 'data/manifests/completion_qwen7b.json')
        base=prepare_model_for_kbit_training(engine.model,use_gradient_checkpointing=True)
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
        config=DPOConfig(output_dir=str(output),beta=args.beta,loss_type='sigmoid',learning_rate=5e-6,
            num_train_epochs=args.epochs,per_device_train_batch_size=1,per_device_eval_batch_size=1,
            gradient_accumulation_steps=4,gradient_checkpointing=True,bf16=True,fp16=False,
            optim='adamw_torch',weight_decay=0.,max_grad_norm=1.,warmup_ratio=.1,lr_scheduler_type='cosine',
            model_adapter_name='policy',ref_adapter_name='reference',precompute_ref_log_probs=True,precompute_ref_batch_size=1,
            max_length=4096,max_prompt_length=None,max_completion_length=None,
            use_logits_to_keep=True,
            eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,
            metric_for_best_model='eval_loss',greater_is_better=False,logging_steps=1,report_to=[],
            seed=20261211,data_seed=20261211,dataloader_num_workers=0,dataloader_pin_memory=False,disable_tqdm=True,
            remove_unused_columns=False)
        write_json(folder / 'trl_config.json',config.to_dict())
        class FrozenTokensDPO(DPOTrainer):
            def _prepare_dataset(self,dataset,processing_class,args,dataset_name):
                # These IDs came from one official full-sequence tokenization.
                # Skip TRL's independent prompt/completion tokenization and its
                # truncation; all length/boundary checks ran before this point.
                return dataset
            def _load_best_model(self):
                record['best_checkpoint_restore']=restore_named_lora(
                    self.model,Path(self.state.best_model_checkpoint)/'policy',adapter_name='policy')
        def verify_reference_gradients():
            if any(p.grad is not None and bool((p.grad!=0).any()) for name,p in model.named_parameters()
                   if 'lora_' in name and '.reference.' in name):
                raise ValueError('frozen reference acquired a nonzero gradient')
        class ReferenceAudit(TrainerCallback):
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                verify_reference_gradients()
                record['reference_gradient_checks']=record.get('reference_gradient_checks',0)+1
        trainer=FrozenTokensDPO(model=model,ref_model=None,args=config,
            processing_class=engine.tokenizer,train_dataset=Dataset.from_list(arrays['train']),
            eval_dataset=Dataset.from_list(arrays['validation']),callbacks=[ReferenceAudit()])
        record.update(framework_version=trl.__version__,sft_run_sha256=sha256(args.sft_run),
                      preference_run_sha256=sha256(args.preferences / 'run.json'),input_counts={k:len(v) for k,v in arrays.items()})
        write_json(folder / 'run.json',record)
        if args.profile_only:
            row=max(arrays['train'],key=lambda r:len(r['prompt_input_ids'])+max(len(r['chosen_input_ids']),len(r['rejected_input_ids'])))
            batch=trainer._prepare_inputs(trainer.data_collator([row]))
            trainer.create_optimizer();model.train();trainer.optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();tick=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,metrics=trainer.get_batch_loss_metrics(model,batch,train_eval='train')
            if not bool(torch.isfinite(loss)):raise ValueError('nonfinite actual longest-pair loss')
            loss.backward();verify_reference_gradients();record['reference_gradient_checks']=1
            grad=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.))
            trainer.optimizer.step();trainer.optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize()
            record['policy_after']=phash('policy');record['reference_after']=phash('reference')
            if record['reference_after']!=record['reference_before']:raise ValueError('profile changed frozen reference')
            if record['policy_after']==record['policy_before'] or not 0<grad<float('inf'):raise ValueError('profile made no finite actual update')
            record.update(status='completed',exit_code=0,training_performed=True,optimizer_updates=1,
                parameters_changed=True,profile_adapter_excluded_from_all_experiments=True,
                longest_pair_sha256=hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                prompt_tokens=len(row['prompt_input_ids']),chosen_tokens=len(row['chosen_input_ids']),rejected_tokens=len(row['rejected_input_ids']),
                loss=float(loss.detach()),gradient_norm_before_clip=grad,step_seconds=time.perf_counter()-tick,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
            record['source_unchanged']=verify_source(ROOT,identity['source_manifest']);record['finished_at']=now()
            if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
            write_json(folder/'run.json',record)
            print({'status':record['status'],'path':str(folder/'run.json'),'profile_only':True})
            return record['exit_code']
        trainer.train(); trainer.save_state(); trainer.save_model(str(output))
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
