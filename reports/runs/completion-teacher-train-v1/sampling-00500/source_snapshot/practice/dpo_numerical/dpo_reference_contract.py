"""CPU control: actual TRL updates with PEFT policy and frozen SFT reference.

Tiny random Qwen2 and artificial token sequences check trainer integration only;
they are not Qwen7B training, a model quality result, or a sandbox experiment.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, sys, traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  WANDB_DISABLED='true', TOKENIZERS_PARALLELISM='false')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args(); output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    source_sha=sha(__file__); (output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    record={'status':'running','started_at':now(),'scope':__doc__,'source_sha256':source_sha,'cases':[]}
    def save():
        (output/'run.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    save()
    try:
        import torch, trl, transformers, peft
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, TrainerCallback
        from peft import LoraConfig, get_peft_model, PeftModel
        from datasets import Dataset
        from trl import DPOConfig, DPOTrainer
        torch.set_num_threads(2); torch.manual_seed(20261212)
        if trl.__version__!='0.24.0' or transformers.__version__!='4.57.6':
            raise ValueError('Use the pinned project training environment')
        record['environment']={'python':sys.version,'torch':torch.__version__,'trl':trl.__version__,
                               'transformers':transformers.__version__,'peft':peft.__version__,'device':'cpu'}
        vocab={'<pad>':0,'<bos>':1,'<eos>':2,'<unk>':3,**{f't{i}':i for i in range(4,97)}}
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab,unk_token='<unk>')),
            pad_token='<pad>',bos_token='<bos>',eos_token='<eos>',unk_token='<unk>')
        config=Qwen2Config(vocab_size=97,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,bos_token_id=1,
            eos_token_id=2,pad_token_id=0,attention_dropout=0.,use_cache=False)
        initial=Qwen2ForCausalLM(config).float()
        lora=LoraConfig(r=2,lora_alpha=4,lora_dropout=.0,task_type='CAUSAL_LM',
                        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])
        sft=get_peft_model(copy.deepcopy(initial),lora)
        with torch.no_grad():
            for name,p in sft.named_parameters():
                if 'lora_B' in name:p.uniform_(-.01,.01)
        sft_dir=output/'initial_random_adapter';sft.save_pretrained(sft_dir,safe_serialization=True)
        rows=[{'prompt_input_ids':[1,10+i,20+i][:2+i%2],
               'chosen_input_ids':[40+i,50+i,2], 'rejected_input_ids':[60+i,2]} for i in range(8)]
        validation=Dataset.from_list([{'prompt_input_ids':[1,30+i],
            'chosen_input_ids':[70+i,2],'rejected_input_ids':[80+i,81+i,2]} for i in range(2)])
        class FrozenTokens(DPOTrainer):
            def _prepare_dataset(self,dataset,processing_class,args,dataset_name):return dataset
            def _load_best_model(self):
                from named_lora_checkpoint import restore_named_lora
                self.selected_policy_reload_receipt=restore_named_lora(
                    self.model,Path(self.state.best_model_checkpoint)/'policy',adapter_name='policy')
        def identity(model,adapter):
            h=hashlib.sha256(); count=0
            for name,p in model.named_parameters():
                if 'lora_' in name and f'.{adapter}.' in name:
                    if not bool(torch.isfinite(p).all()):raise AssertionError('nonfinite adapter')
                    h.update(name.replace(f'.{adapter}.','.ADAPTER.').encode())
                    h.update(p.detach().float().cpu().numpy().tobytes());count+=p.numel()
            if not count:raise AssertionError('missing adapter')
            return {'sha256':h.hexdigest(),'parameters':count}
        for beta in (.1,.2):
            folder=output/f'beta-{beta}';folder.mkdir()
            model=PeftModel.from_pretrained(copy.deepcopy(initial),sft_dir,adapter_name='policy',is_trainable=True)
            model.load_adapter(sft_dir,adapter_name='reference',is_trainable=False)
            model.set_adapter('policy');model.enable_input_require_grads();model.config.use_cache=False
            before=identity(model,'policy'); reference=identity(model,'reference')
            if before!=reference:raise AssertionError('initial adapters differ')
            checks=[]
            class Audit(TrainerCallback):
                def on_pre_optimizer_step(self,args,state,control,**kwargs):
                    if identity(model,'reference')!=reference:raise AssertionError('reference changed before update')
                    bad=[name for name,p in model.named_parameters() if '.reference.' in name and p.grad is not None and bool((p.grad!=0).any())]
                    if bad:raise AssertionError('reference gradient: '+str(bad))
                    checks.append(state.global_step)
            options=DPOConfig(output_dir=str(folder/'checkpoints'),beta=beta,loss_type='sigmoid',learning_rate=5e-6,
                num_train_epochs=2,per_device_train_batch_size=1,per_device_eval_batch_size=1,
                gradient_accumulation_steps=4,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
                use_cpu=True,bf16=False,fp16=False,optim='adamw_torch',weight_decay=0.,max_grad_norm=1.,
                warmup_ratio=.1,lr_scheduler_type='cosine',model_adapter_name='policy',ref_adapter_name='reference',
                precompute_ref_log_probs=True,precompute_ref_batch_size=1,use_logits_to_keep=True,
                max_length=64,max_prompt_length=None,max_completion_length=None,eval_strategy='epoch',save_strategy='epoch',
                load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,
                logging_steps=1,report_to=[],seed=20261212,data_seed=20261212,dataloader_num_workers=0,
                dataloader_pin_memory=False,disable_tqdm=True,remove_unused_columns=False)
            trainer=FrozenTokens(model=model,ref_model=None,args=options,processing_class=tokenizer,
                                 train_dataset=Dataset.from_list(rows),eval_dataset=validation,callbacks=[Audit()])
            trainer.train(); trainer.save_state()
            after=identity(model,'policy'); final_reference=identity(model,'reference')
            if after==before or final_reference!=reference:raise AssertionError('wrong policy/reference parameter outcome')
            if trainer.state.global_step!=4 or len(checks)!=4 or not trainer.state.best_model_checkpoint:
                raise AssertionError('missing real updates/validation checkpoint')
            # Independently reopen the selected checkpoint, rather than trusting
            # that load_best_model_at_end loaded the intended named adapter.
            selected=Path(trainer.state.best_model_checkpoint)/'policy'
            reloaded=PeftModel.from_pretrained(copy.deepcopy(initial),selected,adapter_name='policy')
            if identity(reloaded,'policy')!=after:raise AssertionError('loaded policy differs from validation-selected checkpoint')
            selected_export=folder/'selected_export'
            model.save_pretrained(selected_export,selected_adapters=['policy'],safe_serialization=True)
            export_model=PeftModel.from_pretrained(copy.deepcopy(initial),selected_export/'policy',adapter_name='policy')
            if identity(export_model,'policy')!=after:raise AssertionError('selected export differs from trained model')
            case={'beta':beta,'optimizer_updates':trainer.state.global_step,'reference_gradient_checks':len(checks),
                  'policy_before':before,'policy_after':after,'reference_before':reference,'reference_after':final_reference,
                  'validation_selected_checkpoint':str(selected),'best_validation_loss':trainer.state.best_metric,
                  'selected_checkpoint_reloaded_identically':True,'export_reloaded_identically':True,
                  'selected_policy_reload':trainer.selected_policy_reload_receipt,
                  'reference_precomputed':trainer._precomputed_train_ref_log_probs and trainer._precomputed_eval_ref_log_probs,
                  'passed':True}
            record['cases'].append(case);save();print(json.dumps(case),flush=True)
        record.update(status='completed',exit_code=0)
    except Exception as exc:
        traceback.print_exc();record.update(status='failed',exit_code=1,error=type(exc).__name__+': '+str(exc))
    record.update(finished_at=now(),source_unchanged=sha(__file__)==source_sha)
    record['artifact_sha256']={p.relative_to(output).as_posix():sha(p) for p in output.rglob('*') if p.is_file() and p.name!='run.json'}
    save();return record['exit_code']

if __name__=='__main__':raise SystemExit(main())
