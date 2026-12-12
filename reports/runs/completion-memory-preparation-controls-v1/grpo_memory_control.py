"""Tiny CPU GRPO integration control with actual generation and continuation.

The artificial three-token action alphabet and arithmetic rewards test trainer
hooks, grouping, mode restoration and updates; this derived control starts with LoRA dropout .05 and verifies GRPO disable_dropout reaches every actual PEFT Dropout module. No business sandbox/model
quality or 7B memory result is claimed.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys,traceback
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))

os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                  WANDB_DISABLED='true',TOKENIZERS_PARALLELISM='false')

def now():return datetime.now(timezone.utc).isoformat()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    initial_source=sha(__file__);(output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    record={'status':'running','started_at':now(),'source_sha256':initial_source,'scope':__doc__,'groups':[]}
    def save():(output/'run.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    save()
    try:
        import torch,trl,transformers,peft
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast,Qwen2Config,Qwen2ForCausalLM,TrainerCallback
        from peft import LoraConfig,get_peft_model
        from datasets import Dataset
        from trl import GRPOConfig
        from agentposttrain.grpo_checkpointing import NonReentrantGRPOTrainer as GRPOTrainer
        from agentposttrain.frozen_base_preparation import prepare_frozen_bf16_base
        if trl.__version__!='0.24.0' or transformers.__version__!='4.57.6':raise ValueError('Use pinned project libraries')
        if torch.cuda.is_available():raise ValueError('CPU-only control required')
        torch.set_num_threads(2);torch.manual_seed(20261212)
        record['environment']={'python':sys.version,'torch':torch.__version__,'trl':trl.__version__,
                               'transformers':transformers.__version__,'peft':peft.__version__,'device':'cpu'}
        vocab={'<pad>':0,'<bos>':1,'<eos>':2,'<unk>':3,**{f't{i}':i for i in range(4,16)}}
        raw=Tokenizer(WordLevel(vocab,unk_token='<unk>'));raw.pre_tokenizer=Whitespace()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,pad_token='<pad>',bos_token='<bos>',
            eos_token='<eos>',unk_token='<unk>',padding_side='left')
        # Qwen2 consumes token IDs and an attention mask, not segment IDs.
        # The generic fast-tokenizer default would emit unsupported token_type_ids.
        tokenizer.model_input_names=['input_ids','attention_mask']
        tokenizer.chat_template="{% for message in messages %}{{ message['content'] + ' ' }}{% endfor %}"
        base=Qwen2ForCausalLM(Qwen2Config(vocab_size=16,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=64,
            eos_token_id=2,bos_token_id=1,pad_token_id=0,use_cache=False,attention_dropout=0.)).to(dtype=torch.bfloat16)
        record['base_preparation']=prepare_frozen_bf16_base(base)
        record['base_preparation_source_sha256']=sha(Path(__file__).parent/'src/agentposttrain/frozen_base_preparation.py')
        model=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,lora_dropout=.05,task_type='CAUSAL_LM',
                                          target_modules=['q_proj','v_proj']))
        def dropout_state():
            return {name:float(module.p) for name,module in model.named_modules() if isinstance(module,torch.nn.Dropout)}
        record['dropout_before_trainer']=dropout_state()
        frozen_base_before={name:parameter.detach().clone() for name,parameter in model.named_parameters() if 'lora_' not in name}
        if not record['dropout_before_trainer'] or set(record['dropout_before_trainer'].values())!={.05}:
            raise AssertionError('Expected actual nonzero PEFT Dropout modules before GRPOTrainer')

        def parameter_hash():
            h=hashlib.sha256();count=0
            for name,p in model.named_parameters():
                if p.requires_grad:
                    if 'lora_' not in name or not bool(torch.isfinite(p).all()):raise AssertionError('Unexpected trainable state')
                    h.update(name.encode());h.update(p.detach().float().cpu().numpy().tobytes());count+=p.numel()
            return {'sha256':h.hexdigest(),'parameters':count}
        def checkpoint_modes():
            modes={}
            for name,module in model.named_modules():
                function=getattr(module,'_gradient_checkpointing_func',None)
                if function is not None:
                    modes[name]=getattr(function,'keywords',{}).get('use_reentrant','unspecified_default_true')
            return modes
        before=parameter_hash();optimizer_checks=[]
        record['actual_checkpoint_modes']=[]
        contexts={'first':[{'role':'user','content':'t6 t7'}],
                  'second':[{'role':'user','content':'t8 t9 t10'}]}
        suppressed=[i for i in range(16) if i not in (2,4,5)]
        def episode_reward(prompts,completions,completion_ids,context_id,trainer_state,**kwargs):
            if not(len(prompts)==len(completions)==len(completion_ids)==len(context_id)==4):
                raise AssertionError('Expected one actual group of four')
            if len(set(context_id))!=1:raise AssertionError('Reward group mixed contexts')
            record['actual_checkpoint_modes'].append({'stage':'reward_entry','step':trainer_state.global_step,'modes':checkpoint_modes()})
            values=[];observations=[]
            for prompt,ids,cid in zip(prompts,completion_ids,context_id):
                if prompt!=contexts[cid] or not ids or any(type(t)is not int for t in ids):
                    raise AssertionError('Prompt/context/token hook contract differs')
                was_training=model.training;model.eval()
                prefix=tokenizer.apply_chat_template(prompt,tokenize=True,return_dict=False,add_generation_prompt=True)
                # Actual current-policy continuation inside the reward hook,
                # analogous to the project's bounded environment continuation.
                sequence=torch.tensor([prefix+ids]);mask=torch.ones_like(sequence)
                try:
                    with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
                        continuation_autocast_enabled=torch.is_autocast_enabled('cpu')
                        continuation_autocast_dtype=str(torch.get_autocast_dtype('cpu'))
                        generated=model.generate(input_ids=sequence,attention_mask=mask,
                            do_sample=False,max_new_tokens=2,use_cache=True,pad_token_id=0,eos_token_id=2,
                            suppress_tokens=suppressed)
                finally:model.train(was_training)
                if model.training!=was_training:raise AssertionError('Reward changed model mode')
                tail=generated[0,sequence.shape[1]:].tolist()
                if not tail:raise AssertionError('No actual continuation returned')
                value=float(sum(ids)+sum(tail))/100.
                observations.append({'context_id':cid,'first_action_ids':ids,'continuation_ids':tail,
                                     'raw_completion':completions[len(observations)],'reward':value,
                                     'model_training_before':was_training,'model_training_after':model.training,
                                     'continuation_autocast_enabled':continuation_autocast_enabled,
                                     'continuation_autocast_dtype':continuation_autocast_dtype})
                values.append(value)
            record['groups'].append({'step':trainer_state.global_step,'samples':observations,
                                     'distinct_rewards':len(set(values))});save()
            return values
        class GradAudit(TrainerCallback):
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                record['actual_checkpoint_modes'].append({'stage':'pre_optimizer','step':state.global_step,'modes':checkpoint_modes()})
                grad=0.
                for p in model.parameters():
                    if p.requires_grad and p.grad is not None:
                        if not bool(torch.isfinite(p.grad).all()):raise AssertionError('Nonfinite gradient')
                        grad+=float(p.grad.detach().square().sum())
                if any(parameter.grad is not None for name,parameter in model.named_parameters() if 'lora_' not in name):
                    raise AssertionError('Frozen base acquired a gradient')
                optimizer_checks.append({'step':state.global_step,'squared_gradient_norm':grad})
        config=GRPOConfig(output_dir=str(output/'checkpoint'),max_steps=2,learning_rate=.001,
            per_device_train_batch_size=1,gradient_accumulation_steps=4,num_generations=4,
            max_prompt_length=None,max_completion_length=6,temperature=1.,top_p=1.,top_k=0,
            generation_kwargs={'suppress_tokens':suppressed},beta=0.,num_iterations=1,
            use_cpu=True,bf16=True,fp16=False,gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant':False},
            loss_type='grpo',scale_rewards='group',importance_sampling_level='token',disable_dropout=True,
            optim='adamw_torch',weight_decay=0.,max_grad_norm=1.,warmup_ratio=0.,
            report_to=[],logging_steps=1,save_strategy='no',eval_strategy='no',
            seed=20261212,data_seed=20261212,dataloader_num_workers=0,dataloader_pin_memory=False,
            disable_tqdm=True,use_vllm=False,mask_truncated_completions=True,log_completions=False)
        (output/'config.json').write_text(json.dumps(config.to_dict(),indent=2,default=str)+'\n',encoding='utf-8')
        trainer=GRPOTrainer(model=model,reward_funcs=episode_reward,args=config,
            train_dataset=Dataset.from_list([{'prompt':value,'context_id':key} for key,value in contexts.items()]),
            processing_class=tokenizer,callbacks=[GradAudit()])
        record['checkpoint_restorations']=trainer.checkpoint_restorations
        record['gradient_forward_checks']=trainer.gradient_forward_checks
        record['generation_autocast_records']=trainer.generation_autocast_records
        record['checkpoint_extension_sha256']=sha(Path(__file__).parent/'src/agentposttrain/grpo_checkpointing.py')
        embedding=model.get_input_embeddings()
        probe=embedding(torch.tensor([[0]],device=embedding.weight.device))
        record['input_embedding_output_requires_grad']=probe.requires_grad
        if not probe.requires_grad:raise AssertionError('Input gradient hook ineffective')
        del probe
        record['dropout_after_trainer']=dropout_state()
        if any(dropout_state().values()):raise AssertionError('disable_dropout did not reach PEFT modules')
        trainer.train();trainer.save_state();trainer.save_model(str(output/'adapter'))
        if len(trainer.generation_autocast_records)!=2 or not all(row['actual_autocast_enabled'] and row['configured_bf16'] for row in trainer.generation_autocast_records):
            raise AssertionError('Actual configured BF16 generation autocast missing')
        if not all(row['actual_autocast_enabled'] for row in trainer.gradient_forward_checks):
            raise AssertionError('Actual logprob autocast missing')
        if not all(item['continuation_autocast_enabled'] for group in record['groups'] for item in group['samples']):
            raise AssertionError('Actual reward continuation autocast missing')
        if not all(torch.equal(dict(model.named_parameters())[name].detach(),value) for name,value in frozen_base_before.items()):
            raise AssertionError('Frozen base changed')
        record['frozen_base_gradients_absent_and_values_unchanged']=True
        record['dropout_after_training']=dropout_state()
        record['gradient_checkpointing_enabled']=bool(model.is_gradient_checkpointing)
        record['model_config_use_cache']=model.config.use_cache
        record['actual_gradient_checkpointing_kwargs']=config.gradient_checkpointing_kwargs
        if any(dropout_state().values()) or not model.is_gradient_checkpointing or model.config.use_cache:
            raise AssertionError('Dropout/GC/training-cache contract drift')

        if any(value is not False for row in record['actual_checkpoint_modes'] for value in row['modes'].values()):
            raise AssertionError('Actual reward/optimizer checkpoint mode drifted')
        if not trainer.gradient_forward_checks or any(row['actual_use_reentrant'] is not False for row in trainer.gradient_forward_checks):
            raise AssertionError('No audited non-reentrant actual gradient forwards')
        if len({row['input_embedding_hooks_after'] for row in trainer.checkpoint_restorations})!=1:
            raise AssertionError('Repeated input gradient hooks accumulated')
        after=parameter_hash()
        if trainer.state.global_step!=2 or len(optimizer_checks)!=2 or len(record['groups'])!=2:
            raise AssertionError('Unexpected optimizer/group counts')
        if before==after or not any(c['squared_gradient_norm']>0 for c in optimizer_checks):
            raise AssertionError('No actual finite policy learning signal')
        if not any(g['distinct_rewards']>1 for g in record['groups']):
            raise AssertionError('All control groups were homogeneous')
        record.update(status='completed',exit_code=0,parameters_before=before,parameters_after=after,
                      optimizer_updates=trainer.state.global_step,optimizer_gradient_checks=optimizer_checks,
                      sampled_first_actions=sum(len(g['samples']) for g in record['groups']),
                      actual_continuations=sum(len(g['samples']) for g in record['groups']),
                      frozen_reference='none; beta=0 by explicit control configuration',
                      tokenizer_scope='Artificial whitespace chat template; generation restricts alphabet to EOS, t4, t5')
    except Exception as exc:
        traceback.print_exc();record.update(status='failed',exit_code=1,error=type(exc).__name__+': '+str(exc))
    record.update(finished_at=now(),source_unchanged=sha(__file__)==initial_source)
    record['artifacts_sha256']={p.relative_to(output).as_posix():sha(p) for p in output.rglob('*') if p.is_file() and p!=output/'run.json'}
    save();return record['exit_code']

if __name__=='__main__':raise SystemExit(main())
