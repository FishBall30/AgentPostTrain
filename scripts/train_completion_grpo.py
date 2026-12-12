"""Small actual TRL GRPO action update with real sandbox continuation rewards.

Exploratory local variant: beta=0 (no KL), four current-policy actions per
observed train context. Only that action receives policy loss. Its reward is
the .3/.5/.2 whole-episode heuristic after actual current-policy continuation.
This is not a reproduction of DeepSeekMath or full-trajectory policy loss.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / 'src'))
from agentposttrain.completion_evidence import now,source_identity,verify_source,write_json,write_jsonl,read_jsonl
from agentposttrain.completion_tasks import digest
from agentposttrain.completion_preferences import reward_components
from agentposttrain.dialogue import DialogueSession
from agentposttrain.local_model import LocalQuantizedModel
from agentposttrain.model_assets import sha256
from agentposttrain.recorded_generation import recorded_batch
from sample_preferences import verified_adapter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sft-run',type=Path,required=True)
    parser.add_argument('--preferences',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=8)
    parser.add_argument('--allow-dirty',action='store_true')
    args=parser.parse_args()
    if not 1<=args.steps<=32: parser.error('steps outside [1,32]')
    identity=source_identity(ROOT)
    if not identity['working_tree_clean'] and not args.allow_dirty: parser.error('commit source first')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    record={'status':'running','started_at':now(),**identity,'framework':'TRL GRPOTrainer',
            'training_performed':False,'scope':__doc__,'kl_beta':0.,'reward_weights':{'format':.3,'execution':.5,'efficiency':.2}}
    write_json(folder / 'run.json',record)
    rewards=[]
    try:
        pref=json.loads((args.preferences / 'run.json').read_text(encoding='utf-8'))
        if pref.get('status')!='completed' or not pref.get('source_unchanged') or pref['sft_run_sha256']!=sha256(args.sft_run):
            raise ValueError('completed exact SFT sampling source required')
        for name,value in pref['artifacts_sha256'].items():
            if sha256(args.preferences / name)!=value: raise ValueError('preference input changed')
        tasks={t['task_id']:t for t in read_jsonl(args.preferences / 'tasks.private.jsonl')}
        contexts={}
        pairs=read_jsonl(args.preferences / 'pairs.jsonl.gz')
        records={digest(r):r for p in sorted((args.preferences / 'rollouts').rglob('batch-*.jsonl.gz')) for r in read_jsonl(p)}
        for pair in pairs:
            if pair['split']!='train': continue
            source=records[pair['chosen_rollout_sha256']]
            prefix=source['events'][:pair['assistant_event_index']]
            task=tasks[pair['task_id']]
            session=DialogueSession(task)
            for e in prefix: session.advance(e['raw_response'],model_metadata=e.get('model_metadata'))
            if session.done or digest(session.messages())!=digest(pair['messages']): raise ValueError('observed prefix mismatch')
            cid=digest([task['task_id'],pair['messages']])
            contexts[cid]={'task':task,'prefix':prefix,'messages':pair['messages']}
            if len(contexts)>=26: break
        if not contexts: raise ValueError('no authentic train contexts; no fabricated GRPO tasks')
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_DISABLED='true',TOKENIZERS_PARALLELISM='false')
        import torch
        import trl
        from datasets import Dataset
        from peft import PeftModel
        from agentposttrain.frozen_base_preparation import prepare_frozen_bf16_base
        from trl import GRPOConfig
        from agentposttrain.grpo_checkpointing import NonReentrantGRPOTrainer
        from transformers import TrainerCallback
        adapter=verified_adapter(args.sft_run)
        engine=LocalQuantizedModel(ROOT / 'artifacts/models/qwen7b',ROOT / 'data/manifests/completion_qwen7b.json')
        model=engine.model
        record['base_preparation']=prepare_frozen_bf16_base(model)
        if not record['base_preparation']['model_is_loaded_in_4bit']:
            raise ValueError('actual NF4 base required for this GPU experiment')
        write_json(folder/'run.json',record)
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=True,local_files_only=True)
        engine.model=model;model.config.use_cache=False
        def phash():
            h=hashlib.sha256();count=0
            for name,p in model.named_parameters():
                if p.requires_grad:
                    if 'lora_' not in name or not bool(torch.isfinite(p).all()): raise ValueError('unexpected trainable parameter')
                    h.update(name.encode());h.update(p.detach().float().cpu().numpy().tobytes());count+=p.numel()
            return {'sha256':h.hexdigest(),'parameters':count}
        record['adapter_before']=phash()
        dataset=[];context_decisions=[]
        for cid,ctx in contexts.items():
            ids=engine.tokenizer.apply_chat_template(ctx['messages'],tokenize=True,return_dict=False,add_generation_prompt=True)
            context_decisions.append({'context_id':cid,'prompt_tokens':len(ids),'accepted':len(ids)+256<=4096,
                                      'reason':None if len(ids)+256<=4096 else 'CONTEXT_LIMIT; no truncation'})
            if len(ids)+256>4096: continue
            dataset.append({'prompt':ctx['messages'],'context_id':cid})
        write_jsonl(folder/'context.decisions.jsonl',context_decisions)
        if not dataset: raise ValueError('all complete contexts exceed length; no truncation')
        def episode_reward(prompts,completions,completion_ids,context_id,trainer_state,**kwargs):
            values=[]
            for token_ids,cid in zip(completion_ids,context_id):
                ctx=contexts[cid];session=DialogueSession(ctx['task'])
                for e in ctx['prefix']: session.advance(e['raw_response'],model_metadata=e.get('model_metadata'))
                eos=engine.tokenizer.eos_token_id
                ended=eos in token_ids;stop=token_ids.index(eos) if ended else len(token_ids)
                raw=engine.tokenizer.decode(token_ids[:stop],skip_special_tokens=False)
                reward_index=len(rewards)
                write_json(folder/'rewards'/f'raw-{reward_index:05d}-first.json',
                    {'context_id':cid,'global_step':trainer_state.global_step,
                     'messages':session.messages(),'first_action_ids':token_ids,'raw_response':raw,
                     'finish_reason':'stop' if ended else 'length',
                     'scope':'actual TRL current-policy action before sandbox execution; not a completed reward'})
                session.advance(raw,model_metadata={'finish_reason':'stop' if ended else 'length',
                    'output_ids':token_ids,'source':'actual TRL current-policy group generation'})
                was_training=model.training;model.eval()
                continuation_step=0
                continuation_autocast_checks=[]
                try:
                    while not session.done:
                        rendered=engine.tokenizer.apply_chat_template(session.messages(),tokenize=False,add_generation_prompt=True)
                        if len(engine.tokenizer(rendered,add_special_tokens=False)['input_ids'])+256>engine.max_context:
                            session.abort('CONTEXT_LIMIT',attempted=False);break
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            continuation_autocast_checks.append({'turn':continuation_step,
                                'actual_autocast_enabled':torch.is_autocast_enabled('cuda'),
                                'autocast_dtype':str(torch.get_autocast_dtype('cuda'))})
                            output=recorded_batch(engine,[session.messages()],folder/'raw_continuations',
                                f'reward-{reward_index:05d}-turn-{continuation_step:03d}',temperature=0.,max_new_tokens=256)[0]
                        continuation_step+=1
                        session.advance(output['text'],model_metadata=output)
                finally:
                    model.train(was_training)
                trajectory=session.record();components=reward_components(ctx['task'],trajectory)
                item={'context_id':cid,'global_step':trainer_state.global_step,'first_action_ids':token_ids,
                      'reward':components,'trajectory':trajectory,'continuation_autocast_checks':continuation_autocast_checks}
                rewards.append(item);values.append(components['total'])
                write_json(folder / 'rewards' / f'{len(rewards)-1:05d}.json',item)
            return values
        output=ROOT / 'checkpoints/completion' / folder.name
        if output.exists(): raise ValueError('output exists')
        (folder / 'rewards').mkdir()
        config=GRPOConfig(output_dir=str(output),max_steps=args.steps,learning_rate=5e-6,
            per_device_train_batch_size=1,gradient_accumulation_steps=4,num_generations=4,
            max_prompt_length=None,max_completion_length=256,temperature=.8,top_p=.95,
            beta=0.,num_iterations=1,bf16=True,fp16=False,gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant":False},
            loss_type='grpo',scale_rewards='group',epsilon=.2,importance_sampling_level='token',disable_dropout=True,
            optim='adamw_torch',weight_decay=0.,max_grad_norm=1.,report_to=[],logging_steps=1,
            save_strategy='no',eval_strategy='no',seed=20261211,data_seed=20261211,
            dataloader_num_workers=0,dataloader_pin_memory=False,disable_tqdm=True,
            use_vllm=False,mask_truncated_completions=True,log_completions=False)
        write_json(folder / 'trl_config.json',config.to_dict())
        class UpdateAudit(TrainerCallback):
            def on_step_end(self,args,state,control,**kwargs):
                record.update(training_performed=state.global_step>0,optimizer_updates=state.global_step)
                write_json(folder/'run.json',record)
        trainer=NonReentrantGRPOTrainer(model=model,reward_funcs=episode_reward,args=config,
            train_dataset=Dataset.from_list(dataset),processing_class=engine.tokenizer,callbacks=[UpdateAudit()])
        record.update(model=engine.metadata(),framework_version=trl.__version__,train_contexts=len(dataset),sft_run_sha256=sha256(args.sft_run),
                      initial_policy_adapter_files_sha256={name:sha256(adapter/name) for name in ('adapter_config.json','adapter_model.safetensors')},
                      engine_model_replaced_by_trainable_peft=True,
                      training_model_config_use_cache=model.config.use_cache,
                      trainer_group_generation_config=trainer.generation_config.to_dict(),
                      reward_continuation_generation_base=model.generation_config.to_dict(),
                      reward_continuation_generation_overrides={'do_sample':False,'max_new_tokens':256,'use_cache':True,
                          'pad_token_id':engine.tokenizer.pad_token_id,'eos_token_id':engine.tokenizer.eos_token_id},
                      generation_autocast_records=trainer.generation_autocast_records,
                      reward_continuation_autocast={'device_type':'cuda','dtype':'torch.bfloat16','enabled':True},
                      cache_scope='training model config and both generation paths are separately recorded; model.config.use_cache=False does not imply generation caching is disabled',
                      checkpoint_restorations=trainer.checkpoint_restorations,gradient_forward_checks=trainer.gradient_forward_checks,
                      dropout_modules={name:float(m.p) for name,m in model.named_modules() if isinstance(m,torch.nn.Dropout)},
                      local_extension='restore actual nonreentrant checkpoint functions; explicit configured BF16 generation/logprob/continuation autocast for frozen BF16 matrices and FP32 norms; no site-package edits',
                      preference_run_sha256=sha256(args.preferences / 'run.json'))
        write_json(folder / 'run.json',record)
        record['training_attempted']=True;write_json(folder/'run.json',record)
        trainer.train();trainer.save_state();trainer.save_model(str(output))
        record['adapter_after']=phash()
        changed=record['adapter_before']['sha256']!=record['adapter_after']['sha256']
        record.update(status='completed',exit_code=0,training_performed=trainer.state.global_step>0,
            parameters_changed=changed,optimizer_updates=trainer.state.global_step,
            sampled_actions=len(rewards),group_count=len(rewards)//4,
            homogeneous_groups=sum(len({x['reward']['total'] for x in rewards[i:i+4]})==1 for i in range(0,len(rewards),4)),
            adapter_directory=str(output),selection='predeclared final small-run checkpoint; no validation/test selection',
            checkpoint_files_sha256={p.relative_to(output).as_posix():sha256(p) for p in output.rglob('*') if p.is_file()},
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
