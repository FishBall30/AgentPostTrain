"""Finite rank32 LF resource probe on actual non-dominated frozen row shapes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from agentposttrain.completion_evidence import now,source_identity,verify_source,write_json
from agentposttrain.model_assets import sha256,verify_model
from train_completion_sft import build_config,build_lf_trainer
from agentposttrain.resource_profiles import sft_candidates,validate_profile_coverage
from agentposttrain.portable_sft_data import SFT_PROFILE_CONTRACT, resolve_tokenized_directory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-run',type=Path,required=True)
    parser.add_argument('--tokenized-directory',type=Path,help='Optional relocated DatasetDict; original tokenized SHA manifest remains mandatory')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-dirty',action='store_true')
    parser.add_argument('--max-candidates',type=int,default=16)
    args=parser.parse_args();identity=source_identity(ROOT)
    if not 2<=args.max_candidates<=128:parser.error('finite frontier probe limit must be 2..128')
    if not identity['working_tree_clean'] and not args.allow_dirty:parser.error('commit source first')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    record={'status':'running','started_at':now(),**identity,'scope':__doc__,'profile_contract':SFT_PROFILE_CONTRACT,
            'training_performed':False,'profile_adapter_excluded_from_all_experiments':True}
    write_json(folder/'run.json',record)
    try:
        source=json.loads((args.data_run/'run.json').read_text(encoding='utf-8'))
        if source.get('status')!='completed' or not source.get('source_unchanged'):raise ValueError('completed immutable data run required')
        data, tokenized_binding = resolve_tokenized_directory(source, args.tokenized_directory)
        record['tokenized_binding'] = tokenized_binding
        record['model']=verify_model(ROOT/'artifacts/models/qwen7b',ROOT/'data/manifests/completion_qwen7b.json')
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',WANDB_DISABLED='true')
        import torch
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        config=build_config(data,ROOT/'checkpoints/completion'/folder.name,rank=32,learning_rate=1e-4,epochs=1)
        record['config']=config
        trainer=build_lf_trainer(config)
        datasets={'train':trainer.train_dataset,'validation':trainer.eval_dataset}
        plans={split:sft_candidates(rows,limit=args.max_candidates) for split,rows in datasets.items()}
        record.update(shape_plans=plans,cases=[],selection_limit=args.max_candidates,rank=32,data_run_sha256=sha256(args.data_run/'run.json'),
            scope='finite train F/B/AdamW and validation no-grad shape probes; no all-data no-OOM guarantee',
            validation_used_for_optimization=False,actual_gradient_accumulation_steps=config['gradient_accumulation_steps'])
        write_json(folder/'run.json',record)
        model=trainer.model;model.config.use_cache=False
        params=[p for p in model.parameters() if p.requires_grad]
        def phash():
            h=hashlib.sha256()
            for name,p in model.named_parameters():
                if p.requires_grad:
                    if 'lora_' not in name or not bool(torch.isfinite(p).all()):raise ValueError('bad trainable parameter')
                    h.update(name.encode());h.update(p.detach().float().cpu().numpy().tobytes())
            return h.hexdigest()
        before=phash();trainer.create_optimizer()
        if trainer.accelerator.num_processes!=1:raise ValueError('single-process resource contract required')
        model,optimizer=trainer.accelerator.prepare(trainer.model,trainer.optimizer)
        trainer.model_wrapped=model;trainer.optimizer=optimizer
        record.update(prepared_forward=True,prepared_optimizer=True,loss_compute_path='official LF trainer.compute_loss returns only loss before backward',
            prepared_path='Accelerator.prepare(model,optimizer), including native BF16 forward and FP32 output conversion; repeated actual-row manual accumulated loss',
            accelerator_gradient_accumulation_steps=trainer.accelerator.gradient_accumulation_steps)
        updates=0
        for split in ('train','validation'):
            selections=([dict(plans['train']['selected'][0],warmup=True)] if split=='train' else [])+plans[split]['selected']
            for selected in selections:
                row=datasets[split][selected['index']]
                batch={k:v.to('cuda') for k,v in trainer.data_collator([row]).items()}
                state_bytes=sum(t.numel()*t.element_size() for state in optimizer.state.values() for t in state.values() if isinstance(t,torch.Tensor))
                if split=='train' and not selected.get('warmup') and state_bytes<=0:raise ValueError('Adam state warmup missing')
                case={'split':split,**selected,'status':'running','phase':'optimizer_state_warmup' if selected.get('warmup') else 'measured',
                    'optimizer_state_bytes_before':state_bytes,
                    'row_sha256':hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                    'optimizer_update':split=='train'}
                record['cases'].append(case);write_json(folder/'run.json',record)
                model.train(split=='train');optimizer.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();tick=time.perf_counter()
                target_count=sum(x!=-100 for x in row['labels'][1:]);losses=[]
                iterations=config['gradient_accumulation_steps'] if split=='train' else 1
                context=torch.enable_grad if split=='train' else torch.no_grad
                with context():
                    for microbatch in range(iterations):
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            loss=trainer.compute_loss(model,batch,num_items_in_batch=target_count*iterations)
                        if not bool(torch.isfinite(loss)):raise ValueError('nonfinite actual profile loss')
                        losses.append(float(loss.detach()))
                        if split=='train':loss.backward()
                        del loss
                grad=None
                if split=='train':
                    grad=float(torch.nn.utils.clip_grad_norm_(params,1.))
                    if not 0<grad<float('inf'):raise ValueError('profile has no finite nonzero gradient')
                    optimizer.step();updates+=1
                    record.update(training_performed=True,optimizer_updates=updates)
                optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize()
                case.update(status='completed',microbatch_count=iterations,diagnostic_loss_not_for_selection=sum(losses),
                    gradient_norm_before_clip=grad,seconds=time.perf_counter()-tick,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                del batch
                write_json(folder/'run.json',record)
        record['coverage_verification']=validate_profile_coverage(record,datasets,kind='sft',accumulation=8)
        after=phash()
        if before==after or not updates:raise ValueError('no finite actual train-only update')
        record.update(status='completed',exit_code=0,training_performed=True,optimizer_updates=updates,
            train_rows=len(datasets['train']),validation_rows=len(datasets['validation']),
            trainable_parameters=sum(p.numel() for p in params),
            parameters_before=before,parameters_after=after,parameters_changed=True,
            peak_allocated_bytes=max(c['peak_allocated_bytes'] for c in record['cases']),
            peak_reserved_bytes=max(c['peak_reserved_bytes'] for c in record['cases']))
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc));traceback.print_exc()
    record['source_unchanged']=verify_source(ROOT,identity['source_manifest'])
    if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
    record['finished_at']=now();write_json(folder/'run.json',record)
    print({'status':record['status'],'path':str(folder/'run.json')})
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
