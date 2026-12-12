"""Actual longest frozen SFT train row, rank-32 LF forward/backward/AdamW profile."""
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-dirty',action='store_true')
    args=parser.parse_args();identity=source_identity(ROOT)
    if not identity['working_tree_clean'] and not args.allow_dirty:parser.error('commit source first')
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    record={'status':'running','started_at':now(),**identity,'scope':__doc__,
            'training_performed':False,'profile_adapter_excluded_from_all_experiments':True}
    write_json(folder/'run.json',record)
    try:
        source=json.loads((args.data_run/'run.json').read_text(encoding='utf-8'))
        if source.get('status')!='completed' or not source.get('source_unchanged'):raise ValueError('completed immutable data run required')
        data=Path(source['tokenized_path'])
        for name,value in source['tokenized_sha256'].items():
            if sha256(data/name)!=value:raise ValueError('data changed')
        record['model']=verify_model(ROOT/'artifacts/models/qwen7b',ROOT/'data/manifests/completion_qwen7b.json')
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',WANDB_DISABLED='true')
        import torch
        torch.set_num_threads(4)
        config=build_config(data,ROOT/'checkpoints/completion'/folder.name,rank=32,learning_rate=1e-4,epochs=1)
        trainer=build_lf_trainer(config)
        dataset=trainer.train_dataset
        index=max(range(len(dataset)),key=lambda i:len(dataset[i]['input_ids']))
        row=dataset[index]
        batch={k:v.to('cuda') for k,v in trainer.data_collator([row]).items()}
        model=trainer.model;model.train();model.config.use_cache=False
        params=[p for p in model.parameters() if p.requires_grad]
        def phash():
            h=hashlib.sha256()
            for name,p in model.named_parameters():
                if p.requires_grad:
                    if 'lora_' not in name or not bool(torch.isfinite(p).all()):raise ValueError('bad trainable parameter')
                    h.update(name.encode());h.update(p.detach().float().cpu().numpy().tobytes())
            return h.hexdigest()
        before=phash();optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result=model(**batch,num_items_in_batch=sum(x!=-100 for x in row['labels'][1:]))
        if not bool(torch.isfinite(result.loss)):raise ValueError('nonfinite actual loss')
        result.loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(params,1.));optimizer.step();optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start;after=phash()
        if before==after or not 0<grad<float('inf'):raise ValueError('no finite actual update')
        record.update(status='completed',exit_code=0,training_performed=True,optimizer_updates=1,
            data_run_sha256=sha256(args.data_run/'run.json'),train_rows=len(dataset),selected_row_index=index,
            selected_row_sha256=hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            unpadded_tokens=len(row['input_ids']),padded_tokens=batch['input_ids'].shape[1],
            supervised_tokens=len(batch['logits_to_keep']),rank=32,trainable_parameters=sum(p.numel() for p in params),
            loss=float(result.loss.detach()),gradient_norm_before_clip=grad,step_seconds=elapsed,
            parameters_before=before,parameters_after=after,parameters_changed=True,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as exc:
        record.update(status='failed',exit_code=1,error_type=type(exc).__name__,error=str(exc));traceback.print_exc()
    record['source_unchanged']=verify_source(ROOT,identity['source_manifest'])
    if not record['source_unchanged']:record.update(status='failed',exit_code=1,source_error='source changed')
    record['finished_at']=now();write_json(folder/'run.json',record)
    print({'status':record['status'],'path':str(folder/'run.json')})
    return record['exit_code']


if __name__=='__main__':raise SystemExit(main())
