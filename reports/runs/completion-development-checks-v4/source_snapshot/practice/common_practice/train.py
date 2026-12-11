"""A real, small synthetic training exercise, separate from project model claims."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Dataset


class AnalyticDataset(Dataset):
    """Independent seeded samples; labels come from a specified analytic rule."""
    def __init__(self,count,seed):
        generator=torch.Generator().manual_seed(seed)
        self.x=torch.randn(count,8,generator=generator)
        weights=torch.tensor([1.2,-0.8,0.5,-1.0,0.7,0.0,-0.2,0.4])
        self.y=(self.x@weights+0.25*self.x[:,0]*self.x[:,1]>0).long()

    def __len__(self):return len(self.y)

    def __getitem__(self,index):return self.x[index],self.y[index]


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Linear(32,2))

    def forward(self,x):return self.network(x)


def warmup_cosine_scale(update,total_updates,warmup_updates):
    """Zero-based update index; warmup ends at 1, final decay update at 0."""
    if (any(type(v) is not int for v in (update,total_updates,warmup_updates))
            or not 0<=update<total_updates or not 0<=warmup_updates<total_updates):
        raise ValueError('invalid scheduler bounds')
    if update<warmup_updates:
        return (update+1)/warmup_updates
    decay_updates=total_updates-warmup_updates
    if decay_updates==1:return 1.0
    return (1+math.cos(math.pi*(update-warmup_updates)/(decay_updates-1)))/2


def accumulate_mean_gradient(model,microbatches,device,*,amp=False,scaler=None,precision_log=None):
    """Use total samples, not microbatch count, for unequal final microbatches."""
    if not microbatches or any(len(y)==0 for _,y in microbatches):
        raise ValueError('at least one nonempty microbatch required')
    count=sum(len(y) for _,y in microbatches)
    total_loss=0.0
    dtype=torch.float16 if device.type=='cuda' else torch.bfloat16
    for x,y in microbatches:
        x,y=x.to(device),y.to(device)
        with torch.amp.autocast(device_type=device.type,dtype=dtype,enabled=amp):
            logits=model(x)
            loss=F.cross_entropy(logits,y,reduction='sum')/count
        if precision_log is not None:precision_log.add(str(logits.dtype))
        if not torch.isfinite(loss):raise ValueError('non-finite training loss')
        if scaler is None:loss.backward()
        else:scaler.scale(loss).backward()
        total_loss+=float(loss.detach())
    return total_loss,count


@torch.inference_mode()
def evaluate(model,loader,device):
    model.eval()
    loss,correct,count=0.0,0,0
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        logits=model(x)
        loss+=float(F.cross_entropy(logits,y,reduction='sum'))
        correct+=int((logits.argmax(dim=-1)==y).sum())
        count+=len(y)
    if count==0:raise ValueError('evaluation cannot have an empty denominator')
    return {'loss':loss/count,'accuracy':correct/count,'correct':correct,'samples':count}


def run(output,*,amp=False,device_name='cpu',epochs=8):
    if type(epochs) is not int or epochs<1:raise ValueError('epochs must be positive')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    device=torch.device(device_name)
    if device.type not in ('cpu','cuda'):raise ValueError('only cpu and cuda supported')
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    # The observed Windows oneDNN backend rejects bf16 backward on this CPU.
    # Keep autocast and actual bf16 arithmetic, but explicitly use native ops.
    if device.type=='cpu' and amp:torch.backends.mkldnn.enabled=False
    torch.set_num_threads(1)
    torch.manual_seed(20261211)
    torch.use_deterministic_algorithms(True)
    datasets={name:AnalyticDataset(count,seed) for name,count,seed in
              [('train',513,1001),('validation',128,1002),('test',128,1003)]}
    generator=torch.Generator().manual_seed(20261211)
    loaders={name:DataLoader(data,batch_size=31 if name=='train' else 64,
              shuffle=name=='train',generator=generator if name=='train' else None,num_workers=0)
             for name,data in datasets.items()}
    model=Classifier().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.01,weight_decay=0.01)
    scaler=torch.amp.GradScaler(device.type,enabled=amp and device.type=='cuda')
    total_updates=math.ceil(len(loaders['train'])/3)*epochs
    warmup=min(4,total_updates-1)
    update,skipped,best_epoch,best_loss=0,0,None,math.inf
    history=[]
    precision_log=set()
    initial=evaluate(model,loaders['validation'],device)
    for epoch in range(1,epochs+1):
        model.train()
        iterator=iter(loaders['train'])
        epoch_loss,epoch_samples=0.0,0
        while group:=list(itertools.islice(iterator,3)):
            lr=0.01*warmup_cosine_scale(update,total_updates,warmup)
            for parameter_group in optimizer.param_groups:parameter_group['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            loss,samples=accumulate_mean_gradient(model,group,device,amp=amp,scaler=scaler,precision_log=precision_log)
            scaler.unscale_(optimizer)
            norm=float(nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True))
            previous_scale=scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            performed=scaler.get_scale()>=previous_scale
            if performed:update+=1
            else:skipped+=1
            epoch_loss+=loss*samples
            epoch_samples+=samples
            with (output/'updates.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps({'epoch':epoch,'update':update,'performed':performed,'lr':lr,
                    'loss':loss,'samples':samples,'gradient_norm_before_clip':norm})+'\n')
        validation=evaluate(model,loaders['validation'],device)
        history.append({'epoch':epoch,'train_loss':epoch_loss/epoch_samples,'validation':validation})
        if validation['loss']<best_loss:
            best_loss,best_epoch=validation['loss'],epoch
            torch.save(model.state_dict(),output/'best.pt')
    model.load_state_dict(torch.load(output/'best.pt',map_location=device,weights_only=True))
    test=evaluate(model,loaders['test'],device)
    dataset_hashes={name:hashlib.sha256(data.x.numpy().tobytes()+data.y.numpy().tobytes()).hexdigest()
                    for name,data in datasets.items()}
    result={'scope':'synthetic teaching exercise, not SFT or project efficacy',
            'device':str(device),'amp_enabled':amp,'autocast_dtype':'float16' if device.type=='cuda' else 'bfloat16',
            'grad_scaler_enabled':scaler.is_enabled(),'torch':torch.__version__,
            'mkldnn_enabled':torch.backends.mkldnn.enabled,'observed_training_logits_dtypes':sorted(precision_log),
            'seed':20261211,'dataset_sha256':dataset_hashes,'epochs':epochs,'batch_size':31,
            'accumulation_microbatches':3,'optimizer':'AdamW','base_lr':0.01,'weight_decay':0.01,
            'gradient_clip_norm':1.0,'warmup_updates':warmup,'planned_updates':total_updates,
            'successful_updates':update,'skipped_updates':skipped,'initial_validation':initial,
            'history':history,'selected_epoch':best_epoch,'selection':'minimum validation loss, first tie wins',
            'test':test,'checkpoint_sha256':hashlib.sha256((output/'best.pt').read_bytes()).hexdigest(),
            'unassisted_human_practice_performed':False}
    (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--amp',action='store_true')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    run(args.output,amp=args.amp,device_name=args.device)


if __name__=='__main__':main()
