"""Independent CPU checks of TRL 0.24 full-vs-tail DPO on a tiny real Qwen2.

Uses official DPOTrainer methods and compares with independent per-example
teacher-forced log probabilities. No downloaded model or trained policy is used.
"""
from __future__ import annotations
import argparse,copy,hashlib,inspect,json,os
from pathlib import Path
import sys,time
from datetime import datetime,timezone

os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_DISABLED='true',TOKENIZERS_PARALLELISM='false')

def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    before=sha(__file__);(output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    record={'status':'running','started_at':datetime.now(timezone.utc).isoformat(),'source_sha256':before,
        'scope':'tiny randomly initialized CPU Qwen2 numerical controls; not 7B training or task performance','cases':[]}
    def save():(output/'run.json').write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    save()
    try:
        import torch,trl,transformers
        from torch.nn import functional as F
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast,Qwen2Config,Qwen2ForCausalLM
        from datasets import Dataset
        from trl import DPOConfig,DPOTrainer
        torch.set_num_threads(2);torch.manual_seed(20261212)
        record['environment']={'python':sys.version,'torch':torch.__version__,'trl':trl.__version__,'transformers':transformers.__version__,'device':'cpu'}
        if trl.__version__!='0.24.0' or transformers.__version__!='4.57.6':raise ValueError('expected exact project training libraries')
        source_file=Path(inspect.getfile(DPOTrainer));record['official_dpo_trainer_sha256']=sha(source_file)
        vocab={'<pad>':0,'<bos>':1,'<eos>':2,'<unk>':3,**{f't{i}':i for i in range(4,97)}}
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab,unk_token='<unk>')),
            pad_token='<pad>',bos_token='<bos>',eos_token='<eos>',unk_token='<unk>')
        config=Qwen2Config(vocab_size=97,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,bos_token_id=1,eos_token_id=2,pad_token_id=0,attention_dropout=0.,use_cache=False)
        initial=Qwen2ForCausalLM(config).float().eval();reference=copy.deepcopy(initial).requires_grad_(False)
        with torch.no_grad():
            for i,param in enumerate(reference.parameters()):param.add_(torch.sin(torch.arange(param.numel()).reshape(param.shape).float()+i)*.002)
        class PretokenizedDPO(DPOTrainer):
            def _prepare_dataset(self,dataset,processing_class,args,dataset_name):return dataset
        training_data=Dataset.from_list([{'prompt_input_ids':[1,10,11],'chosen_input_ids':[12,2],'rejected_input_ids':[13,14,2]}])
        models=[];trainers=[]
        for keep in (False,True):
            model=copy.deepcopy(initial);models.append(model)
            dpo=DPOConfig(output_dir=str(output/('tail'if keep else'full')),use_cpu=True,bf16=False,fp16=False,
                report_to=[],use_logits_to_keep=keep,loss_type='sigmoid',beta=.1,max_length=64,
                max_prompt_length=None,max_completion_length=None,padding_free=False,disable_dropout=True,
                remove_unused_columns=False,seed=20261212,dataloader_num_workers=0)
            trainers.append(PretokenizedDPO(model=model,ref_model=copy.deepcopy(reference),args=dpo,processing_class=tokenizer,train_dataset=training_data))
            model.eval()
        cases=[
            ('single_with_eos',[[1,10,11,12]],[[21,22,2]],[[23,2]]),
            ('unequal_left_padded_prompts',[[1,13],[1,14,15,16,17,18]],[[24,2],[25,26,27,2]],[[28,29,30,2],[31,2]]),
            ('eos_only_completion',[[1,32,33,34,35,36,37]],[[2]],[[38,2]]),
            ('long_prompt_short_completion',[[1]+list(range(40,62)),[1]+list(range(10,26))],[[70,2],[71,72,2]],[[73,74,75,2],[2]])]
        def pad(rows,left=False):
            width=max(map(len,rows));ids=[];masks=[]
            for row in rows:
                gap=width-len(row)
                ids.append(([0]*gap+row)if left else(row+[0]*gap));masks.append(([0]*gap+[1]*len(row))if left else([1]*len(row)+[0]*gap))
            return torch.tensor(ids),torch.tensor(masks)
        def independent(model,prompts,completions):
            values=[]
            for prompt,completion in zip(prompts,completions):
                seq=torch.tensor([prompt+completion]);logits=model(seq,attention_mask=torch.ones_like(seq),use_cache=False).logits[0,len(prompt)-1:-1]
                values.append(F.log_softmax(logits,dim=-1).gather(1,torch.tensor(completion)[:,None]).sum())
            return torch.stack(values)
        max_error=0.
        for name,prompts,chosen,rejected in cases:
            batch={}
            for prefix,rows,left in (('prompt',prompts,True),('chosen',chosen,False),('rejected',rejected,False)):
                batch[prefix+'_input_ids'],batch[prefix+'_attention_mask']=pad(rows,left)
            with torch.no_grad():ref_c=independent(reference,prompts,chosen);ref_r=independent(reference,prompts,rejected)
            for beta in (.1,.2):
                outcomes=[]
                for keep,trainer,model in zip((False,True),trainers,models):
                    model.zero_grad(set_to_none=True);trainer.beta=beta
                    sizes=[]
                    hook=model.register_forward_hook(lambda module,inputs,result:sizes.append(result.logits.numel()))
                    out=trainer.concatenated_forward(model,{k:v.clone()for k,v in batch.items()});hook.remove()
                    losses,reward_c,reward_r=trainer.dpo_loss(out['chosen_logps'],out['rejected_logps'],ref_c,ref_r,loss_type='sigmoid')
                    losses.mean().backward()
                    outcomes.append({'chosen':out['chosen_logps'].detach(),'rejected':out['rejected_logps'].detach(),'loss':losses.detach(),
                        'grads':{n:p.grad.detach().clone()for n,p in model.named_parameters()if p.grad is not None},'logit_elements':sizes[0]})
                manual_model=copy.deepcopy(initial);manual_model.zero_grad(set_to_none=True)
                c=independent(manual_model,prompts,chosen);r=independent(manual_model,prompts,rejected)
                manual_loss=-F.logsigmoid(beta*((c-r)-(ref_c-ref_r)));manual_loss.mean().backward()
                manual_grads={n:p.grad.detach()for n,p in manual_model.named_parameters()if p.grad is not None}
                gradient_error=0.
                for outcome in outcomes:
                    for key,expected in (('chosen',c.detach()),('rejected',r.detach()),('loss',manual_loss.detach())):
                        torch.testing.assert_close(outcome[key],expected,rtol=2e-5,atol=2e-6)
                    if set(outcome['grads'])!=set(manual_grads):raise AssertionError('gradient parameter set differs')
                    for key,expected in manual_grads.items():
                        torch.testing.assert_close(outcome['grads'][key],expected,rtol=3e-4,atol=3e-6)
                        gradient_error=max(gradient_error,float((outcome['grads'][key]-expected).abs().max()))
                if outcomes[1]['logit_elements']>=outcomes[0]['logit_elements']:raise AssertionError('tail option did not reduce materialized logits')
                max_error=max(max_error,gradient_error)
                case={'name':name,'beta':beta,'pair_count':len(prompts),'loss':manual_loss.detach().tolist(),
                    'chosen_logps':c.detach().tolist(),'rejected_logps':r.detach().tolist(),
                    'full_logit_elements':outcomes[0]['logit_elements'],'tail_logit_elements':outcomes[1]['logit_elements'],
                    'max_gradient_abs_error_vs_independent':gradient_error,'parameters_compared':len(manual_grads),'passed':True}
                record['cases'].append(case);save();print(json.dumps(case),flush=True)
        record.update(status='completed',exit_code=0,case_count=len(record['cases']),max_gradient_abs_error=max_error)
    except Exception as exc:
        import traceback;traceback.print_exc();record.update(status='failed',exit_code=1,error=type(exc).__name__+': '+str(exc))
    record.update(finished_at=datetime.now(timezone.utc).isoformat(),source_unchanged=sha(__file__)==before)
    save();return record['exit_code']

if __name__=='__main__':raise SystemExit(main())
