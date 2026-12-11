"""Real installed-framework contracts using explicitly SCRIPTED controls only."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests'),str(ROOT/'scripts')]
from agentposttrain.completion_tasks import generate_tasks
from agentposttrain.completion_clean import conversation,encode_chat
from agentposttrain.completion_preferences import encode_pair,build_pairs
from agentposttrain.dialogue import DialogueSession
from test_completion_dialogue import complete_with_test_policy
from train_completion_sft import build_config
from transformers import AutoTokenizer
from datasets import Dataset,DatasetDict
from llamafactory.hparams import get_train_args
from llamafactory.data.loader import get_dataset
from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.data.collator import SFTDataCollatorWith4DAttentionMask
from trl import DPOConfig,GRPOConfig
from trl.trainer.dpo_trainer import DataCollatorForPreference

tokenizer=AutoTokenizer.from_pretrained(str(ROOT/'artifacts/models/qwen7b'),local_files_only=True,trust_remote_code=False,use_fast=True)
tasks=generate_tasks(counts={'train':13,'validation':1,'test':1})[:13]
rows=[]
for task in tasks:
    row=encode_chat(conversation(task,complete_with_test_policy(task).record()),tokenizer)
    assert sum(x==tokenizer.eos_token_id for x in row['labels'])==row['assistant_turns']
    rows.append(row)
arrays=[{k:r[k] for k in ('input_ids','attention_mask','labels')} for r in rows]
cache=ROOT/'artifacts/completion-framework-preflight-v2/arrow'
cache.parent.mkdir(parents=True,exist_ok=False)
DatasetDict(train=Dataset.from_list(arrays),validation=Dataset.from_list(arrays[:1])).save_to_disk(str(cache))
config=build_config(cache,cache.parent/'never-trained',rank=16,learning_rate=2e-5)
model_args,data_args,training_args,finetuning_args,generation_args=get_train_args(config)
template=get_template_and_fix_tokenizer(tokenizer,data_args)
loaded=get_dataset(template,model_args,data_args,training_args,'sft',tokenizer)
assert list(loaded['train_dataset'])==arrays and list(loaded['eval_dataset'])==arrays[:1]
collator=SFTDataCollatorWith4DAttentionMask(template=template,tokenizer=tokenizer,model=None,pad_to_multiple_of=8,
    label_pad_token_id=-100,block_diag_attn=False,neat_packing=False,attn_implementation='sdpa')
selected=[min(arrays,key=lambda x:len(x['input_ids'])),max(arrays,key=lambda x:len(x['input_ids']))]
batch=collator(selected)
for i,e in enumerate(selected):
    n=len(e['input_ids'])
    assert batch['input_ids'][i,:n].tolist()==e['input_ids'] and batch['labels'][i,:n].tolist()==e['labels']
    assert all(x==-100 for x in batch['labels'][i,n:].tolist())
    assert all(x==0 for x in batch['attention_mask'][i,n:].tolist())
task=tasks[0];good=complete_with_test_policy(task).record();bad=DialogueSession(task);bad.advance('not JSON')
pair=build_pairs(task,[good,good,bad.record(),bad.record()])['pairs'][0]
encoded=encode_pair(pair,tokenizer)
dpobatch=DataCollatorForPreference(pad_token_id=tokenizer.pad_token_id)([encoded])
assert dpobatch['chosen_input_ids'][0].tolist()==encoded['chosen_input_ids']
assert encoded['chosen_input_ids'][-1]==tokenizer.eos_token_id
DPOConfig(output_dir=str(cache.parent/'never-dpo'),beta=.1,model_adapter_name='policy',ref_adapter_name='reference',
          max_prompt_length=None,max_completion_length=None,max_length=4096,bf16=True,report_to=[],
          precompute_ref_log_probs=True)
GRPOConfig(output_dir=str(cache.parent/'never-grpo'),per_device_train_batch_size=1,gradient_accumulation_steps=4,
           num_generations=4,max_prompt_length=None,max_completion_length=256,beta=0.,bf16=True,report_to=[],
           use_vllm=False,mask_truncated_completions=True)
print(json.dumps({'scope':'SCRIPTED controls; actual HF tokenizer/LF parser/Arrow loader/collator and TRL configurations; no model load/forward/training',
                  'conversations':13,'assistant_turns':sum(r['assistant_turns'] for r in rows),
                  'supervised_tokens':sum(r['supervised_tokens'] for r in rows),
                  'lf_loaded_arrays_exact':True,'lf_collator_labels_exact':True,
                  'dpo_same_prompt_full_tokenization':True,'trl_configurations_constructed':True,
                  'batch_shape':list(batch['input_ids'].shape)}))
