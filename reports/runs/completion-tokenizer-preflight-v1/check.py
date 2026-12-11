from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,'src');sys.path.insert(0,'tests')
from transformers import AutoTokenizer
from agentposttrain.completion_tasks import generate_tasks
from agentposttrain.completion_clean import conversation,encode_chat
from test_completion_dialogue import complete_with_test_policy
from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments
from llamafactory.data.collator import SFTDataCollatorWith4DAttentionMask
x=AutoTokenizer.from_pretrained('artifacts/models/qwen7b',local_files_only=True,trust_remote_code=False,use_fast=True)
rows=[]
for t in generate_tasks(counts={'train':13,'validation':1,'test':1})[:13]:
 r=complete_with_test_policy(t).record();messages=conversation(t,r);e=encode_chat(messages,x)
 assert sum(v==x.eos_token_id for v in e['labels'])==e['assistant_turns']
 rows.append(e)
template=get_template_and_fix_tokenizer(x,DataArguments(template='qwen'))
c=SFTDataCollatorWith4DAttentionMask(template=template,tokenizer=x,model=None,pad_to_multiple_of=8,label_pad_token_id=-100,block_diag_attn=False,neat_packing=False,attn_implementation='sdpa')
examples=[{k:e[k] for k in ('input_ids','attention_mask','labels')} for e in [min(rows,key=lambda e:len(e['input_ids'])),max(rows,key=lambda e:len(e['input_ids']))]]
batch=c(examples)
for i,e in enumerate(examples):
 n=len(e['input_ids']);assert batch['input_ids'][i,:n].tolist()==e['input_ids'];assert batch['labels'][i,:n].tolist()==e['labels'];assert all(z==-100 for z in batch['labels'][i,n:].tolist());assert all(z==0 for z in batch['attention_mask'][i,n:].tolist())
print(json.dumps({'scope':'real official tokenizer and real LLaMA-Factory collator, scripted controls only, no GPU/LLM generation','conversations':len(rows),'total_assistant_turns':sum(e['assistant_turns'] for e in rows),'total_supervised_tokens':sum(e['supervised_tokens'] for e in rows),'length_min':min(len(e['input_ids']) for e in rows),'length_max':max(len(e['input_ids']) for e in rows),'batch_shape':list(batch['input_ids'].shape),'real_collator_preserves_precomputed_labels':True}))
