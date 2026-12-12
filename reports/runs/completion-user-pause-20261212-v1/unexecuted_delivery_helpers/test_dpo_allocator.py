"""CPU contracts for actual HF cache order, real seeded loader and epoch tail."""
from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys
import unittest
import importlib.util
from unittest.mock import patch
from copy import deepcopy
import random
import tempfile

if not all(importlib.util.find_spec(name) for name in ('torch','numpy','transformers','datasets','peft','llamafactory')):
    raise unittest.SkipTest('optional pinned training environment required')

try:
    import torch
    import numpy as np
    from transformers import Trainer, TrainingArguments
    from datasets import Dataset
except ImportError as exc:
    raise unittest.SkipTest('optional training environment required') from exc

STAGE=Path(__file__).resolve().parents[1]
ROOT=STAGE.parents[1] if STAGE.name=='completion-allocator-work' else STAGE
sys.path.insert(0,str(STAGE/'src'))
import agentposttrain
agentposttrain.__path__.append(str(ROOT/'src/agentposttrain'))
from agentposttrain.lf_dpo import FrozenPairCollator
from agentposttrain.dpo_allocator import capture_seeded_order,batch_hash,CACHE_POLICY,CONTRACT,validate_allocator_profile


class Tiny(torch.nn.Module):
    def __init__(self,events):
        super().__init__();self.weight=torch.nn.Parameter(torch.tensor(.1));self.events=events
        self.weight.register_hook(lambda grad:self.events.append('backward') or grad)
    def forward(self,input_ids,attention_mask,labels):
        self.events.append('forward')
        return {'loss':(self.weight-input_ids.float().mean()/100).square()}


class AllocatorTests(unittest.TestCase):
    def trainer(self,folder,events):
        rows=[{'prompt_ids':[3+i]*(2+i%5),'chosen_ids':[40,2],'rejected_ids':[41]*(1+i%3)+[2]} for i in range(22)]
        config=TrainingArguments(output_dir=folder,use_cpu=True,num_train_epochs=2,per_device_train_batch_size=1,
            gradient_accumulation_steps=4,torch_empty_cache_steps=1,seed=20261211,data_seed=20261211,
            dataloader_num_workers=0,dataloader_pin_memory=False,dataloader_drop_last=False,
            remove_unused_columns=False,save_strategy='no',logging_strategy='no',report_to=[],disable_tqdm=True)
        actual=[]
        class Observed(Trainer):
            def training_step(self,model,inputs,num_items_in_batch=None):
                actual.append((batch_hash(inputs),self.current_gradient_accumulation_steps))
                return super().training_step(model,inputs,num_items_in_batch)
        trainer=Observed(model=Tiny(events),args=config,train_dataset=Dataset.from_list(rows),
            data_collator=FrozenPairCollator(pad_token_id=0,eos_token_id=2,vocab_size=64,max_length=32))
        return trainer,rows,actual

    def test_actual_seeded_order_preserves_rng_active_state_and_formal_first_eight(self):
        with tempfile.TemporaryDirectory() as folder:
            events=[];trainer,rows,actual=self.trainer(folder,events)
            py=random.getstate();np_before=np.random.get_state();cpu=torch.get_rng_state().clone()
            order=capture_seeded_order(trainer,rows)
            self.assertEqual(py,random.getstate());self.assertTrue(torch.equal(cpu,torch.get_rng_state()))
            np_after=np.random.get_state();self.assertEqual(np_before[0],np_after[0]);self.assertTrue(np.array_equal(np_before[1],np_after[1]));self.assertEqual(np_before[2:],np_after[2:])
            self.assertIsNone(trainer.accelerator.gradient_state.active_dataloader)
            self.assertEqual(order,capture_seeded_order(trainer,rows))
            with patch('torch.cuda.empty_cache',side_effect=lambda:events.append('cache')):
                trainer.train()
            self.assertEqual(len(actual),44);self.assertEqual(trainer.state.global_step,12)
            self.assertEqual([h for h,n in actual[:8]],[e['collated_sha256'] for e in order['entries'][:8]])
            self.assertEqual([n for h,n in actual],[4]*20+[2]*2+[4]*20+[2]*2)
            # No device is visible; only the official training_step branch calls
            # our cache spy. Earlier controls with a visible device additionally
            # observed Accelerate.free_memory's initial cache call.
            self.assertEqual(events,['forward','cache','backward']*44)
            self.assertFalse(torch.cuda.is_initialized())

    def test_policy_rejects_dropped_tail_and_wrong_sampler_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer,rows,unused=self.trainer(folder,[])
            trainer.args.dataloader_drop_last=True
            with self.assertRaises(ValueError):capture_seeded_order(trainer,rows)
            trainer.args.dataloader_drop_last=False;trainer.args.data_seed=7
            with self.assertRaises(ValueError):capture_seeded_order(trainer,rows)
            self.assertIsNone(trainer.accelerator.gradient_state.active_dataloader)

    def fixture(self):
        order={'entries':[{'position':i,'pair_sha256':str(i)} for i in range(22)]}
        cache={'position':CACHE_POLICY['position'],'before':{'allocated_bytes':2,'reserved_bytes':4},'after':{'allocated_bytes':2,'reserved_bytes':3}}
        windows=[]
        for i in range(2):
            windows.append({'index':i,'status':'completed','optimizer_update':True,'microbatch_count':4,
                'optimizer_state_bytes_before':1,'peak_allocated_bytes':2,'peak_reserved_bytes':4,'gradient_norm_before_clip':1.,
                'microbatches':[{'status':'completed','row_identity':order['entries'][4*i+j],'empty_cache':deepcopy(cache)} for j in range(4)]})
        profile={'profile_contract':CONTRACT,'allocator_policy':CACHE_POLICY,'seeded_train_order':order,
            'allocator_optimizer_updates':2,'allocator_sequence_windows':windows,
            'cases':[{'split':'train','microbatches':[{'empty_cache':deepcopy(cache)}]},
                     {'split':'validation','microbatches':[{}]}]}
        return profile,order

    def test_new_profile_rejects_old_contract_partial_windows_order_and_validation_cache(self):
        profile,order=self.fixture();self.assertEqual(validate_allocator_profile(profile,order)['allocator_train_microbatches'],8)
        changes=[lambda p:p.update(profile_contract='lf-dpo-resource-v3'),
            lambda p:p['allocator_sequence_windows'].pop(),
            lambda p:p['allocator_sequence_windows'][0]['microbatches'].pop(),
            lambda p:p['allocator_sequence_windows'][0]['microbatches'].reverse(),
            lambda p:p['allocator_sequence_windows'][0]['microbatches'][0]['empty_cache'].update(position='before forward'),
            lambda p:p['cases'][1]['microbatches'][0].update(empty_cache={}),
            lambda p:p.update(allocator_optimizer_updates=1),
            lambda p:p['cases'][0]['microbatches'][0].update(empty_cache={}),
            lambda p:p['allocator_sequence_windows'][0].update(gradient_norm_before_clip=float('nan'))]
        for change in changes:
            bad=deepcopy(profile);change(bad)
            with self.assertRaises(ValueError):validate_allocator_profile(bad,order)


if __name__=='__main__':unittest.main()

