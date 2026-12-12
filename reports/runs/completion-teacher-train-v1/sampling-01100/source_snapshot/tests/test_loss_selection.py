"""Tiny RANDOM CPU Qwen numerical checks; not project model training results."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from agentposttrain.loss_selection import select_loss_positions,SupervisedPositionCollator


class LossSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config,Qwen2ForCausalLM
        cls.torch=torch
        torch.set_num_threads(1);torch.manual_seed(24)
        config=Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=24,num_hidden_layers=2,
            num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=64,
            attention_dropout=0.,pad_token_id=0,bos_token_id=1,eos_token_id=2,tie_word_embeddings=False)
        config._attn_implementation='eager'
        cls.prototype=Qwen2ForCausalLM(config).float()

    def batch(self,left=False):
        t=self.torch
        # Two separated assistant spans; both include an explicit EOS=2.
        ids=[1,9,10,11,2,12,13,14,2]
        labels=[-100,-100,-100,11,2,-100,-100,14,2]
        if left: ids=[0,0]+ids;labels=[-100,-100]+labels;mask=[0,0]+[1]*9
        else: ids=ids+[0,0];labels=labels+[-100,-100];mask=[1]*9+[0,0]
        return {'input_ids':t.tensor([ids]),'labels':t.tensor([labels]),'attention_mask':t.tensor([mask])}

    def compare(self,batches):
        t=self.torch;a=deepcopy(self.prototype);b=deepcopy(self.prototype)
        denominator=sum(int((x['labels'][:,1:]!=-100).sum()) for x in batches)
        la,lb=0.,0.
        for inputs in batches:
            full=a(**inputs,num_items_in_batch=denominator).loss
            idx,targets=select_loss_positions(inputs['labels'],inputs['attention_mask'])
            selected=b(**inputs,logits_to_keep=idx,shift_labels=targets,num_items_in_batch=denominator).loss
            self.assertTrue(t.allclose(full,selected,rtol=1e-6,atol=1e-7))
            full.backward();selected.backward();la+=float(full.detach());lb+=float(selected.detach())
        self.assertAlmostEqual(la,lb,places=6)
        for (name,pa),(name2,pb) in zip(a.named_parameters(),b.named_parameters()):
            self.assertEqual(name,name2)
            self.assertTrue(t.allclose(pa.grad,pb.grad,rtol=2e-5,atol=2e-7),name)

    def test_right_padding_multiturn_eos_loss_and_every_gradient_equal(self):
        self.compare([self.batch()])

    def test_left_padding_loss_and_every_gradient_equal(self):
        self.compare([self.batch(left=True)])

    def test_accumulated_unequal_token_counts_use_global_denominator(self):
        one=self.batch();two=self.batch(left=True);two['labels'][0,5]=-100
        self.compare([one,two])

    def test_indices_are_previous_positions_and_wrapper_keeps_original_arrays(self):
        batch=self.batch();before=deepcopy(batch)
        wrapped=SupervisedPositionCollator(lambda _:batch)([{'unit_fixture':True}])
        self.assertEqual(wrapped['logits_to_keep'].tolist(),[2,3,6,7])
        self.assertEqual(wrapped['shift_labels'].tolist(),[[11,2,14,2]])
        for key in before:self.assertTrue(self.torch.equal(before[key],wrapped[key]))

    def test_batch_two_empty_invalid_dtype_and_padding_supervision_reject(self):
        t=self.torch;x=self.batch()
        for labels,mask in ((x['labels'].repeat(2,1),x['attention_mask'].repeat(2,1)),
                            (t.full_like(x['labels'],-100),x['attention_mask']),
                            (x['labels'].float(),x['attention_mask'])):
            with self.assertRaises(ValueError):select_loss_positions(labels,mask)
        x['labels'][0,-1]=2
        with self.assertRaises(ValueError):select_loss_positions(x['labels'],x['attention_mask'])


if __name__=='__main__':unittest.main()
