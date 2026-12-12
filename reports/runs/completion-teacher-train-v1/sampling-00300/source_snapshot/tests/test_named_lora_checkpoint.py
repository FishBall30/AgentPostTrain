"""Actual tiny CPU PEFT objects; never downloaded-model training evidence."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from agentposttrain.named_lora_checkpoint import restore_named_lora


class NamedCheckpointTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from peft import LoraConfig,get_peft_model
        self.torch=torch;torch.manual_seed(42);torch.set_num_threads(1)
        config=Qwen2Config(vocab_size=31,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
            num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=32)
        self.model=get_peft_model(Qwen2ForCausalLM(config),LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj']),adapter_name='policy')
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.model.save_pretrained(self.tmp.name,selected_adapters=['policy'],safe_serialization=True)
        self.folder=Path(self.tmp.name)/'policy'

    def state(self):
        from peft import get_peft_model_state_dict
        return {k:v.detach().clone() for k,v in get_peft_model_state_dict(self.model,adapter_name='policy').items()}

    def corrupt_and_reject(self,kind):
        from safetensors.torch import load_file,save_file
        path=self.folder/'adapter_model.safetensors';weights=load_file(str(path));key=next(iter(weights))
        if kind=='missing':del weights[key]
        elif kind=='shape':weights[key]=weights[key].flatten()[:1].clone()
        elif kind=='nonfinite':weights[key].flatten()[0]=float('nan')
        save_file(weights,str(path));before=self.state()
        with self.assertRaises(ValueError):restore_named_lora(self.model,self.folder)
        after=self.state()
        self.assertTrue(all(self.torch.equal(before[k],after[k]) for k in before))

    def test_missing_key_rejected_before_mutation(self):self.corrupt_and_reject('missing')
    def test_wrong_shape_rejected_before_mutation(self):self.corrupt_and_reject('shape')
    def test_nonfinite_tensor_rejected_before_mutation(self):self.corrupt_and_reject('nonfinite')

    def test_actual_named_policy_restore_equals_every_saved_tensor(self):
        expected=self.state()
        with self.torch.no_grad():
            for name,p in self.model.named_parameters():
                if 'lora_' in name:p.add_(1.)
        report=restore_named_lora(self.model,self.folder)
        self.assertTrue(report['all_loaded_tensors_identical'])
        self.assertTrue(all(self.torch.equal(expected[k],self.state()[k]) for k in expected))


if __name__=='__main__':unittest.main()
