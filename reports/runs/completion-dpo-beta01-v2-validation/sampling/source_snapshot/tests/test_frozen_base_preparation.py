"""Real tiny CPU Qwen controls; no 7B memory or task-quality claims."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

if not all(importlib.util.find_spec(name) for name in ('torch','peft','transformers','tokenizers','llamafactory')):
    raise unittest.SkipTest('optional pinned training environment required for real CPU preparation controls')

os.environ.update(CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_DISABLED='true')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Qwen2Config, Qwen2ForCausalLM, TrainingArguments, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from llamafactory.hparams import FinetuningArguments
from agentposttrain.frozen_base_preparation import prepare_frozen_bf16_base
from agentposttrain.lf_dpo import FrozenPairCollator, SelectedPositionDPOTrainer

torch.set_num_threads(2)
ROWS = [{'prompt_ids': [1, 5, 6, 7, 8, 9], 'chosen_ids': [20, 21, 2], 'rejected_ids': [22, 2]},
        {'prompt_ids': [1, 13, 14, 15], 'chosen_ids': [23, 2], 'rejected_ids': [24, 25, 26, 2]}]


def base():
    torch.manual_seed(431)
    config = Qwen2Config(vocab_size=64, hidden_size=24, intermediate_size=48, num_hidden_layers=1,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                        attention_dropout=0., pad_token_id=0, bos_token_id=1, eos_token_id=2,
                        use_cache=False, tie_word_embeddings=False)
    config._attn_implementation = 'eager'
    return Qwen2ForCausalLM(config).to(dtype=torch.bfloat16)


def adapted(original, revised):
    model = deepcopy(original)
    if revised:
        preparation = prepare_frozen_bf16_base(model)
    else:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
        preparation = None
    torch.manual_seed(913)
    model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.,
                           target_modules=['q_proj', 'v_proj'], bias='none', task_type='CAUSAL_LM'), adapter_name='policy')
    model.add_adapter('reference', deepcopy(model.peft_config['policy']))
    # Deliberately non-identical, nonzero adapters avoid constant log(2) loss.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'lora_' in name:
                parameter.normal_(0., .1 if '.policy.' in name else .07)
    model.set_adapter('policy')
    return model, preparation


def trainer(model, directory):
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(
        {'<pad>': 0, '<bos>': 1, '<eos>': 2, '<unk>': 3, **{f't{i}': i for i in range(4, 64)}}, unk_token='<unk>')),
        pad_token='<pad>', bos_token='<bos>', eos_token='<eos>', unk_token='<unk>')
    return SelectedPositionDPOTrainer(model=model, ref_model=None,
        finetuning_args=FinetuningArguments(stage='dpo', finetuning_type='lora', pref_beta=.1, pref_loss='sigmoid'),
        processor=None, tokenizer=tokenizer,
        args=TrainingArguments(output_dir=directory, use_cpu=True, bf16=True, report_to=[],
            gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
            remove_unused_columns=False, dataloader_pin_memory=False, label_names=['labels']),
        data_collator=FrozenPairCollator(pad_token_id=0, eos_token_id=2, vocab_size=64, max_length=128))


class FrozenBaseTests(unittest.TestCase):
    def test_storage_values_norms_freeze_and_gc_are_real(self):
        model = base()
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        method = model.gradient_checkpointing_enable.__func__
        result = prepare_frozen_bf16_base(model)
        self.assertIs(model.gradient_checkpointing_enable.__func__, method)
        self.assertEqual(result['input_embedding_forward_hooks'], 1)
        self.assertFalse(result['model_is_loaded_in_4bit'])
        self.assertTrue(result['all_base_parameters_frozen'])
        for name, parameter in model.named_parameters():
            self.assertFalse(parameter.requires_grad)
            self.assertTrue(torch.equal(parameter.detach().to(before[name].dtype), before[name]))
            self.assertEqual(parameter.dtype, torch.float32 if 'norm' in name else torch.bfloat16)
        self.assertTrue(model.get_input_embeddings()(torch.tensor([[1, 2]])).requires_grad)
        for module in model.modules():
            if hasattr(module, '_gradient_checkpointing_func'):
                self.assertIs(module._gradient_checkpointing_func.keywords['use_reentrant'], False)

    def test_arbitrary_fp32_matrices_are_rejected_before_mutation(self):
        model = base().float()
        with self.assertRaisesRegex(ValueError, 'already be BF16'):
            prepare_frozen_bf16_base(model)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_preloaded_adapter_is_rejected(self):
        model = get_peft_model(base(), LoraConfig(r=2, target_modules=['q_proj'], task_type='CAUSAL_LM'))
        with self.assertRaisesRegex(ValueError, 'before loading any adapter'):
            prepare_frozen_bf16_base(model)

    def test_actual_lf_logps_gradients_and_updated_loss_finite_precision_control(self):
        original = base()
        old, _ = adapted(original, False)
        new, preparation = adapted(original, True)
        # Match production load_adapter's FP32 adapter computation. A plain
        # tiny add_adapter can inherit BF16 from the base, so do not let its
        # initializer or dtype create a hidden reference-weight difference.
        shared = {n: p.detach().float().clone() for n, p in old.named_parameters() if 'lora_' in n}
        with torch.no_grad():
            for model in (old, new):
                for name, parameter in model.named_parameters():
                    if name in shared:
                        parameter.data = shared[name].clone()
        for model in (old, new):
            current = dict(model.named_parameters())
            self.assertTrue(all(current[n].dtype == torch.float32 and torch.equal(current[n], value) for n, value in shared.items()))
        batch = FrozenPairCollator(pad_token_id=0, eos_token_id=2, vocab_size=64, max_length=128)(ROWS)
        reference = [{n: p.detach().clone() for n, p in m.named_parameters() if '.policy.' not in n} for m in (old, new)]
        observed = []
        with tempfile.TemporaryDirectory() as directory:
            trainers = [trainer(m, str(Path(directory) / name)) for m, name in zip((old, new), ('old', 'new'))]
            for stage in ('before_update', 'after_one_policy_update'):
                values = []
                for model, runtime in zip((old, new), trainers):
                    model.zero_grad(set_to_none=True)
                    with torch.autocast('cpu', dtype=torch.bfloat16):
                        forward = runtime.concatenated_forward(model, batch)
                        loss, _ = runtime.get_batch_loss_metrics(model, batch)
                    loss.backward()
                    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if '.policy.' in n}
                    self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if '.policy.' not in n))
                    values.append((loss.detach(), {k: forward[k].detach() for k in ('chosen_logps', 'rejected_logps')}, grads))
                (lo, po, go), (ln, pn, gn) = values
                torch.testing.assert_close(lo, ln, rtol=0.003, atol=0.003)
                for key in po:
                    torch.testing.assert_close(po[key], pn[key], rtol=0.002, atol=0.02)
                maximum = max(float((go[k] - gn[k]).abs().max()) for k in go)
                norm_error = float(torch.sqrt(sum((go[k] - gn[k]).square().sum() for k in go)))
                norm = float(torch.sqrt(sum(go[k].square().sum() for k in go)))
                self.assertGreater(norm, 0)
                self.assertLessEqual(maximum, .01)
                self.assertLessEqual(norm_error / norm, .10)
                observed.append({'stage': stage, 'old_loss': float(lo), 'new_loss': float(ln),
                    'max_logp_error': max(float((po[k]-pn[k]).abs().max()) for k in po),
                    'max_gradient_error': maximum, 'gradient_relative_l2_error': norm_error / norm})
                if stage == 'before_update':
                    for model in (old, new):
                        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.01)
                        optimizer.step()
            for model, unchanged in zip((old, new), reference):
                current = dict(model.named_parameters())
                self.assertTrue(all(torch.equal(current[n].detach(), value) for n, value in unchanged.items()))
        print(json.dumps({'scope': 'tiny unquantized CPU BF16 finite-tolerance control, not 7B bitwise equivalence',
                          'initial_cross_path_adapter_dtype_and_values_identical': True,
                          'observations': observed, 'new_storage': preparation}, sort_keys=True))

    def test_equal_initial_policy_reference_log2_still_has_policy_gradient(self):
        model, _ = adapted(base(), True)
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, parameter in params.items():
                if '.policy.' in name:
                    parameter.data = parameter.detach().float()
                    params[name.replace('.policy.', '.reference.')].data = parameter.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            runtime = trainer(model, directory)
            batch = runtime.data_collator(ROWS)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                loss, _ = runtime.get_batch_loss_metrics(model, batch)
            self.assertAlmostEqual(float(loss.detach()), float(torch.log(torch.tensor(2.))), places=6)
            loss.backward()
            self.assertGreater(sum(float(p.grad.square().sum()) for n, p in model.named_parameters() if '.policy.' in n), 0)
            self.assertTrue(all(p.grad is None for n, p in model.named_parameters() if '.policy.' not in n))


if __name__ == '__main__':
    unittest.main(verbosity=2)
