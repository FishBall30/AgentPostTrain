"""Independent numerical references plus checkpoint failure controls."""
from __future__ import annotations

import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural import KVCache, PatchEmbedding, gqa_step, siglip_loss
from resume_training import CONFIG, Trainer


def equal_state(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(equal_state(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(equal_state(a, b) for a, b in zip(left, right))
    return left == right


class GQATests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)

    def values(self, hq=4, hkv=2):
        return [torch.randn(2, h, 5, 3, dtype=torch.float64) for h in (hq, hkv, hkv)]

    def test_steps_match_independent_causal_sdpa_and_gradients(self):
        q, k, v = [x.requires_grad_() for x in self.values()]
        cache = None
        outputs = []
        for i in range(5):
            out, cache = gqa_step(q[:, :, i:i+1], k[:, :, i:i+1], v[:, :, i:i+1], cache)
            outputs.append(out)
        actual = torch.cat(outputs, dim=2)
        expected = F.scaled_dot_product_attention(q, k.repeat_interleave(2, dim=1),
                                                 v.repeat_interleave(2, dim=1), is_causal=True)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        probe = torch.randn_like(actual)
        actual_grad = torch.autograd.grad((actual*probe).sum(), (q, k, v), retain_graph=True)
        expected_grad = torch.autograd.grad((expected*probe).sum(), (q, k, v))
        for a, b in zip(actual_grad, expected_grad):
            torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)
        self.assertEqual(cache.key.shape, (2, 2, 5, 3))

    def test_mha_and_mqa_extremes(self):
        for kv_heads in (1, 4):
            q, k, v = self.values(hkv=kv_heads)
            actual, _ = gqa_step(q[:, :, :1], k[:, :, :1], v[:, :, :1])
            expected = v[:, :, :1].repeat_interleave(4 // kv_heads, dim=1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_cache_not_modified_and_first_inputs_not_aliased(self):
        q, k, v = self.values()
        _, cache = gqa_step(q[:, :, :1], k[:, :, :1], v[:, :, :1])
        before = cache.key.clone()
        k[:, :, 0] = 99
        _, new_cache = gqa_step(q[:, :, 1:2], k[:, :, 1:2], v[:, :, 1:2], cache)
        self.assertTrue(torch.equal(cache.key, before))
        self.assertEqual(new_cache.key.shape[2], 2)
        self.assertEqual(cache.key.shape[2], 1)

    def test_later_inputs_do_not_change_earlier_output(self):
        q, k, v = self.values()
        first, _ = gqa_step(q[:, :, :1], k[:, :, :1], v[:, :, :1])
        k[:, :, 1:] += 100
        v[:, :, 1:] -= 100
        second, _ = gqa_step(q[:, :, :1], k[:, :, :1], v[:, :, :1])
        self.assertTrue(torch.equal(first, second))

    def test_invalid_inputs_and_cache_capacity(self):
        q, k, v = [x[:, :, :1] for x in self.values()]
        _, cache = gqa_step(q, k, v)
        cases = [lambda: gqa_step(q[:, :3], k, v), lambda: gqa_step(q, k.float(), v),
                 lambda: gqa_step(q, k, v, cache, max_length=1),
                 lambda: gqa_step(q, k, v, max_length=True),
                 lambda: gqa_step(q*float('nan'), k, v),
                 lambda: gqa_step(q, k, v, KVCache(cache.key.float(), cache.value)),
                 lambda: gqa_step(q, k[:, :, :0], v),
                 lambda: gqa_step(q.repeat(1, 1, 2, 1), k, v)]
        for function in cases:
            with self.subTest(function=function), self.assertRaises(ValueError):
                function()


class SigLIPTests(unittest.TestCase):
    def test_hand_two_pairs_uses_sum_div_batch(self):
        image = torch.eye(2, dtype=torch.float64)
        loss = siglip_loss(image, image, torch.tensor(0., dtype=torch.float64), torch.tensor(0., dtype=torch.float64))
        self.assertAlmostEqual(loss.item(), math.log1p(math.exp(-1)) + math.log(2), places=14)

    def test_bce_reference_value_and_gradient(self):
        torch.manual_seed(13)
        a = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
        b = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
        scale = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
        bias = torch.tensor(-2., dtype=torch.float64, requires_grad=True)
        actual = siglip_loss(a, b, scale, bias)
        logits = F.normalize(a, dim=1) @ F.normalize(b, dim=1).T * scale.exp() + bias
        expected = F.binary_cross_entropy_with_logits(logits, torch.eye(3, dtype=torch.float64), reduction='sum') / 3
        torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
        actual_grads = torch.autograd.grad(actual, (a, b, scale, bias), retain_graph=True)
        expected_grads = torch.autograd.grad(expected, (a, b, scale, bias))
        for x, y in zip(actual_grads, expected_grads):
            torch.testing.assert_close(x, y, rtol=1e-11, atol=1e-12)

    def test_joint_permutation_invariance(self):
        torch.manual_seed(11)
        a, b = torch.randn(4, 3), torch.randn(4, 3)
        order = torch.tensor([2, 0, 3, 1])
        actual = siglip_loss(a, b, torch.tensor(1.), torch.tensor(-1.))
        reordered = siglip_loss(a[order], b[order], torch.tensor(1.), torch.tensor(-1.))
        torch.testing.assert_close(actual, reordered)

    def test_finite_extreme_logits_and_large_features(self):
        x = torch.eye(2, dtype=torch.float64) * 1e308
        loss = siglip_loss(x, x, torch.tensor(math.log(10000), dtype=torch.float64), torch.tensor(-5000., dtype=torch.float64))
        self.assertTrue(torch.isfinite(loss).item())
        self.assertLess(loss.item(), 1e-100)

    def test_reject_zero_and_invalid_scalars(self):
        x, z = torch.eye(2), torch.tensor(0.)
        cases = [lambda: siglip_loss(x*0, x, z, z), lambda: siglip_loss(x, x[:1], z, z),
                 lambda: siglip_loss(x, x, torch.tensor(float('inf')), z),
                 lambda: siglip_loss(x, x, torch.tensor(10000.), z),
                 lambda: siglip_loss(x, x, torch.tensor(-10000.), z),
                 lambda: siglip_loss(x, x, z.double(), z),
                 lambda: siglip_loss(x, x, z, torch.tensor([0.])),
                 lambda: siglip_loss(x*float('nan'), x, z, z)]
        for function in cases:
            with self.subTest(function=function), self.assertRaises(ValueError):
                function()


class PatchTests(unittest.TestCase):
    def test_conv2d_reference_value_and_gradient(self):
        torch.manual_seed(2)
        module = PatchEmbedding(3, 2, 5).double()
        image = torch.randn(2, 3, 6, 8, dtype=torch.float64, requires_grad=True)
        actual = module(image)
        expected = F.conv2d(image, module.projection.weight.reshape(5, 3, 2, 2),
                            module.projection.bias, stride=2).flatten(2).transpose(1, 2)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        parameters = (image, module.projection.weight, module.projection.bias)
        grads = torch.autograd.grad(actual.square().sum(), parameters, retain_graph=True)
        refs = torch.autograd.grad(expected.square().sum(), parameters)
        for a, b in zip(grads, refs):
            torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)

    def test_patch_and_pixel_order_hand_computed(self):
        module = PatchEmbedding(1, 2, 4).double()
        with torch.no_grad():
            module.projection.weight.copy_(torch.eye(4))
            module.projection.bias.zero_()
        result = module(torch.arange(16, dtype=torch.float64).reshape(1, 1, 4, 4))
        expected = torch.tensor([[[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]], dtype=torch.float64)
        self.assertTrue(torch.equal(result, expected))

    def test_bad_shape_dtype_and_nonfinite(self):
        module = PatchEmbedding(3, 2, 5)
        for image in (torch.zeros(1, 3, 5, 4), torch.zeros(1, 1, 4, 4),
                      torch.zeros(1, 3, 4, 4).double(), torch.full((1, 3, 4, 4), float('nan'))):
            with self.subTest(shape=image.shape), self.assertRaises(ValueError):
                module(image)
        with self.assertRaises(ValueError):
            PatchEmbedding(True, 2, 5)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'state.pt'

    def save_mutation(self, transform):
        trainer = Trainer()
        trainer.advance(7)
        state = copy.deepcopy(trainer.state())
        transform(state)
        torch.save(state, self.path)
        return self.path

    def test_reload_resumes_parameters_optimizer_rng_and_history(self):
        control = Trainer()
        control.advance(CONFIG['total_steps'])
        expected = copy.deepcopy(control.state())
        partial = Trainer()
        partial.advance(7)
        partial.save(self.path)
        restored = Trainer.load(self.path)
        restored.advance(CONFIG['total_steps'])
        self.assertTrue(equal_state(expected, restored.state()))

    def test_weights_only_restart_diverges(self):
        control = Trainer()
        control.advance(12)
        expected = copy.deepcopy(control.state())
        partial = Trainer()
        partial.advance(7)
        partial.save(self.path)
        restored = Trainer.load(self.path)
        restored.optimizer = torch.optim.AdamW(restored.model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'], foreach=False)
        restored.advance(12)
        self.assertFalse(equal_state(expected['model'], restored.state()['model']))

    def test_wrong_dropout_rng_diverges(self):
        control = Trainer()
        control.advance(12)
        expected = copy.deepcopy(control.state())
        partial = Trainer()
        partial.advance(7)
        partial.save(self.path)
        restored = Trainer.load(self.path)
        torch.manual_seed(99)
        restored.advance(12)
        self.assertFalse(equal_state(expected['model'], restored.state()['model']))

    def test_reject_bad_config_or_data_hash(self):
        for field in ('config', 'dataset_sha256', 'torch_version'):
            self.save_mutation(lambda x: x.__setitem__(field, 'changed'))
            with self.subTest(field=field), self.assertRaises(ValueError):
                Trainer.load(self.path)

    def test_reject_missing_optimizer_state(self):
        self.save_mutation(lambda x: x['optimizer']['state'].clear())
        with self.assertRaises(ValueError):
            Trainer.load(self.path)

    def test_reject_optimizer_config_changed(self):
        self.save_mutation(lambda x: x['optimizer']['param_groups'][0].__setitem__('lr', 0.9))
        with self.assertRaises(ValueError):
            Trainer.load(self.path)

    def test_reject_bad_sampler_order_cursor_and_rng(self):
        mutations = [lambda x: x['order'].__setitem__(0, x['order'][1]),
                     lambda x: x.__setitem__('cursor', 1),
                     lambda x: x.__setitem__('sampler_rng', torch.zeros(2, dtype=torch.uint8)),
                     lambda x: x['batches'][0].reverse()]
        for mutation in mutations:
            self.save_mutation(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                Trainer.load(self.path)

    def test_reject_bad_rng_and_nonfinite(self):
        mutations = [lambda x: x.__setitem__('torch_rng', torch.zeros(2)),
                     lambda x: x['losses'].__setitem__(0, float('nan')),
                     lambda x: x['model']['0.weight'].__setitem__((0, 0), float('inf'))]
        for mutation in mutations:
            self.save_mutation(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                Trainer.load(self.path)

    def test_reject_invalid_step_and_output_overwrite(self):
        trainer = Trainer()
        for stop in (-1, True, CONFIG['total_steps'] + 1):
            with self.assertRaises(ValueError):
                trainer.advance(stop)
        trainer.save(self.path)
        with self.assertRaises(FileExistsError):
            trainer.save(self.path)

    def test_truncated_checkpoint_is_not_silently_reset(self):
        self.path.write_bytes(b'PK\x03\x04truncated')
        with self.assertRaises((RuntimeError, EOFError, ValueError, OSError)):
            Trainer.load(self.path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
