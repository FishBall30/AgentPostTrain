import copy
import itertools
import math
import random
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common_practice import algorithms as a
from common_practice import numerical as n
from common_practice.neural import GroupedQueryAttention,LoRALinear,RMSNorm,attention
from common_practice.train import AnalyticDataset,Classifier,accumulate_mean_gradient,warmup_cosine_scale

torch.set_num_threads(1)


def linked(values):
    dummy=tail=a.Node(0)
    for value in values:
        tail.next=a.Node(value)
        tail=tail.next
    return dummy.next


def values(head):
    result=[]
    while head is not None:
        result.append(head.value)
        head=head.next
    return result


class AlgorithmTests(unittest.TestCase):
    def test_list_reverse_round_trip_and_identity(self):
        head=linked([1,2,3])
        old_tail=head.next.next
        reverse=a.reverse_list(head)
        self.assertIs(reverse,old_tail)
        self.assertEqual(values(reverse),[3,2,1])
        self.assertIs(a.reverse_list(reverse),head)
        self.assertIsNone(a.reverse_list(None))

    def test_cycle_entry_by_node_identity(self):
        head=linked([7,7,7,7])
        entry=head.next
        head.next.next.next.next=entry
        self.assertIs(a.cycle_entry(head),entry)
        singleton=a.Node(1)
        singleton.next=singleton
        self.assertIs(a.cycle_entry(singleton),singleton)
        self.assertIsNone(a.cycle_entry(linked([1,2,3])))

    def test_merge_disjoint_sorted_lists(self):
        self.assertEqual(values(a.merge_sorted_lists(linked([1,3,3]),linked([2,3,4]))),[1,2,3,3,3,4])
        self.assertEqual(values(a.merge_sorted_lists(None,linked([1]))),[1])

    def test_lru_reads_and_updates_refresh_recency(self):
        cache=a.LRUCache(2)
        cache.put(1,10);cache.put(2,20)
        self.assertEqual(cache.get(1),10)
        cache.put(3,30)
        self.assertEqual(cache.get(2),-1)
        cache.put(1,11);cache.put(4,40)
        self.assertEqual(cache.get(3),-1)
        self.assertEqual(cache.get(1),11)
        empty=a.LRUCache(0);empty.put(1,1)
        self.assertEqual(empty.get(1),-1)
        with self.assertRaises(ValueError):a.LRUCache(True)

    def test_unique_substring_against_exhaustive_substrings(self):
        rng=random.Random(2)
        for _ in range(50):
            text=''.join(rng.choices('ab好c',k=rng.randrange(9)))
            expected=max([0]+[j-i for i in range(len(text)) for j in range(i+1,len(text)+1)
                               if len(set(text[i:j]))==j-i])
            self.assertEqual(a.longest_unique_substring(text),expected)

    def test_order_statistics_against_sort_without_input_mutation(self):
        rng=random.Random(3)
        for size in range(1,20):
            data=rng.choices(range(-4,5),k=size)
            original=data.copy()
            for k in range(1,size+1):
                self.assertEqual(a.kth_largest_heap(data,k),sorted(data,reverse=True)[k-1])
                self.assertEqual(a.kth_largest_quickselect(data,k),sorted(data,reverse=True)[k-1])
            self.assertEqual(data,original)
        for function in (a.kth_largest_heap,a.kth_largest_quickselect):
            with self.assertRaises(ValueError):function([],1)
            with self.assertRaises(ValueError):function([1],True)

    def test_top_k_tie_contract(self):
        self.assertEqual(a.top_k_frequent([2,2,1,1,3],2),[1,2])
        self.assertEqual(a.top_k_frequent([],0),[])
        with self.assertRaises(ValueError):a.top_k_frequent([1],2)

    def test_water_against_per_position_envelope(self):
        rng=random.Random(4)
        for _ in range(50):
            heights=rng.choices(range(5),k=rng.randrange(12))
            expected=sum(min(max(heights[:i+1]),max(heights[i:]))-h for i,h in enumerate(heights))
            self.assertEqual(a.trapped_water(heights),expected)
        with self.assertRaises(ValueError):a.trapped_water([-1,2])

    def test_three_sum_against_combinations(self):
        rng=random.Random(5)
        for _ in range(50):
            data=rng.choices(range(-4,5),k=rng.randrange(10))
            expected={tuple(sorted(group)) for group in itertools.combinations(data,3) if sum(group)==0}
            self.assertEqual(set(a.three_sum(data)),expected)
            self.assertEqual(len(a.three_sum(data)),len(expected))

    def test_intervals_endpoint_and_containment(self):
        self.assertEqual(a.merge_intervals([(1,4),(2,3),(4,5),(8,9)]),[(1,5),(8,9)])
        self.assertEqual(a.merge_intervals([]),[])
        with self.assertRaises(ValueError):a.merge_intervals([(2,1)])


class NumericalTests(unittest.TestCase):
    def test_softmax_large_offset_extremes_and_invariance(self):
        expected=np.array([1,math.e,math.e**2]);expected/=expected.sum()
        np.testing.assert_allclose(n.softmax([10000,10001,10002]),expected,rtol=1e-12)
        np.testing.assert_array_equal(n.softmax([1e308,-1e308]),[1,0])
        np.testing.assert_allclose(n.softmax([[1,2],[3,4]]).sum(axis=1),[1,1])

    def test_cross_entropy_against_logsumexp_and_torch(self):
        logits=np.array([[10000,10001,10002],[-3,2,1]],dtype=float)
        labels=np.array([2,0])
        expected=F.cross_entropy(torch.tensor(logits),torch.tensor(labels)).item()
        self.assertAlmostEqual(n.cross_entropy(logits,labels),expected,places=12)
        self.assertAlmostEqual(n.cross_entropy([[0,0]],[0]),math.log(2),places=12)
        with self.assertRaises(ValueError):n.cross_entropy([[1e308,-1e308]],[1])

    def test_auc_ties_against_pairwise_definition(self):
        rng=np.random.default_rng(6)
        for _ in range(50):
            labels=rng.integers(0,2,12);scores=rng.integers(-2,3,12)
            pos=scores[labels==1];neg=scores[labels==0]
            if not len(pos) or not len(neg):continue
            oracle=np.mean([float(p>q)+0.5*(p==q) for p in pos for q in neg])
            self.assertAlmostEqual(n.exact_auc(labels,scores),oracle,places=12)
        self.assertEqual(n.exact_auc([0,1],[2,2]),0.5)
        self.assertIsNone(n.exact_auc([1,1],[1,2]))

    def test_numeric_inputs_reject_invalid_shapes_and_values(self):
        for bad in ([float('nan')],[float('inf')],[],['1','2'],[True,False]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):n.softmax(bad)
        with self.assertRaises(ValueError):n.cross_entropy([[0,1]],[2])
        with self.assertRaises(ValueError):n.exact_auc([0,2],[1,2])

    def test_info_nce_independent_two_pair_oracle(self):
        self.assertAlmostEqual(n.info_nce([[1,0],[0,1]],[[1,0],[0,1]],1),math.log1p(math.exp(-1)),places=12)
        self.assertAlmostEqual(n.info_nce([[100,0],[0,0.01]],[[1,0],[0,1]],1),math.log1p(math.exp(-1)),places=12)
        with self.assertRaises(ValueError):n.info_nce([[0,0]],[[1,0]])

    def test_kmeans_hand_clusters_final_labels_and_empty_clusters(self):
        result=n.kmeans([[0],[2],[10],[12]],2,seed=42)
        np.testing.assert_allclose(sorted(result['centers'][:,0]),[1,11])
        self.assertAlmostEqual(result['inertia'],4)
        self.assertTrue(result['converged'])
        tied=n.kmeans([[1,1],[1,1],[1,1]],3)
        self.assertEqual(len(tied['empty_clusters']),2)
        stopped=n.kmeans([[0],[2],[10],[12]],2,seed=0,max_iter=1,tol=0)
        self.assertFalse(stopped['converged'])
        self.assertEqual(stopped['iterations'],1)

    def test_kmeans_overflow_and_invalid_budget(self):
        with self.assertRaises(ValueError):n.kmeans([[1e308],[-1e308]],1)
        with self.assertRaises(ValueError):n.kmeans([[1]],2)
        with self.assertRaises(ValueError):n.kmeans([[1]],1,max_iter=0)

    def test_sampling_crossing_token_and_determinism(self):
        np.testing.assert_allclose(n.sampling_probs(np.log([0.6,0.3,0.1]),top_p=0.8),[2/3,1/3,0])
        np.testing.assert_array_equal(n.sampling_probs([1,1,1],top_k=1),[1,0,0])
        np.testing.assert_allclose(n.sampling_probs([10001,10002]),n.sampling_probs([1,2]))
        first=np.random.default_rng(99);second=np.random.default_rng(99)
        self.assertEqual([n.sample_token([1,2,3],first) for _ in range(20)],
                         [n.sample_token([1,2,3],second) for _ in range(20)])
        with self.assertRaises(ValueError):n.sampling_probs([1,2],temperature=0)
        with self.assertRaises(ValueError):n.sampling_probs([1,2],top_p=0)


class NeuralTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(2026)

    def test_causal_attention_hand_prefix_means(self):
        q=torch.zeros(1,1,3,2,dtype=torch.float64)
        result,weights=attention(q,q,torch.tensor([[[[2.],[4.],[6.]]]],dtype=torch.float64),causal=True)
        torch.testing.assert_close(result.flatten(),torch.tensor([2.,3.,4.],dtype=torch.float64))
        self.assertEqual(int(torch.count_nonzero(weights.triu(1))),0)

    def test_attention_against_pytorch_math_reference(self):
        q,k,v=[torch.randn(2,2,4,3,dtype=torch.float64) for _ in range(3)]
        result,_=attention(q,k,v,causal=True)
        torch.testing.assert_close(result,F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0),atol=1e-12,rtol=1e-12)

    def test_fully_masked_rows_and_gradients_are_finite(self):
        q=torch.randn(1,1,2,3,requires_grad=True)
        mask=torch.tensor([[False,False],[True,False]])
        result,weights=attention(q,q,q,keep_mask=mask)
        torch.testing.assert_close(result[0,0,0],torch.zeros(3))
        self.assertEqual(float(weights[0,0,0].detach().sum()),0)
        result.sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_gqa_and_mha_projected_reference_and_no_future_leak(self):
        x=torch.randn(2,5,8,dtype=torch.float64)
        for kv_heads in (1,2,4):
            model=GroupedQueryAttention(8,4,kv_heads).double()
            q=model.q(x).reshape(2,5,4,2).transpose(1,2)
            k=model.k(x).reshape(2,5,kv_heads,2).transpose(1,2).repeat_interleave(4//kv_heads,1)
            v=model.v(x).reshape(2,5,kv_heads,2).transpose(1,2).repeat_interleave(4//kv_heads,1)
            expected=model.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(2,5,8))
            torch.testing.assert_close(model(x),expected,atol=1e-12,rtol=1e-12)
            changed=x.clone();changed[:,3:]+=100
            torch.testing.assert_close(model(x)[:,:3],model(changed)[:,:3],atol=1e-12,rtol=1e-12)
        with self.assertRaises(ValueError):GroupedQueryAttention(8,4,3)

    def test_rmsnorm_hand_example_and_zero(self):
        model=RMSNorm(2,eps=1e-6).double()
        x=torch.tensor([[3.,4.],[0.,0.]],dtype=torch.float64)
        expected=torch.tensor([[3/math.sqrt(12.5+1e-6),4/math.sqrt(12.5+1e-6)],[0,0]],dtype=torch.float64)
        torch.testing.assert_close(model(x),expected)
        with self.assertRaises(ValueError):model(torch.tensor([[float('nan'),1.]]))

    def test_lora_initial_identity_and_gradient_flow(self):
        model=LoRALinear(3,2,rank=2,alpha=4).double()
        x=torch.randn(4,3,dtype=torch.float64)
        original=model.base.weight.detach().clone()
        torch.testing.assert_close(model(x),model.base(x))
        optimizer=torch.optim.SGD(model.parameters(),lr=0.1)
        model(x).square().sum().backward()
        self.assertEqual(float(model.a.grad.abs().sum()),0)
        self.assertGreater(float(model.b.grad.abs().sum()),0)
        self.assertIsNone(model.base.weight.grad)
        optimizer.step();optimizer.zero_grad()
        model(x).square().sum().backward()
        self.assertGreater(float(model.a.grad.abs().sum()),0)
        torch.testing.assert_close(model.base.weight,original)
        torch.testing.assert_close(model(x),F.linear(x,model.merged_weight(),model.base.bias))


class TrainingTests(unittest.TestCase):
    def test_native_cpu_bfloat16_autocast_backward(self):
        torch.manual_seed(12)
        model=Classifier()
        x=torch.randn(5,8);y=torch.tensor([0,1,0,1,0])
        observed=set()
        previous=torch.backends.mkldnn.enabled
        try:
            torch.backends.mkldnn.enabled=False
            accumulate_mean_gradient(model,[(x,y)],torch.device('cpu'),amp=True,precision_log=observed)
        finally:
            torch.backends.mkldnn.enabled=previous
        self.assertEqual(observed,{'torch.bfloat16'})
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_unequal_microbatches_match_full_batch_gradient(self):
        torch.manual_seed(11)
        model=Classifier().double();reference=copy.deepcopy(model)
        x=torch.randn(7,8,dtype=torch.float64);y=torch.tensor([0,1,1,0,0,1,0])
        F.cross_entropy(reference(x),y).backward()
        accumulate_mean_gradient(model,[(x[:2],y[:2]),(x[2:6],y[2:6]),(x[6:],y[6:])],torch.device('cpu'))
        for left,right in zip(model.parameters(),reference.parameters()):
            torch.testing.assert_close(left.grad,right.grad,atol=1e-12,rtol=1e-12)

    def test_scheduler_endpoints(self):
        np.testing.assert_allclose([warmup_cosine_scale(i,6,2) for i in range(6)],[0.5,1,1,0.75,0.25,0],atol=1e-15)
        self.assertEqual(warmup_cosine_scale(0,1,0),1)
        with self.assertRaises(ValueError):warmup_cosine_scale(6,6,2)

    def test_analytic_dataset_seed_and_label_rule(self):
        one,two=AnalyticDataset(32,1),AnalyticDataset(32,2)
        torch.testing.assert_close(one.x,AnalyticDataset(32,1).x)
        self.assertFalse(torch.equal(one.x,two.x))
        self.assertEqual(len(one),32)
        self.assertEqual(set(one.y.tolist()),{0,1})


if __name__=='__main__':unittest.main()
