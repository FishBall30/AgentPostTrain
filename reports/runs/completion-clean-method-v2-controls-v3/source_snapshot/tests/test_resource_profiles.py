"""Independent dominance oracle, not a model memory benchmark."""
from pathlib import Path
import importlib.util
import random
import unittest
from copy import deepcopy
import hashlib
import json

MODULE=Path(__file__).resolve().parents[1]/'src/agentposttrain/resource_profiles.py'
spec=importlib.util.spec_from_file_location('staged_resource_profiles',MODULE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class ResourceProfileTests(unittest.TestCase):
    def test_midrange_joint_shape_can_be_nondominated(self):
        rows=[{'index':0,'padded_tokens':100,'projected_positions':10},
              {'index':1,'padded_tokens':50,'projected_positions':40},
              {'index':2,'padded_tokens':80,'projected_positions':30},
              {'index':3,'padded_tokens':60,'projected_positions':15}]
        result=module.pareto_candidates(rows)
        self.assertEqual([r['index'] for r in result['selected']],[0,2,1])
        self.assertTrue(result['entire_shape_frontier_probed'])

    def test_random_frontier_matches_pairwise_dominance_and_ties(self):
        rng=random.Random(917)
        for unused in range(20):
            rows=[{'index':i,'padded_tokens':rng.randint(15,30),'projected_positions':rng.randint(1,14)} for i in range(30)]
            expected=set()
            for row in rows:
                xy=(row['padded_tokens'],row['projected_positions'])
                dominators=[other for other in rows if other['padded_tokens']>=xy[0] and other['projected_positions']>=xy[1]
                            and ((other['padded_tokens'],other['projected_positions'])!=xy or other['index']<row['index'])]
                if not dominators:expected.add(row['index'])
            self.assertEqual({r['index'] for r in module.pareto_candidates(rows)['frontier']},expected)

    def test_bounded_subset_preserves_extremes_and_discloses_omitted_frontier(self):
        rows=[{'index':i,'padded_tokens':100-i,'projected_positions':i+1} for i in range(20)]
        result=module.pareto_candidates(rows,limit=3)
        self.assertEqual([r['index'] for r in result['selected']],[0,9,19])
        self.assertFalse(result['entire_shape_frontier_probed']);self.assertEqual(len(result['frontier']),20)

    def test_shapes_and_boolean_values_cannot_pass_as_integer_measurements(self):
        row={'input_ids':[2,3,4,5,6,7,8,9,10],'attention_mask':[1]*9,'labels':[-100]*6+[8,9,10]}
        sft=module.sft_candidates([row])['selected'][0]
        self.assertEqual((sft['padded_tokens'],sft['projected_positions']),(16,3))
        dpo=module.dpo_candidates([{'prompt_ids':[3]*8,'chosen_ids':[4,2],'rejected_ids':[5,6,2]}])['selected'][0]
        self.assertEqual((dpo['padded_tokens'],dpo['projected_positions']),(11,3))
        row['labels'][7]=True
        with self.assertRaises(ValueError):module.sft_candidates([row])
        with self.assertRaises(ValueError):module.pareto_candidates([{'index':True,'padded_tokens':4,'projected_positions':1}])

    def profile_fixture(self,kind):
        if kind=='sft':
            row={'input_ids':[3,4,5,2],'labels':[-100,-100,5,2],'attention_mask':[1,1,1,1]}
            shape={'index':0,'input_tokens':4,'padded_tokens':8,'projected_positions':2};accum=8
            field='row_sha256'
        else:
            row={'prompt_ids':[3,4],'chosen_ids':[5,2],'rejected_ids':[6,2]}
            shape={'index':0,'prompt_tokens':2,'chosen_tokens':2,'rejected_tokens':2,'padded_tokens':4,'projected_positions':2};accum=4
            field='pair_sha256'
        data={'train':[row],'validation':[deepcopy(row)]}
        plans={split:{'rows':1,'frontier':[shape],'selected':[shape],'entire_shape_frontier_probed':True,
                     'scope':'finite shape risk probe; no guarantee of all-data OOM freedom'} for split in data}
        rh=hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        cases=[]
        for split,phase in [('train','optimizer_state_warmup'),('train','measured'),('validation','measured')]:
            case={**shape,'split':split,'phase':phase,'status':'completed',field:rh,
                  'optimizer_update':split=='train','optimizer_state_bytes_before':0 if phase=='optimizer_state_warmup' else 128,
                  'microbatch_count':accum if split=='train' else 1,'gradient_norm_before_clip':1. if split=='train' else None,
                  'peak_allocated_bytes':1024,'peak_reserved_bytes':2048}
            if phase=='optimizer_state_warmup':case['warmup']=True
            cases.append(case)
        return {'selection_limit':16,'shape_plans':plans,'cases':cases,'optimizer_updates':2,
                'prepared_forward':True,'prepared_optimizer':True,'validation_used_for_optimization':False,
                'actual_gradient_accumulation_steps':accum},data,accum

    def test_complete_case_set_required_not_just_one_validation_case(self):
        # Deliberately authored metadata fixtures; these do not claim GPU use.
        for kind in ('sft','dpo'):
            profile,data,accum=self.profile_fixture(kind)
            self.assertEqual(module.validate_profile_coverage(profile,data,kind=kind,accumulation=accum)['verified_cases'],3)
            for altered in ([profile['cases'][-1]],profile['cases'][1:],profile['cases']+[profile['cases'][1]],list(reversed(profile['cases']))):
                changed=deepcopy(profile);changed['cases']=altered
                with self.subTest(kind=kind,cases=len(altered)),self.assertRaises(ValueError):
                    module.validate_profile_coverage(changed,data,kind=kind,accumulation=accum)

    def test_row_identity_resident_adam_accumulation_and_no_validation_updates(self):
        for kind in ('sft','dpo'):
            profile,data,accum=self.profile_fixture(kind)
            for index,field,value in [(1,'microbatch_count',1),(1,'optimizer_state_bytes_before',0),
                    (2,'optimizer_update',True),(1,'status','running'),(0,'index',True),
                    (1,'row_sha256' if kind=='sft' else 'pair_sha256','wrong'),(2,'gradient_norm_before_clip',0.)]:
                changed=deepcopy(profile);changed['cases'][index][field]=value
                with self.subTest(kind=kind,field=field),self.assertRaises(ValueError):
                    module.validate_profile_coverage(changed,data,kind=kind,accumulation=accum)
            changed=deepcopy(profile);changed['prepared_forward']=False
            with self.assertRaises(ValueError):module.validate_profile_coverage(changed,data,kind=kind,accumulation=accum)


if __name__=='__main__':unittest.main()
