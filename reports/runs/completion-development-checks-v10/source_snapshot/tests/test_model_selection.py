"""Explicit metadata fixtures; not real training or model-quality results."""
from copy import deepcopy
from pathlib import Path
import importlib.util
import unittest

spec=importlib.util.spec_from_file_location('staged_model_selection',Path(__file__).resolve().parents[1]/'src/agentposttrain/model_selection.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class ModelSelectionTests(unittest.TestCase):
    def base(self):return {'status':'completed','exit_code':0,'source_unchanged':True,'training_performed':True,
        'optimizer_updates':3,'selected_validation_loss':1.}
    def sft(self):
        return [self.base()|{'framework':'LLaMA-Factory','data_run_sha256':'fixture-data',
            'selection_tensor_verification':{'selected_export_matches_best_tensors':True},
            'config':{'lora_rank':rank,'learning_rate':rate,'num_train_epochs':2,'seed':9,'data_seed':9,
                      'gradient_accumulation_steps':8,'per_device_train_batch_size':1,'cutoff_len':4096}}
            for rank,rate in [(32,1e-4),(16,1e-4),(32,2e-5),(16,2e-5)]]
    def dpo(self):
        runs=[self.base()|{'framework':'LLaMA-Factory DPO','beta':beta,'sft_run_sha256':'fixture-sft',
              'preference_run_sha256':'fixture-prefs','reference_before':{'hash':'same'},'reference_after':{'hash':'same'},
              'selected_export_matches_best_tensors':True,
              'training_config':{'num_train_epochs':2,'learning_rate':5e-6,'gradient_accumulation_steps':4,
                  'per_device_train_batch_size':1,'per_device_eval_batch_size':1,'seed':9,'data_seed':9,
                  'optim':'adamw_torch','weight_decay':0.,'lr_scheduler_type':'cosine','warmup_ratio':.1,
                  'max_grad_norm':1.,'gradient_checkpointing':True,'gradient_checkpointing_kwargs':{'use_reentrant':False},
                  'bf16':True,'fp16':False},
              'finetuning_config':{'stage':'dpo','pref_loss':'sigmoid','pref_beta':beta}}
              for beta in (.2,.1)]
        evaluations=[{'split':'validation','task_count':100,'strict_pass_at_1':{'numerator':10,'denominator':100},
            'temperature':0.,'memory_mode':'full','task_manifest_sha256':'fixture-tasks',
            'inference_protocol_sha256':'fixture-inference'} for unused in range(2)]
        return runs,evaluations

    def test_sft_minimum_loss_and_exact_tie_rank_rate(self):
        rows=self.sft();self.assertEqual(module.choose_sft(rows),3)
        rows[0]['selected_validation_loss']=.5;self.assertEqual(module.choose_sft(rows),0)
        rows[0]['config']['num_train_epochs']=3
        with self.assertRaises(ValueError):module.choose_sft(rows)

    def test_missing_grid_changed_data_and_discarded_profile_are_rejected(self):
        rows=self.sft()
        for variant in (rows[:3],rows[:3]+[deepcopy(rows[0])]):
            with self.assertRaises(ValueError):module.choose_sft(variant)
        rows[0]['data_run_sha256']='other'
        with self.assertRaises(ValueError):module.choose_sft(rows)
        rows=self.sft();rows[0]['profile_only']=True
        with self.assertRaises(ValueError):module.choose_sft(rows)

    def test_dpo_cross_beta_never_selects_using_smaller_scaled_loss(self):
        runs,evaluation=self.dpo();runs[0]['selected_validation_loss']=.00001
        self.assertEqual(module.choose_dpo(runs,evaluation),1)
        evaluation[0]['strict_pass_at_1']['numerator']=11
        self.assertEqual(module.choose_dpo(runs,evaluation),0)

    def test_test_subset_protocol_change_and_reference_drift_reject(self):
        for field,value in [('split','test'),('task_count',26),('inference_protocol_sha256','other')]:
            runs,evaluations=self.dpo();evaluations[0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):module.choose_dpo(runs,evaluations)
        runs,evaluations=self.dpo();runs[0]['reference_after']={'hash':'changed'}
        with self.assertRaises(ValueError):module.choose_dpo(runs,evaluations)

    def test_dpo_budget_differences_and_omissions_cannot_masquerade_as_beta_ablation(self):
        for field,value in [('num_train_epochs',5),('learning_rate',.01),('bf16',False),
                            ('gradient_accumulation_steps',8),('seed',2),('warmup_ratio',0.)]:
            runs,evaluations=self.dpo();runs[0]['training_config'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):module.choose_dpo(runs,evaluations)
        runs,evaluations=self.dpo();del runs[0]['training_config']['per_device_eval_batch_size']
        with self.assertRaises(ValueError):module.choose_dpo(runs,evaluations)
        runs,evaluations=self.dpo();runs[0]['finetuning_config']['pref_beta']=.1
        with self.assertRaises(ValueError):module.choose_dpo(runs,evaluations)


if __name__=='__main__':unittest.main()
