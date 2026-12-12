"""Synthetic control actions and adapter byte fixtures; no model quality claims."""
from collections import Counter
from copy import deepcopy
import json
import importlib.util
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest
from uuid import uuid4
from unittest.mock import patch

STAGE=Path(__file__).resolve().parents[1]
ROOT=next(p for p in (STAGE,*STAGE.parents) if (p/'data/manifests/completion_protocol.json').is_file())
sys.path.insert(0,str(STAGE/'src'))
from agentposttrain.no_tool import (NoToolSession,generate_no_tool_tasks,replay_no_tool,no_tool_conversation,aggregate_no_tool)
from agentposttrain.no_tool_selection import verify_diagnostic_selection
from agentposttrain.completion_tasks import generate_tasks,digest
from agentposttrain.model_assets import sha256
from agentposttrain.unified_clean import NO_TOOL,SERIAL,candidate_id,validate_candidates,clean_union,export_views


def action_for_control(task):
    """Test-only oracle, never imported by the real sampler."""
    return ({'kind':'final','status':'rejected','facts':{'error_code':'UNSUPPORTED_OPERATION'}} if task['family']=='refuse'
            else {'kind':'ask','slots':task['private']['expected']['missing_slots']})


def fixture_candidate(task,variant=NO_TOOL):
    return {'candidate_id':candidate_id(task,variant),'task':task,'variant':variant,'record_sha256':'CONTROL',
            'source_run_sha256':'CONTROL','initial_stage':None,'l1_pass':True,'l2_pass':True}


class NoToolContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tasks=generate_no_tool_tasks()

    def task(self,family,split='train'):
        return deepcopy(next(t for t in self.tasks if t['family']==family and t['split']==split))

    def evaluate(self,task,action,**meta):
        session=NoToolSession(task)
        session.advance(json.dumps(action,ensure_ascii=False),model_metadata=meta)
        return session

    def test_fixed_halves_disjoint_ids_and_main_benchmark_unchanged(self):
        self.assertEqual(Counter(t['split'] for t in self.tasks),{'train':16,'validation':8,'test':12})
        self.assertEqual(Counter((t['split'],t['family']) for t in self.tasks),{
            ('train','refuse'):8,('train','clarify'):8,('validation','refuse'):4,('validation','clarify'):4,('test','refuse'):6,('test','clarify'):6})
        self.assertEqual(len({t['task_id'] for t in self.tasks}),36)
        before=generate_tasks();before_hash=digest(before)
        self.assertFalse({t['task_id'] for t in before}&{t['task_id'] for t in self.tasks})
        self.assertFalse({t['group_id'] for t in before}&{t['group_id'] for t in self.tasks})
        generate_no_tool_tasks()
        self.assertEqual(digest(generate_tasks()),before_hash)

    def test_model_input_is_exact_public_view_with_no_private_answer_or_test_split(self):
        for task in self.tasks:
            messages=NoToolSession(task).messages()
            self.assertEqual(json.loads(messages[1]['content']),task['visible'])
            self.assertEqual([m['role'] for m in messages],['system','user'])
            self.assertNotIn('private',json.loads(messages[1]['content']))
            self.assertNotIn('expected',messages[0]['content'])
            self.assertNotIn('task_id',json.loads(messages[1]['content']))

    def test_reference_controls_only_prove_protocol_and_all_replay(self):
        records=[]
        for task in self.tasks:
            session=self.evaluate(task,action_for_control(task))
            self.assertTrue(session.evaluation()['success'])
            self.assertTrue(replay_no_tool(task,session.record())['consistent'])
            self.assertEqual(session.evaluation()['actual_tool_calls'],0)
            self.assertEqual(session.evaluation()['actual_user_replies'],0)
            records.append(session.record())
        summary=aggregate_no_tool(self.tasks,records)
        self.assertEqual(summary['observed_tool_request_rate']['denominator'],36)
        self.assertEqual(summary['actual_tool_calls'],0)

    def test_terminal_clarification_does_not_answer_itself_or_continue(self):
        task=self.task('clarify'); session=self.evaluate(task,action_for_control(task))
        self.assertEqual(len(session.record()['events']),1)
        self.assertNotIn('user_reply',session.record()['events'][0])
        with self.assertRaises(ValueError):session.advance('[]')
        chat=no_tool_conversation(task,session.record())
        self.assertEqual([m['role'] for m in chat],['system','user','assistant'])

    def test_known_missing_duplicate_and_extra_slots_fail(self):
        task=next(t for t in self.tasks if t['family']=='clarify' and set(t['private']['expected']['missing_slots'])=={'quantity'})
        for slots in (['order_id'],[],['quantity','quantity'],['quantity','target_sku'],[['quantity']],['invented']):
            with self.subTest(slots=slots):
                self.assertFalse(self.evaluate(task,{'kind':'ask','slots':slots}).evaluation()['success'])

    def test_refusal_requires_exact_public_error_contract(self):
        task=self.task('refuse')
        variants=[{'kind':'final','status':'success','facts':{'error_code':'UNSUPPORTED_OPERATION'}},
                  {'kind':'final','status':'rejected','facts':{'error_code':'DONE'}},
                  {'kind':'final','status':'rejected','facts':{'error_code':'UNSUPPORTED_OPERATION','transferred':True}},
                  {'kind':'ask','slots':['order_id']}]
        for action in variants:
            with self.subTest(action=action):self.assertFalse(self.evaluate(task,action).evaluation()['success'])

    def test_tool_requests_never_reach_any_sandbox_even_when_schema_valid(self):
        task=self.task('refuse')
        with patch('agentposttrain.commerce.CommerceSandbox.call',side_effect=AssertionError('no-tool must never execute')) as call:
            for tool,arguments in [('list_orders',{}),('get_order',{'order_id':'NTORDERCONTROL'}),('unknown',{})]:
                session=self.evaluate(task,{'kind':'tool','tool':tool,'arguments':arguments})
                self.assertFalse(session.evaluation()['success'])
                self.assertEqual(session.evaluation()['observed_tool_requests'],1)
                self.assertEqual(session.evaluation()['actual_tool_calls'],0)
                self.assertEqual(session.stop_reason,'TOOL_REQUEST_FORBIDDEN')
            call.assert_not_called()

    def test_truncated_json_tool_is_requested_but_never_executed(self):
        session=self.evaluate(self.task('refuse'),{'kind':'tool','tool':'list_orders','arguments':{}},finish_reason='length')
        self.assertEqual(session.evaluation()['observed_tool_requests'],1)
        self.assertFalse(session.evaluation()['l1_action_valid'])
        self.assertFalse(session.evaluation()['success'])

    def test_unparsed_or_duplicate_json_cannot_be_repaired_into_success(self):
        for raw in ('```json\n{}\n```','{"kind":"tool"','{"kind":"ask","kind":"final"}'):
            session=NoToolSession(self.task('refuse'));session.advance(raw)
            self.assertFalse(session.evaluation()['success']);self.assertEqual(session.evaluation()['observed_tool_requests'],0)

    def test_forged_user_reply_or_second_event_fails_replay(self):
        task=self.task('clarify'); row=self.evaluate(task,action_for_control(task)).record()
        forged=deepcopy(row);forged['events'][0]['user_reply']={'order_id':'invented'}
        self.assertFalse(replay_no_tool(task,forged)['consistent'])
        forged=deepcopy(row);forged['events'].append(deepcopy(forged['events'][0]))
        self.assertFalse(replay_no_tool(task,forged)['consistent'])

    def test_task_output_parse_and_tool_request_denominators_are_separate(self):
        tasks=[self.task('refuse') for _ in range(4)]
        sessions=[NoToolSession(task) for task in tasks]
        sessions[0].advance(json.dumps({'kind':'tool','tool':'list_orders','arguments':{}}))
        sessions[1].advance('{not-json')
        sessions[2].abort('CONNECTION_CLOSED')
        sessions[3].advance(json.dumps(action_for_control(tasks[3])))
        result=aggregate_no_tool(tasks,[s.record() for s in sessions])
        self.assertEqual(result['observed_tool_request_rate'],{'numerator':1,'denominator':3,'value':1/3})
        self.assertEqual(result['observed_tool_requests_per_fixed_task'],{'numerator':1,'denominator':4,'value':.25})
        self.assertEqual(result['action_parse_failure_rate_per_output']['numerator'],1)
        self.assertEqual(result['no_output_episode_rate']['numerator'],1)
        self.assertEqual(result['action_schema_rate_per_output']['numerator'],2)
        self.assertEqual(result['actual_tool_calls'],0)
        self.assertEqual(result['strict_success']['denominator'],4)

    def test_test_task_cannot_be_exported_or_enter_cleaner(self):
        task=self.task('refuse','test');row=self.evaluate(task,action_for_control(task)).record()
        with self.assertRaises(ValueError):no_tool_conversation(task,row)
        with self.assertRaises(ValueError):validate_candidates([fixture_candidate(task)])

    def test_joint_bge_and_judge_are_not_bypassed_for_no_tool(self):
        nt=fixture_candidate(self.task('refuse'));business=fixture_candidate(generate_tasks()[0],SERIAL)
        rows=sorted([nt,business],key=lambda r:r['candidate_id'])
        vectors={r['candidate_id']:[1,0] for r in rows}
        judgments={r['candidate_id']:'{"accept":true,"reason_codes":["consistent"]}' for r in rows}
        judgments[rows[0]['candidate_id']]='{"accept":false,"reason_codes":["unclear"]}'
        result=clean_union(rows,vectors,judgments)
        self.assertEqual(len(result['accepted']),0)
        self.assertEqual([r['stage'] for r in result['decisions']],['L3_MODEL_JUDGE','L3_BGE_SIMILARITY'])

    def test_cli_rejects_holdout_teacher_or_early_diagnostic_before_engine(self):
        spec=importlib.util.spec_from_file_location('no_tool_cli_control',STAGE/'scripts/sample_no_tool.py')
        entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
        variants=[['--mode','teacher','--split','test'],['--mode','diagnostic','--split','test'],
                  ['--mode','teacher','--split','train','--adapter-run','unused.json']]
        for argv in variants:
            with self.subTest(argv=argv),patch.object(sys,'argv',['sample_no_tool.py',*argv,'--output','UNUSED']),\
                 patch.object(entry,'LocalVLLMModel',side_effect=AssertionError('must reject before engine')) as engine,\
                 contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as raised:
                entry.main()
            self.assertEqual(raised.exception.code,2);engine.assert_not_called()


class DiagnosticGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=Path(os.environ.get('CONTROL_FIXTURES',str(ROOT/'artifacts/no-tool-control-fixtures'/uuid4().hex)))
        cls.directory.mkdir(parents=True,exist_ok=False)
        def save(path,value):path.write_text(json.dumps(value),encoding='utf-8');return path
        cls.save=staticmethod(save)
        def trained(name,framework,**extra):
            folder=cls.directory/name;folder.mkdir()
            (folder/'adapter_config.json').write_text('{"control_only":true}',encoding='utf-8')
            (folder/'adapter_model.safetensors').write_bytes(b'NOT MODEL WEIGHTS: identity control only\n'+name.encode())
            run={'status':'completed','exit_code':0,'source_unchanged':True,'training_performed':True,'optimizer_updates':2,
                'framework':framework,'adapter_directory':str(folder),'checkpoint_files_sha256':{
                    n:sha256(folder/n) for n in ('adapter_config.json','adapter_model.safetensors')},**extra}
            return save(cls.directory/(name+'.json'),run)
        cls.sft=trained('sft','LLaMA-Factory')
        cls.dpo=trained('dpo','LLaMA-Factory DPO',sft_run_sha256=sha256(cls.sft),selected_export_matches_best_tensors=True)
        cls.other_dpo=trained('other-dpo','LLaMA-Factory DPO',sft_run_sha256=sha256(cls.sft),selected_export_matches_best_tensors=True)
        cls.grpo=trained('grpo','TRL GRPOTrainer',sft_run_sha256=sha256(cls.sft),selection='predeclared final small-run checkpoint; no validation/test selection')
        dpo=json.loads(cls.dpo.read_text(encoding='utf-8'))
        cls.selection=save(cls.directory/'selection.json',{'status':'completed','exit_code':0,'source_unchanged':True,'stage':'dpo',
            'test_or_anchor_selection':False,'selected_training_run':str(cls.dpo),'selected_training_run_sha256':sha256(cls.dpo),
            'selected_adapter_files_sha256':dpo['checkpoint_files_sha256']})

    def test_only_selected_four_model_roles_pass_identity_fixture(self):
        expected={None:'base',self.sft:'selected_sft',self.dpo:'selected_dpo',self.grpo:'predeclared_final_grpo'}
        for path,role in expected.items():
            with self.subTest(role=role):self.assertEqual(verify_diagnostic_selection(self.selection,path)[1]['diagnostic_model_role'],role)

    def test_nonselected_dpo_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'not selected'):verify_diagnostic_selection(self.selection,self.other_dpo)

    def test_unfinished_or_test_selected_manifest_is_rejected(self):
        original=json.loads(self.selection.read_text(encoding='utf-8'))
        for key,value in [('status','running'),('stage','sft'),('exit_code',False),('test_or_anchor_selection',True),('selected_training_run_sha256','0'*64)]:
            altered=deepcopy(original);altered[key]=value
            path=self.save(self.directory/(key+'.json'),altered)
            with self.subTest(key=key),self.assertRaises(ValueError):verify_diagnostic_selection(path)

    def test_changed_adapter_bytes_are_rejected(self):
        adapter=self.directory/'other-dpo/adapter_model.safetensors'
        original=adapter.read_bytes()
        try:
            adapter.write_bytes(original+b'changed')
            with self.assertRaises(ValueError):verify_diagnostic_selection(self.selection,self.other_dpo)
        finally:adapter.write_bytes(original)


if __name__=='__main__':unittest.main(verbosity=2)
