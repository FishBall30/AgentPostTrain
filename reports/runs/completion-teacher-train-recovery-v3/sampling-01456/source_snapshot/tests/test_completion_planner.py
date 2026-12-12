"""Hand-authored planner/engine controls; not model-generated success metrics."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests')]
from agentposttrain.completion_planner import validate_plan,run_planned_episode,replay_planned,CompletionToolRetriever
from agentposttrain.completion_tasks import generate_tasks,canonical
from test_completion_dialogue import complete_with_test_policy


def make_plan(names):
    return {'kind':'plan','steps':[{'id':f's{i}','tool':name,'depends_on':[f's{i-1}'] if i else []} for i,name in enumerate(names)]}


class ControlledEngine:
    def __init__(self,task,initial_plan=None):
        self.events=complete_with_test_policy(task).record()['events'];self.index=0
        self.initial_plan=initial_plan;self.plans=0;self.inputs=[]
    def generate(self,messages,**kwargs):
        request=messages[0];self.inputs.append(deepcopy(request))
        last=json.loads(request[-1]['content'])
        if last.get('phase')=='plan':
            if self.plans==0 and self.initial_plan is not None:action=self.initial_plan
            else:
                names=[e['action']['tool'] for e in self.events[self.index:] if e.get('tool_response',{}).get('ok') is True]
                action=make_plan(names)
            self.plans+=1;raw=canonical(action)
        else:
            raw=self.events[self.index]['raw_response'];self.index+=1
        return [{'text':raw,'finish_reason':'stop','input_tokens':1,'output_tokens':1,'scope':'explicit scripted engine fixture'}]


class PlannerTests(unittest.TestCase):
    def tasks(self):return generate_tasks(counts={'train':13,'validation':13,'test':1})
    def family(self,name):return next(t for t in self.tasks() if t['family']==name and t['split']=='train')

    def test_dag_rejects_cycle_unknown_dependencies_duplicate_and_unoffered_tools(self):
        base=make_plan(['get_order','get_policy'])
        self.assertEqual(len(validate_plan(canonical(base),{'get_order','get_policy'})),2)
        variants=[]
        value=deepcopy(base);value['steps'][0]['depends_on']=['s1'];variants.append(value)
        value=deepcopy(base);value['steps'][1]['depends_on']=['missing'];variants.append(value)
        value=deepcopy(base);value['steps'][1]['id']='s0';variants.append(value)
        value=deepcopy(base);value['steps'][1]['tool']='outside';variants.append(value)
        for value in variants:
            with self.subTest(value=value),self.assertRaises(ValueError):validate_plan(canonical(value),{'get_order','get_policy'})

    def test_real_sandbox_plan_executes_and_replay_rejects_changed_model_prompt(self):
        task=self.family('change_confirm');before=deepcopy(task)
        result=run_planned_episode(task,ControlledEngine(task))
        self.assertTrue(result['evaluation']['success']);self.assertTrue(result['plan_execution_complete'])
        self.assertTrue(replay_planned(task,result)['consistent']);self.assertEqual(task,before)
        forged=deepcopy(result);forged['model_calls'][0]['messages'][1]['content']='changed input'
        self.assertFalse(replay_planned(task,forged)['consistent'])

    def test_dependency_violation_never_executes_unauthorized_first_tool(self):
        task=self.family('change_confirm');engine=ControlledEngine(task,make_plan(['get_change','get_order']))
        result=run_planned_episode(task,engine)
        self.assertEqual(result['actual_tool_calls'],0)
        self.assertEqual(result['stop_reason'],'PLAN_DEPENDENCY_VIOLATION')
        self.assertEqual(result['stop_reason_source'],'controller_guard')
        self.assertFalse(result['evaluation']['success'])

    def test_actual_user_change_cancels_pending_plan_and_replans_before_new_operation(self):
        task=self.family('intent_switch')
        self.assertEqual(task['private']['user_update']['message']['slots'],{})
        self.assertIn('刚刚查询的那一笔',task['private']['user_update']['message']['instruction'])
        engine=ControlledEngine(task,make_plan(['get_order','quote_change','apply_change','get_change']))
        result=run_planned_episode(task,engine)
        self.assertTrue(result['evaluation']['success']);self.assertEqual(result['plan_revisions'],1)
        self.assertEqual(result['plans'][1]['reason'],'user_intent_changed')
        self.assertEqual(result['plans'][1]['superseded_remaining_ids'],['s1','s2','s3'])
        self.assertFalse(any(e.get('action',{}).get('tool')=='apply_change' for e in result['dialogue']['events']))
        self.assertTrue(replay_planned(task,result)['consistent'])

    def test_fault_retry_keeps_step_incomplete_and_summary_is_actually_sent(self):
        task=self.family('recovery');result=run_planned_episode(task,ControlledEngine(task),memory_mode='summary')
        self.assertTrue(result['evaluation']['success'])
        self.assertGreater(result['actual_calls_with_extractive_summary'],0)
        failed=[e for e in result['dialogue']['events'] if e.get('tool_response',{}).get('ok') is False]
        self.assertTrue(failed)
        self.assertEqual(len(result['completed_step_ids']),len(result['plans'][0]['steps']))

    def test_catalog_has_fifteen_real_tools_and_does_not_replenish_discovery_hits(self):
        class Encoder:
            def encode(self,texts,query=False):
                return [[1.,0.] if 'get_payment' in text else [0.,1.] for text in texts]
        retriever=CompletionToolRetriever(Encoder())
        self.assertEqual(len(retriever.entries),54)
        self.assertEqual(sum(e['executable'] for e in retriever.entries),15)
        result=retriever.retrieve('get_payment',1)
        self.assertEqual([x['function']['name'] for x in result],['get_payment'])
        self.assertEqual(len(retriever.calls[-1]['ranked']),1)

    def test_test_split_is_not_used_for_framework_development(self):
        task=next(t for t in self.tasks() if t['split']=='test')
        with self.assertRaises(ValueError):run_planned_episode(task,object())

    def test_discovery_only_hit_keeps_empty_tools_and_replays_actual_input(self):
        class Encoder:
            def encode(self,texts,query=False):
                return [[1.,0.] if query or 'flight_schedule' in text else [0.,1.] for text in texts]
        task=self.family('order');retriever=CompletionToolRetriever(Encoder())
        result=run_planned_episode(task,ControlledEngine(task),planner=False,retriever=retriever,top_k=1)
        self.assertEqual(result['retrieval_calls'][0]['selected_executable'],[])
        self.assertEqual(result['dialogue']['tools'],[])
        self.assertEqual(result['actual_tool_calls'],0)
        self.assertFalse(result['evaluation']['success'])
        self.assertTrue(replay_planned(task,result)['consistent'])
        forged=deepcopy(result);forged['retrieval_calls'][0]['query']='changed retrieval input'
        with self.assertRaises(ValueError):replay_planned(task,forged)

    def test_selected_actual_schema_replay_rejects_forged_ranking(self):
        class Encoder:
            def encode(self,texts,query=False):
                return [[1.,0.] if query or 'get_order' in text else [0.,1.] for text in texts]
        task=self.family('order');retriever=CompletionToolRetriever(Encoder())
        result=run_planned_episode(task,ControlledEngine(task),retriever=retriever,top_k=1)
        self.assertTrue(result['evaluation']['success'])
        self.assertTrue(replay_planned(task,result)['consistent'])
        forged=deepcopy(result);forged['retrieval_calls'][0]['selected_executable']=[]
        with self.assertRaises(ValueError):replay_planned(task,forged)


if __name__=='__main__':unittest.main()
