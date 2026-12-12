"""Actual CPU/process contracts. ScriptedEngine is not a model experiment."""
from copy import deepcopy
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
AGENT = next(parent for parent in Path(__file__).resolve().parents if (parent / "src/agentposttrain/commerce.py").is_file())
sys.path.insert(0, str(AGENT / "src"))
from agentposttrain import parallel_read_control as control


def fixture():
    return {"schema_version":1,"data_origin":"synthetic",
            "catalog":{"SKU-A":{"unit_price_cents":1000},"SKU-B":{"unit_price_cents":1500}},
            "inventory":{"SKU-A":10,"SKU-B":3},
            "orders":{"ORD-1":{"order_id":"ORD-1","sku":"SKU-A","quantity":2,"status":"paid","version":1},
                      "ORD-SECRET":{"order_id":"ORD-SECRET","sku":"SKU-B","quantity":1,"status":"shipped","version":1}}}


def plan():
    return {"kind":"parallel","calls":[{"tool":tool,"arguments":{"order_id":"ORD-1"}}for tool in control.READ_TOOLS]}


def task():
    return {"task_id":"parallel-original-1","split":"train","family":"order",
            "visible":{"instruction":"old single order instruction is replaced","slots":{"order_id":"ORD-1"}},
            "private":{"fixture":fixture(),"goal":{"private_canary":"PRIVATE-CANARY-NEVER-IN-PROMPT"}}}


def correct_facts():
    # Independent hand calculation: two units * 1000 cents, paid/unshipped.
    return {"order_id":"ORD-1","sku":"SKU-A","quantity":2,"status":"paid",
            "shipping_status":"not_shipped","tracking_id":None,"captured_cents":2000,
            "refunded_cents":0,"balance_cents":2000,"currency":"CNY"}


class ScriptedEngine:
    def __init__(self, first=None, final=None, finish="stop"):
        self.first = json.dumps(plan()) if first is None else first
        self.final = json.dumps({"kind":"final","facts":correct_facts()}) if final is None else final
        self.finish = finish
        self.seen = []

    def generate(self, conversations, *, temperature, max_new_tokens):
        self.seen.append(deepcopy(conversations))
        return [{"text":self.first if len(self.seen)==1 else self.final,
                 "finish_reason":self.finish,"input_tokens":1,"output_tokens":1,
                 "test_harness":"scripted callback; no neural inference"}]


def _unrelated_sleep():
    time.sleep(20)


def _timeout_worker(index, fixture_json, call, dependencies, barrier_timeout):
    if index == 0:
        return control._read_worker(index, fixture_json, call, dependencies, barrier_timeout)
    # Explicit timeout harness, not a production tool latency or model result.
    control._START_BARRIER.wait(timeout=barrier_timeout)
    time.sleep(20)
    raise RuntimeError("timeout harness should be killed before this point")


class ParallelReadTests(unittest.TestCase):
    def test_actual_three_processes_equal_snapshot_and_hand_oracle(self):
        original=fixture();before=deepcopy(original)
        result=control.ParallelReadExecutor(original,{"order_id":"ORD-1"}).execute(plan())
        self.assertEqual(result["status"],"completed",result)
        self.assertEqual(result["distinct_worker_pids"],3)
        self.assertNotIn(os.getpid(),result["spawned_pids"])
        self.assertTrue(result["all_workers_ready_before_first_call"])
        self.assertEqual(result["maximum_worker_interval_overlap"],3)
        self.assertIn(result["maximum_actual_tool_call_overlap"],(1,2,3))
        self.assertEqual(result["cleanup"]["pids_alive_after"],[])
        self.assertEqual(result["tool_calls_executed_confirmed"],3)
        self.assertEqual(result["tool_calls_unconfirmed"],0)
        self.assertEqual(control.expected_final_facts(result),correct_facts())
        self.assertEqual(original,before)
        for row in result["results"]:
            self.assertEqual(row["calls_used"],1)
            self.assertEqual(row["state_before_sha256"],row["state_after_sha256"])
            self.assertEqual(len(row["trace"]),1)
            self.assertEqual(row["trace"][0]["result"],row["response"])

    def test_reject_entire_bad_batch_before_pool_creation(self):
        variants=[]
        for index in range(3):
            p=plan();p["calls"][index]["tool"]="apply_cancel";variants.append(p)
            p=plan();p["calls"][index]["arguments"]["order_id"]="ORD-SECRET";variants.append(p)
            p=plan();p["calls"][index]["arguments"]["extra"]=1;variants.append(p)
        p=plan();p["calls"][2]=deepcopy(p["calls"][0]);variants.append(p)
        p=plan();p["calls"][2]["arguments"]={};variants.append(p)
        p=plan();p["calls"][2]["arguments"]["order_id"]=True;variants.append(p)
        p=plan();p["calls"][2]["arguments"][False]="ORD-1";variants.append(p)
        p=plan();p["calls"].pop();variants.append(p)
        for value in variants:
            with self.subTest(plan=value),patch.object(control,"ProcessPoolExecutor")as factory:
                result=control.ParallelReadExecutor(fixture(),{"order_id":"ORD-1"}).execute(value)
                self.assertEqual(result["status"],"rejected")
                self.assertEqual(result["tool_calls_executed_confirmed"],0)
                self.assertEqual(result["spawned_pids"],[])
                factory.assert_not_called()

    def test_budget_and_invalid_attempt_are_bounded(self):
        with patch.object(control,"ProcessPoolExecutor")as factory:
            result=control.ParallelReadExecutor(fixture(),{"order_id":"ORD-1"},max_calls=2).execute(plan())
            self.assertEqual(result["rejection_code"],"BATCH_CALL_BUDGET")
            executor=control.ParallelReadExecutor(fixture(),{"order_id":"ORD-1"})
            self.assertEqual(executor.execute({})["status"],"rejected")
            self.assertEqual(executor.execute(plan())["rejection_code"],"BATCH_ATTEMPT_LIMIT")
            factory.assert_not_called()

    def test_snapshot_is_frozen_against_later_caller_mutation(self):
        seed=fixture();executor=control.ParallelReadExecutor(seed,{"order_id":"ORD-1"})
        seed["orders"]["ORD-1"]["quantity"]=9
        result=executor.execute(plan())
        self.assertEqual(control.expected_final_facts(result)["balance_cents"],2000)
        self.assertEqual(seed["orders"]["ORD-1"]["quantity"],9)

    def test_changed_source_rejected_before_dispatch(self):
        executor=control.ParallelReadExecutor(fixture(),{"order_id":"ORD-1"})
        with patch.object(control,"dependency_hashes",return_value={}),patch.object(control,"ProcessPoolExecutor")as factory:
            result=executor.execute(plan())
            self.assertEqual(result["rejection_code"],"DEPENDENCY_CHANGED")
            factory.assert_not_called()

    def test_timeout_retains_completed_response_and_owns_cleanup(self):
        context=mp.get_context("spawn");unrelated=context.Process(target=_unrelated_sleep);unrelated.start()
        try:
            with patch.object(control,"_read_worker",_timeout_worker):
                result=control.ParallelReadExecutor(fixture(),{"order_id":"ORD-1"},timeout_seconds=3).execute(plan())
            self.assertEqual(result["failure_code"],"BATCH_TIMEOUT",result)
            self.assertFalse(result["serial_fallback"])
            self.assertEqual(result["cleanup"]["pids_alive_after"],[])
            self.assertTrue(unrelated.is_alive())
            self.assertEqual(result["tool_calls_executed_confirmed"],1,result)
            self.assertEqual(result["tool_calls_unconfirmed"],2,result)
            first=next(row for row in result["results"]if row["index"]==0)
            self.assertEqual(first["response"]["data"]["quantity"],2)
            self.assertIsNone(result["business_state_unchanged"])
        finally:
            unrelated.terminate();unrelated.join(3)

    def test_scripted_engine_contract_is_grounded_without_private_prompt(self):
        source=task();engine=ScriptedEngine();result=control.run_parallel_episode(source,engine)
        self.assertTrue(result["final_grounded"],result)
        self.assertEqual(result["engine_class"],"ScriptedEngine")
        self.assertEqual(len(result["model_calls"]),2)
        self.assertTrue(result["source_task_unchanged"])
        self.assertNotIn("PRIVATE-CANARY",json.dumps(engine.seen))
        self.assertNotIn("ORD-SECRET",json.dumps(engine.seen))
        self.assertNotIn("old single order instruction",json.dumps(engine.seen))
        observed=json.loads(engine.seen[1][0][-1]["content"])["observations"]
        self.assertEqual([v["response"]for v in observed],[r["response"]for r in result["batch"]["results"]])
        self.assertEqual(result["final"]["facts"],correct_facts())

    def test_wrong_final_bool_number_and_extra_field_are_not_grounded(self):
        variants=[]
        f=correct_facts();f["balance_cents"]=999;variants.append(f)
        f=correct_facts();f["refunded_cents"]=False;variants.append(f)
        f=correct_facts();f["sku"]="OTHER";variants.append(f)
        for facts in variants:
            with self.subTest(facts=facts):
                result=control.run_parallel_episode(task(),ScriptedEngine(final=json.dumps({"kind":"final","facts":facts})))
                self.assertFalse(result["final_grounded"])
                self.assertEqual(result["failure_code"],"UNGROUNDED_FINAL_FACTS")
                self.assertEqual(len(result["model_calls"]),2)

    def test_bad_plan_json_and_length_do_not_execute(self):
        bad=['```json\n'+json.dumps(plan())+'\n```','{"kind":"parallel","kind":"parallel","calls":[]}','{"kind":"parallel","calls":NaN}']
        for text in bad:
            with self.subTest(text=text),patch.object(control,"ProcessPoolExecutor")as factory:
                result=control.run_parallel_episode(task(),ScriptedEngine(first=text))
                self.assertFalse(result["final_grounded"])
                self.assertIsNone(result["batch"])
                self.assertEqual(result["model_calls"][0]["raw_engine_response"][0]["text"],text)
                factory.assert_not_called()
        result=control.run_parallel_episode(task(),ScriptedEngine(finish="length"))
        self.assertEqual(result["failure_code"],"MODEL_NOT_STOPPED")

    def test_test_split_and_bad_resources_are_refused(self):
        source=task();source["split"]="test"
        with self.assertRaisesRegex(control.ParallelControlError,"TRAIN_VALIDATION_ORDER_ONLY"):
            control.run_parallel_episode(source,ScriptedEngine())
        for seconds in (True,float('nan'),-1,121):
            with self.subTest(seconds=seconds),self.assertRaises(control.ParallelControlError):
                control.ParallelReadExecutor(fixture(),{"order_id":"ORD-1"},timeout_seconds=seconds)

    def test_engine_exception_does_not_store_secret_exception_message(self):
        class BrokenEngine:
            def generate(self,*args,**kwargs):
                raise RuntimeError("PRIVATE-ERROR-CREDENTIAL-CANARY")
        result=control.run_parallel_episode(task(),BrokenEngine())
        self.assertEqual(result["failure_code"],"ENGINE_FAILURE")
        self.assertNotIn("PRIVATE-ERROR-CREDENTIAL-CANARY",json.dumps(result))


if __name__=='__main__':
    unittest.main(verbosity=2)
