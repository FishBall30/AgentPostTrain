"""Batched driver with an explicit queued backend double; never model evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from agentposttrain.completion_tasks import generate_tasks,canonical
from agentposttrain.completion_evidence import read_jsonl
from sample_completion import sample_tasks
from test_completion_dialogue import complete_with_test_policy


class LengthTokenizer:
    def apply_chat_template(self,messages,**kwargs):
        return canonical(messages)
    def __call__(self,text,**kwargs):
        return {'input_ids':list(text)}


class QueuedEngine:
    def __init__(self,tasks,*,truncated=False,fail=False):
        self.tokenizer=LengthTokenizer();self.max_context=100000;self.invocations=0
        self.truncated,self.fail=truncated,fail
        self.controls={canonical(t['visible']):complete_with_test_policy(t).record()['events'] for t in tasks}
    def generate(self,conversations,**kwargs):
        self.invocations+=1
        if self.fail: raise RuntimeError('deliberate fixture backend failure')
        result=[]
        for messages in conversations:
            key=messages[1]['content'];index=sum(m['role']=='assistant' for m in messages)
            raw=self.controls[key][index]['raw_response']
            result.append({'text':raw,'finish_reason':'length' if self.truncated else 'stop',
                'batch_seconds':0.,'input_tokens':len(canonical(messages)),'output_tokens':len(raw)})
        return result


class SamplingTests(unittest.TestCase):
    def tasks(self):
        all_tasks=generate_tasks(counts={'train':13,'validation':1,'test':1})
        return [all_tasks[0],all_tasks[8]]

    def test_different_episode_lengths_keep_separate_state_and_complete_records(self):
        tasks=self.tasks();before=deepcopy(tasks);engine=QueuedEngine(tasks)
        with tempfile.TemporaryDirectory() as tmp:
            rows,batches=sample_tasks(engine,tasks,Path(tmp),batch_size=2)
            self.assertTrue(all(r['evaluation']['success'] for r in rows))
            self.assertEqual(read_jsonl(Path(tmp)/'batch-00000.jsonl.gz'),rows)
            self.assertEqual(batches[0]['task_count'],2)
            self.assertEqual(batches[-1]['task_count'],1)
            self.assertEqual(tasks,before)

    def test_preflight_context_failure_has_no_backend_or_tool_execution(self):
        tasks=self.tasks();engine=QueuedEngine(tasks);engine.max_context=1
        with tempfile.TemporaryDirectory() as tmp:
            rows,batches=sample_tasks(engine,tasks,Path(tmp),batch_size=2)
            self.assertEqual(engine.invocations,0);self.assertFalse(batches)
            self.assertTrue(all(not r['evaluation']['success'] for r in rows))
            self.assertTrue(all(r['evaluation']['actual_tool_calls']==0 for r in rows))

    def test_valid_looking_truncated_json_is_retained_but_not_executed(self):
        tasks=self.tasks();engine=QueuedEngine(tasks,truncated=True)
        with tempfile.TemporaryDirectory() as tmp:
            rows,_=sample_tasks(engine,tasks,Path(tmp),batch_size=2)
            self.assertTrue(all(r['evaluation']['stop_reason']=='OUTPUT_TRUNCATED' for r in rows))
            self.assertTrue(all(r['events'][0]['raw_response'].startswith('{') for r in rows))
            self.assertTrue(all(r['evaluation']['actual_tool_calls']==0 for r in rows))

    def test_backend_exception_preserves_failed_batch_and_does_not_fake_completion(self):
        tasks=self.tasks();engine=QueuedEngine(tasks,fail=True)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError): sample_tasks(engine,tasks,Path(tmp),batch_size=2)
            rows=read_jsonl(Path(tmp)/'failed-batch-00000.jsonl.gz')
            self.assertEqual(len(rows),2)
            self.assertTrue(all(not r['events'] for r in rows))
            self.assertFalse((Path(tmp)/'batch-00000.jsonl.gz').exists())

    def test_finished_short_episode_is_refilled_before_long_episode_ends(self):
        all_tasks=generate_tasks(counts={'train':13,'validation':1,'test':1})
        tasks=[all_tasks[8],all_tasks[0],all_tasks[1]]
        engine=QueuedEngine(tasks)
        with tempfile.TemporaryDirectory() as tmp:
            rows,batches=sample_tasks(engine,tasks,Path(tmp),batch_size=2)
            first_new=next(i for i,b in enumerate(batches) if 2 in b['input_indices'])
            last_long=max(i for i,b in enumerate(batches) if 0 in b['input_indices'])
            self.assertLess(first_new,last_long)
            self.assertEqual([r['task_id'] for r in rows],[t['task_id'] for t in tasks])
            self.assertEqual(read_jsonl(Path(tmp)/'batch-00000.jsonl.gz'),rows[:2])
            self.assertEqual(read_jsonl(Path(tmp)/'batch-00002.jsonl.gz'),rows[2:])
            raw=[r for p in sorted(Path(tmp).glob('raw-model-batch-*.gz')) for r in read_jsonl(p)]
            self.assertEqual(len(raw),sum(len(r['events']) for r in rows))
            self.assertTrue(all('messages' in r and 'output' in r for r in raw))

    def test_later_backend_failure_keeps_earlier_raw_model_batch(self):
        class FailSecond(QueuedEngine):
            def generate(self,*args,**kwargs):
                self.fail=self.invocations==1
                return super().generate(*args,**kwargs)
        tasks=self.tasks();engine=FailSecond(tasks)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):sample_tasks(engine,tasks,Path(tmp),batch_size=2)
            raw=read_jsonl(Path(tmp)/'raw-model-batch-00000.jsonl.gz')
            failed=read_jsonl(Path(tmp)/'failed-batch-00001.jsonl.gz')
            self.assertEqual(len(raw),2)
            self.assertTrue(all(len(r['events'])==1 for r in failed))
            self.assertEqual([r['output']['text'] for r in raw],[r['events'][0]['raw_response'] for r in failed])

    def test_individual_terminal_survives_failure_before_earlier_cohort_closes(self):
        class FailThird(QueuedEngine):
            def generate(self,*args,**kwargs):
                self.fail=self.invocations==2
                return super().generate(*args,**kwargs)
        tasks=list(reversed(self.tasks()))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):sample_tasks(FailThird(tasks),tasks,Path(tmp),batch_size=2)
            terminal=read_jsonl(Path(tmp)/'terminal-00001.jsonl.gz')
            self.assertEqual(terminal[0]['task_id'],tasks[1]['task_id'])
            self.assertTrue(terminal[0]['evaluation']['success'])
            self.assertFalse((Path(tmp)/'batch-00000.jsonl.gz').exists())
            self.assertFalse((Path(tmp)/'terminal-00000.jsonl.gz').exists())


if __name__=='__main__': unittest.main()
