"""Structural-denominator checks independent of task outcome or model claims."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from agentposttrain.completion_tasks import generate_tasks,canonical
from agentposttrain.completion_evidence import aggregate,action_structure_valid
from agentposttrain.dialogue import DialogueSession


class CompletionMetricsTests(unittest.TestCase):
    def test_invalid_kind_is_counted_in_all_action_denominator(self):
        task=generate_tasks(counts={'train':1,'validation':1,'test':1})[0]
        session=DialogueSession(task);session.advance('{"kind":"get_order","tool":"get_order","arguments":{}}')
        report=aggregate([session.record()])
        self.assertEqual(report['action_schema_rate']['numerator'],0)
        self.assertEqual(report['action_schema_rate']['denominator'],1)
        self.assertIsNone(report['tool_schema_rate']['value'])
        self.assertEqual(report['strict_pass_at_1']['denominator'],1)

    def test_grounding_failure_does_not_relabel_valid_shape_as_invalid(self):
        task=generate_tasks(counts={'train':1,'validation':1,'test':1})[0]
        session=DialogueSession(task);session.advance(canonical({'kind':'tool','tool':'get_order','arguments':{'order_id':'MADE-UP'}}))
        report=aggregate([session.record()])
        self.assertEqual(report['action_schema_rate']['value'],1.)
        self.assertEqual(report['unfounded_argument_rate']['value'],1.)
        self.assertEqual(report['actual_tool_calls'],0)
        self.assertFalse(session.evaluation()['success'])

    def test_missing_output_denominator_is_unknown_and_malformed_shapes_reject(self):
        task=generate_tasks(counts={'train':1,'validation':1,'test':1})[0];session=DialogueSession(task)
        session.abort('CONTEXT_LIMIT')
        self.assertIsNone(aggregate([session.record()])['action_schema_rate']['value'])
        for raw in ('not json','{"kind":"ask","slots":[]}','{"kind":"final","status":"success","facts":{}}'):
            self.assertFalse(action_structure_valid({'raw_response':raw},session.tools))


if __name__=='__main__':unittest.main()
