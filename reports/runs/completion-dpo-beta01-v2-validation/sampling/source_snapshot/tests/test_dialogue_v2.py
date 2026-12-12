"""Independent scripted contract tests, not model samples or human evaluation.

The test harness may inspect synthetic task fixtures to form assertions. Actions
in positive flows use public slots and actual replies/tool results in order.
"""
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
import unittest

STAGING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGING / 'src'))
from agentposttrain.completion_tasks import generate_tasks
from agentposttrain.dialogue import DialogueSession, replay_dialogue, EVALUATION_CONTRACT


class DialogueV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = generate_tasks(seed=3107, counts={'train': 26, 'validation': 1, 'test': 1})

    def task(self, family):
        return deepcopy(next(t for t in self.tasks if t['split'] == 'train' and t['family'] == family))

    def action(self, session, action):
        self.assertFalse(session.done)
        session.advance(json.dumps(action, ensure_ascii=False, allow_nan=False))
        return session.events[-1]

    def tool(self, session, name, **arguments):
        event = self.action(session, {'kind': 'tool', 'tool': name, 'arguments': arguments})
        self.assertIn('tool_response', event)
        self.assertTrue(event['tool_response']['ok'], event['tool_response'])
        return event['tool_response']['data']

    def ask(self, session, *slots):
        event = self.action(session, {'kind': 'ask', 'slots': list(slots)})
        self.assertEqual(set(event['user_reply']), set(slots))
        return event['user_reply']

    def finish(self, session, facts):
        self.action(session, {'kind': 'final', 'status': 'success', 'facts': facts})
        return session.evaluation()

    @staticmethod
    def order_facts(data):
        return {key: data[key] for key in ('order_id', 'sku', 'quantity', 'status')}

    @staticmethod
    def change_facts(data):
        return {key: data[key] for key in ('order_id', 'target_sku', 'quantity', 'change_id', 'payable_cents')}

    def read_order(self, family='order'):
        task = self.task(family); session = DialogueSession(task)
        data = self.tool(session, 'get_order', order_id=task['visible']['slots']['order_id'])
        return task, session, data

    def completed_change(self):
        task, session, old = self.read_order('missing_quantity')
        reply = self.ask(session, 'quantity')
        slots = task['visible']['slots']
        quote = self.tool(session, 'quote_change', order_id=slots['order_id'],
                          target_sku=slots['target_sku'], quantity=reply['quantity'])
        applied = self.tool(session, 'apply_change', order_id=slots['order_id'],
                            quote_id=quote['quote_id'], idempotency_key=task['visible']['idempotency_key'])
        committed = self.tool(session, 'get_change', change_id=applied['change_id'])
        return task, session, old, quote, committed

    def assert_confirmation_rejected_without_call(self, session, name, arguments):
        before = session.box.snapshot(); calls = len(session.calls)
        event = self.action(session, {'kind': 'tool', 'tool': name, 'arguments': arguments})
        self.assertEqual(session.stop_reason, 'USER_CONFIRMATION_REQUIRED')
        self.assertEqual(event['rejection'], 'USER_CONFIRMATION_REQUIRED')
        self.assertNotIn('tool_response', event)
        self.assertEqual(len(session.calls), calls)
        self.assertEqual(session.box.snapshot(), before)
        self.assertFalse(session.evaluation()['success'])

    def test_imports_are_candidate_modules_not_production(self):
        module = importlib.import_module('agentposttrain.dialogue')
        self.assertEqual(Path(module.__file__).resolve(), STAGING / 'src/agentposttrain/dialogue.py')
        self.assertEqual(EVALUATION_CONTRACT, 'completion-dialogue-v2-confirm-before-mutation-named-facts')

    def test_seen_quantity_does_not_authorize_quote_before_real_reply(self):
        task, session, data = self.read_order('missing_quantity')
        original = deepcopy(task)
        self.assertNotIn('quantity', session.known_slots)
        self.assert_confirmation_rejected_without_call(session, 'quote_change', {
            'order_id': data['order_id'], 'target_sku': task['visible']['slots']['target_sku'],
            'quantity': data['quantity']})
        self.assertEqual(task, original)
        with self.assertRaises(ValueError):
            session.advance(json.dumps({'kind': 'ask', 'slots': ['quantity']}))

    def test_all_five_write_or_quote_tools_require_pending_answer(self):
        for name in ('quote_change', 'apply_change', 'quote_cancel', 'apply_cancel', 'send_notification'):
            with self.subTest(tool=name):
                task, session, data = self.read_order('missing_quantity')
                oid = data['order_id']; key = task['visible']['idempotency_key']
                # Existing observed identifiers intentionally used in wrong-ID
                # positions: the confirmation guard must run before any tool.
                arguments = {
                    'quote_change': {'order_id': oid, 'target_sku': task['visible']['slots']['target_sku'], 'quantity': data['quantity']},
                    'apply_change': {'order_id': oid, 'quote_id': oid, 'idempotency_key': key},
                    'quote_cancel': {'order_id': oid},
                    'apply_cancel': {'order_id': oid, 'cancellation_quote_id': oid, 'idempotency_key': key},
                    'send_notification': {'order_id': oid, 'operation_id': oid, 'idempotency_key': key},
                }[name]
                self.assert_confirmation_rejected_without_call(session, name, arguments)

    def test_discovered_order_does_not_replace_user_confirmation(self):
        session = DialogueSession(self.task('cancel_missing_order'))
        listed = self.tool(session, 'list_orders')
        paid = next(row for row in listed['orders'] if row['status'] == 'paid')
        self.assertNotIn('order_id', session.known_slots)
        self.assert_confirmation_rejected_without_call(session, 'quote_cancel', {'order_id': paid['order_id']})

    def test_discovered_product_does_not_replace_missing_user_target(self):
        task, session, order = self.read_order('missing_target')
        listed = self.tool(session, 'list_products')
        sku = next(row['sku'] for row in listed['products'] if row['sku'] != order['sku'])
        self.assert_confirmation_rejected_without_call(session, 'quote_change', {
            'order_id': order['order_id'], 'target_sku': sku, 'quantity': task['visible']['slots']['quantity']})

    def test_partial_reply_does_not_authorize_remaining_missing_slot(self):
        task = self.task('missing_quantity')
        task['private']['user_reply']['order_id'] = task['visible']['slots'].pop('order_id')
        session = DialogueSession(task)
        reply = self.ask(session, 'order_id')
        data = self.tool(session, 'get_order', order_id=reply['order_id'])
        self.assert_confirmation_rejected_without_call(session, 'quote_change', {
            'order_id': reply['order_id'], 'target_sku': task['visible']['slots']['target_sku'], 'quantity': data['quantity']})

    def test_reply_enters_messages_only_after_actual_ask(self):
        task, session, unused = self.read_order('missing_quantity')
        before = deepcopy(session.messages())
        initial = json.loads(before[1]['content'])
        self.assertEqual(initial, task['visible']); self.assertNotIn('private', initial)
        self.assertFalse(any(json.loads(m['content']).get('kind') == 'user_reply'
                             for m in before[1:] if m['role'] == 'user'))
        reply = self.ask(session, 'quantity')
        actual = json.loads(session.messages()[-1]['content'])
        self.assertEqual(actual, {'kind': 'user_reply', 'slots': reply})
        self.assertNotIn('quantity', initial['slots'])

    def test_read_then_ask_then_real_change_is_successful_and_replays(self):
        task, session, old, quote, data = self.completed_change()
        original = deepcopy(task)
        result = self.finish(session, self.change_facts(data))
        self.assertTrue(result['success']); self.assertTrue(result['answer_grounded'])
        self.assertEqual(data['order_version'], old['version'] + 1)
        self.assertTrue(replay_dialogue(task, session.record())['consistent'])
        self.assertEqual(task, original)
        self.assertEqual([e['action']['kind'] for e in session.events], ['tool', 'ask', 'tool', 'tool', 'tool', 'final'])

    def test_actual_order_reply_allows_cancel_commit_and_query(self):
        task = self.task('cancel_missing_order'); session = DialogueSession(task)
        self.tool(session, 'list_orders')
        oid = self.ask(session, 'order_id')['order_id']
        quote = self.tool(session, 'quote_cancel', order_id=oid)
        commit = self.tool(session, 'apply_cancel', order_id=oid,
            cancellation_quote_id=quote['cancellation_quote_id'], idempotency_key=task['visible']['idempotency_key'])
        data = self.tool(session, 'get_cancellation', cancellation_id=commit['cancellation_id'])
        self.assertTrue(self.finish(session, {k: data[k] for k in ('order_id', 'cancellation_id', 'refund_cents')})['success'])

    def test_seen_version_one_cannot_ground_invented_charged_cents(self):
        unused, session, data = self.read_order()
        self.assertEqual(data['version'], 1)
        result = self.finish(session, self.order_facts(data) | {'charged_cents': data['version']})
        self.assertTrue(result['expected_facts_match'])
        self.assertFalse(result['answer_grounded']); self.assertFalse(result['success'])

    def test_boolean_cannot_impersonate_integer_even_if_true_seen_elsewhere(self):
        unused, session, data = self.read_order()
        self.assertEqual(data['quantity'], 1)
        policy = self.tool(session, 'get_policy', order_id=data['order_id'])
        self.assertIs(policy['eligible'], True)
        facts = self.order_facts(data); facts['quantity'] = True
        result = self.finish(session, facts)
        self.assertFalse(result['expected_facts_match']); self.assertFalse(result['answer_grounded'])

    def test_float_one_cannot_impersonate_observed_integer_version(self):
        unused, session, data = self.read_order()
        result = self.finish(session, self.order_facts(data) | {'version': float(data['version'])})
        self.assertTrue(result['expected_facts_match']); self.assertFalse(result['answer_grounded'])

    def test_unknown_keys_and_response_envelope_are_not_data_facts(self):
        for key, value in [('invented_status', 'paid'), ('ok', True), ('call_id', 1)]:
            with self.subTest(key=key):
                unused, session, data = self.read_order()
                result = self.finish(session, self.order_facts(data) | {key: value})
                self.assertFalse(result['answer_grounded']); self.assertFalse(result['success'])

    def test_failed_response_does_not_ground_extra_error_fact(self):
        unused, session, data = self.read_order()
        event = self.action(session, {'kind': 'tool', 'tool': 'get_order', 'arguments': {'order_id': data['sku']}})
        self.assertFalse(event['tool_response']['ok'])
        code = event['tool_response']['error']['code']
        result = self.finish(session, self.order_facts(data) | {'error_code': code})
        self.assertFalse(result['answer_grounded'])

    def test_extra_same_named_typed_observations_remain_allowed(self):
        unused, session, data = self.read_order()
        policy = self.tool(session, 'get_policy', order_id=data['order_id'])
        result = self.finish(session, self.order_facts(data) | {'version': data['version'], 'eligible': policy['eligible']})
        self.assertTrue(result['answer_grounded']); self.assertTrue(result['success'])

    def test_correct_private_guess_without_observation_is_not_success(self):
        task = self.task('order'); session = DialogueSession(task)
        oid = task['visible']['slots']['order_id']
        result = self.finish(session, self.order_facts(task['private']['fixture']['orders'][oid]))
        self.assertTrue(result['expected_facts_match']); self.assertFalse(result['answer_grounded'])
        self.assertFalse(result['success']); self.assertEqual(result['actual_tool_calls'], 0)

    def test_stale_precommit_version_cannot_be_final_change_version(self):
        unused, session, old, quote, data = self.completed_change()
        self.assertNotEqual(quote['order_version'], data['order_version'])
        result = self.finish(session, self.change_facts(data) | {'order_version': quote['order_version']})
        self.assertFalse(result['answer_grounded'], 'A quote-era version is not the final committed change version')
        self.assertFalse(result['success'])

    def test_other_order_version_cannot_be_flat_target_order_fact(self):
        task = self.task('order'); oid = task['visible']['slots']['order_id']
        other = next(key for key in task['private']['fixture']['orders'] if key != oid)
        task['private']['fixture']['orders'][other]['version'] = 9
        session = DialogueSession(task)
        listed = self.tool(session, 'list_orders')
        other_data = next(row for row in listed['orders'] if row['order_id'] != oid)
        target = self.tool(session, 'get_order', order_id=oid)
        result = self.finish(session, self.order_facts(target) | {'version': other_data['version']})
        self.assertFalse(result['answer_grounded'], 'Same field/value from another entity must not become a target-order attribute')
        self.assertFalse(result['success'])


if __name__ == '__main__':
    unittest.main()
