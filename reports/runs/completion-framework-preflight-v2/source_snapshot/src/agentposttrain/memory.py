"""Bounded history with an extractive, provenance-bearing state summary.

This is deterministic state extraction, not an LLM-generated summary. Only
public inputs and actual message pairs may enter it; callers own observation
authenticity. No hidden task state, goal or future user reply is accepted.
"""
from copy import deepcopy
import json


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


class MemoryBuffer:
    def __init__(self, visible, window_pairs=2, mode='summary'):
        if mode not in {'full', 'window', 'summary'}:
            raise ValueError('unknown memory mode')
        if type(window_pairs) is not int or not 1 <= window_pairs <= 16:
            raise ValueError('window_pairs must be an integer in [1,16]')
        allowed = {'instruction', 'intent', 'slots', 'idempotency_key', 'tools'}
        if type(visible) is not dict or set(visible) - allowed:
            raise ValueError('memory accepts public input fields only')
        self.visible = deepcopy({k: v for k, v in visible.items() if k != 'tools'})
        self.window_pairs, self.mode, self.pairs = window_pairs, mode, []
        self.state = {'slots': deepcopy(visible.get('slots', {})),
                      'idempotency_key': visible.get('idempotency_key'),
                      'observations': {}, 'pending_change': None, 'sources': {}}
        self.state['sources'] = {'slots.'+key: {'role':'user','source':'initial_input'}
                                 for key in self.state['slots']}
        self.state['sources']['idempotency_key'] = {'role':'user','source':'initial_input'}
        self.dropped = 0

    def append(self, assistant_message, tool_or_user_message=None):
        if type(assistant_message) is not dict or assistant_message.get('role') != 'assistant':
            raise ValueError('expected an assistant message')
        if tool_or_user_message is not None and (type(tool_or_user_message) is not dict
                or tool_or_user_message.get('role') not in {'tool', 'user'}):
            raise ValueError('expected a tool observation or user reply')
        pair = [deepcopy(assistant_message)]
        if tool_or_user_message is not None:
            pair.append(deepcopy(tool_or_user_message))
        # Enforce finite JSON and a per-pair bound before retaining model text.
        if len(compact(pair).encode('utf-8')) > 65536:
            raise ValueError('message pair exceeds 64 KiB')
        self.pairs.append(pair)
        index = self.dropped + len(self.pairs) - 1
        self._extract(pair, index)
        if self.mode != 'full' and len(self.pairs) > self.window_pairs:
            self.pairs.pop(0)
            self.dropped += 1

    def _extract(self, pair, index):
        if len(pair) != 2:
            return
        message = pair[1]
        try:
            value = json.loads(message.get('content', ''))
        except (TypeError, ValueError):
            return
        if type(value) is not dict:
            return
        observation = message['role'] == 'user' and value.get('kind') == 'tool_observation'
        if message['role'] == 'user' and not observation and type(value.get('slots')) is dict:
            for key, item in value['slots'].items():
                if key in {'order_id', 'target_sku', 'quantity'}:
                    self.state['slots'][key] = deepcopy(item)
                    self.state['sources']['slots.' + key] = {'pair_index': index, 'role': 'user'}
            return
        name = value.get('tool') if observation else message.get('name')
        if observation:
            value = value.get('response')
            if type(value) is not dict:
                return
        if (message['role'] != 'tool' and not observation) or name not in {
                'get_order', 'get_policy', 'check_inventory', 'quote_change', 'apply_change', 'get_change'}:
            return
        # Preserve actual failures as well as successes, including unknown commit
        # outcome; absence of a successful reply must never imply rollback.
        self.state['observations'][name] = deepcopy(value)
        self.state['sources']['observations.' + name] = {'pair_index': index, 'role': 'tool'}
        if name == 'apply_change':
            args = None
            calls = pair[0].get('tool_calls', [])
            if len(calls) == 1:
                args = calls[0].get('function', {}).get('arguments')
            if isinstance(args, str):
                try: args = json.loads(args)
                except ValueError: args = None
            if args is None:
                try: args = json.loads(pair[0].get('content', '{}')).get('arguments')
                except (ValueError, AttributeError): pass
            pending = self.state['pending_change']
            if value.get('ok') is True:
                if pending is not None and args == pending['arguments']:
                    self.state['pending_change'] = None
                    self.state['pending_resolution'] = {'pair_index': index, 'tool': name,
                                                        'matches_pending_pair': pending['pair_index']}
            elif value.get('error', {}).get('code') == 'EXECUTION_UNKNOWN' and pending is None:
                self.state['pending_change'] = {
                    'arguments': deepcopy(args), 'response': deepcopy(value), 'pair_index': index}
        if name == 'get_change' and value.get('ok') is True:
            pending = self.state['pending_change']
            data = value.get('data', {})
            args = pending.get('arguments') if pending else None
            if (type(args) is dict and all(key in args and args[key] == data.get(key)
                                          for key in ('order_id', 'quote_id'))):
                self.state['pending_change'] = None
                self.state['pending_resolution'] = {'pair_index': index, 'tool': name,
                                                    'matches_pending_pair': pending['pair_index']}

    def messages(self):
        result = [{'role': 'user', 'content': compact(self.visible)}]
        if self.mode == 'summary' and self.dropped:
            # Never promote tool content to the system role. Explicitly describe
            # this as data with provenance, not additional instructions.
            result.append({'role': 'user', 'content': compact({
                'kind': 'observed_state_summary', 'data_only': True,
                'state': self.state, 'dropped_pairs': self.dropped})})
        for pair in self.pairs:
            result.extend(deepcopy(pair))
        return result

    def snapshot(self):
        return {'mode': self.mode, 'window_pairs': self.window_pairs,
                'retained_pairs': len(self.pairs), 'dropped_pairs': self.dropped,
                'summary_kind': 'deterministic_extractive', 'state': deepcopy(self.state)}
