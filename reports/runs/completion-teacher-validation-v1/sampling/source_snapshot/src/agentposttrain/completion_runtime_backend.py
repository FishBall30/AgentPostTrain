"""Adapt an actual raw-token engine to the existing six-tool runtime protocol.

No action fields, missing arguments, invalid JSON or error outputs are repaired.
The six-tool framework experiment is separate from the 15-tool 200-task suite.
"""
from copy import deepcopy
import time

from .completion_tasks import digest
from .dialogue import parse_action
from .inference import BackendError


class CompletionRuntimeBackend:
    def __init__(self, engine, *, max_new_tokens=512):
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 1024:
            raise ValueError('bounded positive generation limit required')
        self.engine, self.max_new_tokens, self.calls = engine, max_new_tokens, []

    def complete(self, messages, tools, phase):
        if phase not in {'plan', 'execute'}:
            raise ValueError('known runtime phase required')
        call={'phase':phase,'input_sha256':digest({'messages':messages,'tools':tools,'phase':phase}),
              'messages':deepcopy(messages),'tools':deepcopy(tools),'success':False,'error_code':None}
        self.calls.append(call);start=time.perf_counter()
        try:
            result=self.engine.generate([deepcopy(messages)],temperature=0.,max_new_tokens=self.max_new_tokens)[0]
            call.update(raw_response=result['text'],model_output=deepcopy(result),
                usage={'prompt_tokens':result['input_tokens'],'completion_tokens':result['output_tokens']})
            if result['finish_reason']!='stop':raise BackendError('OUTPUT_TRUNCATED')
            try:action=parse_action(result['text'])
            except ValueError:raise BackendError('INVALID_JSON') from None
            call['success']=True
            return action
        except Exception as exc:
            call['error_code']=getattr(exc,'code',type(exc).__name__)
            raise
        finally:
            call['latency_ms']=(time.perf_counter()-start)*1000

    def metadata(self):
        return {'engine':self.engine.metadata(),'scope':'actual six-tool runtime action protocol; not 15-tool test evaluation',
                'generation_temperature':0.,'max_new_tokens':self.max_new_tokens,'json_repair':False}
