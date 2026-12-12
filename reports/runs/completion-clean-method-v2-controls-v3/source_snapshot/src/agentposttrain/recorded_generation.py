"""Preserve real returned text before parsing or validating a long-stage batch."""
from pathlib import Path
import re
from .completion_evidence import write_jsonl


def recorded_batch(engine,messages,directory,label,*,temperature,max_new_tokens):
    if type(label) is not str or re.fullmatch(r'[a-z][a-z0-9_-]{0,63}',label) is None:
        raise ValueError('safe unique batch label required')
    folder=Path(directory);folder.mkdir(parents=True,exist_ok=True)
    target=folder/(label+'.jsonl.gz')
    if target.exists():raise ValueError('never overwrite an earlier generation batch')
    start=len(getattr(engine,'calls',[]))
    record={'messages':messages,'temperature':temperature,'max_new_tokens':max_new_tokens,
            'scope':'exact requested messages and actual returned data; failed requests are not successful samples'}
    try:
        outputs=engine.generate(messages,temperature=temperature,max_new_tokens=max_new_tokens)
    except Exception as exc:
        record.update(status='failed',error_type=type(exc).__name__,error_code=getattr(exc,'code',None),
                      actual_backend_records=getattr(engine,'calls',[])[start:])
        write_jsonl(target,[record]);raise
    record.update(status='returned',outputs=outputs)
    write_jsonl(target,[record])
    if len(outputs)!=len(messages):raise ValueError('generation batch cardinality mismatch; raw outputs retained')
    return outputs
