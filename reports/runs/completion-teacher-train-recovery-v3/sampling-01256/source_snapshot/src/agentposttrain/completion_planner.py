"""Actual model-driven DAG planning around the 15-tool dialogue executor.

Planner text contains only observable tool steps and dependencies, not hidden
reasoning. The exact augmented model inputs live in model_calls; the nested
dialogue keeps its original task/memory view for independent sandbox replay.
These framework records are deliberately not accepted as SFT data exports.
"""
from copy import deepcopy
import json
import re

from .completion_tasks import canonical,digest
from .dialogue import DialogueSession,parse_action,replay_dialogue
from .commerce import COMMERCE_SPECS
from .retrieval import ToolRetriever,DISCOVERY_TOPICS

PLAN_PROTOCOL='''你是合成商店的工具计划器。只输出严格 JSON，不输出解释或思维链。
格式为 {"kind":"plan","steps":[{"id":"s1","tool":"工具名","depends_on":[]}]}。
每步只对应一次工具成功操作，id 唯一，依赖必须存在且无环，最多 12 步。
计划只填工具名和依赖，不猜测任何业务参数。需要补参时仍可先列计划，执行器会向用户询问。
依据公开请求、实际工具观察和最新用户改口。若用户改口，废弃未执行的旧目标，重新规划剩余操作。
工具失败后，执行器必须沿原步骤按实际错误安全重试；不要将一次失败预设为已成功。
不能省略用户要求的确认或通知步骤。无需工具时可以返回空 steps。'''
_ID=re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,31}')


class CompletionToolRetriever(ToolRetriever):
    """15 implemented tools and 39 explicitly non-executable documents."""
    def __init__(self,encoder):
        self.registry={name:{'type':'function','function':{'name':name,**deepcopy(spec)}} for name,spec in COMMERCE_SPECS.items()}
        entries=[{'tool_id':name,'text':name+' '+schema['function']['description'],'executable':True,'schema':schema}
                 for name,schema in self.registry.items()]
        entries += [{'tool_id':name,'text':name+' '+description,'executable':False,'schema':None} for name,description in DISCOVERY_TOPICS[:39]]
        super().__init__(encoder,entries)

    def retrieve(self,query,k):
        ranked=self.search(query,k)
        result=[deepcopy(self.registry[r['tool_id']]) for r in ranked if r['executable']]
        self.calls.append({'query':query,'k':k,'ranked':ranked,'query_vector':deepcopy(self.last_query_vector),
                          'selected_executable':[s['function']['name'] for s in result]})
        return result


def validate_plan(raw,allowed):
    value=parse_action(raw)
    if set(value)!={'kind','steps'} or value['kind']!='plan' or type(value['steps']) is not list or len(value['steps'])>12:
        raise ValueError('INVALID_PLAN')
    steps=value['steps'];indexed={}
    for step in steps:
        if (type(step) is not dict or set(step)!={'id','tool','depends_on'}
                or type(step['id']) is not str or not _ID.fullmatch(step['id'])
                or type(step['tool']) is not str or step['tool'] not in allowed
                or type(step['depends_on']) is not list
                or any(type(x) is not str or not _ID.fullmatch(x) for x in step['depends_on'])
                or len(set(step['depends_on']))!=len(step['depends_on'])):
            raise ValueError('INVALID_PLAN_STEP')
        if step['id'] in indexed:raise ValueError('DUPLICATE_PLAN_STEP')
        indexed[step['id']]=step
    if any(set(step['depends_on'])-indexed.keys() for step in steps):raise ValueError('UNKNOWN_PLAN_DEPENDENCY')
    visited=set()
    while len(visited)<len(steps):
        ready={key for key,s in indexed.items() if key not in visited and set(s['depends_on'])<=visited}
        if not ready:raise ValueError('CYCLIC_PLAN')
        visited.update(ready)
    return deepcopy(steps)


def run_planned_episode(task,engine,*,planner=True,memory_mode='full',retriever=None,top_k=8,max_model_calls=20):
    if type(planner) is not bool or type(max_model_calls) is not int or not 1<=max_model_calls<=32:
        raise ValueError('invalid bounded planner configuration')
    if type(top_k) is not int or not 1<=top_k<=64:raise ValueError('invalid retrieval k')
    if task['split']=='test':raise ValueError('framework experiment uses frozen train/validation only; separate test suite is sealed')
    # Retrieval gets only visible text and slots. It cannot read private goals,
    # gold plans or future simulated user replies and never replenishes misses.
    tools=None;retrieval_start=len(retriever.calls) if retriever else 0
    if retriever is not None:tools=retriever.retrieve(canonical(task['visible']),top_k)
    session=DialogueSession(task,memory_mode=memory_mode,tools=tools)
    plans=[];calls=[];trace=[];plan=[];completed=set();seen_update=None;valid_plan=False
    source_identity=digest(task);stop_reason=None

    def call(phase,messages,reason=None):
        if len(calls)>=max_model_calls:raise ValueError('MODEL_CALL_LIMIT')
        row={'phase':phase,'reason':reason,'messages':deepcopy(messages),'messages_sha256':digest(messages)}
        calls.append(row)
        try:
            output=engine.generate([messages],temperature=0.,max_new_tokens=512 if phase=='plan' else 256)[0]
            row['output']=deepcopy(output)
            if output['finish_reason']!='stop':raise ValueError('OUTPUT_TRUNCATED')
            return output
        except Exception as exc:
            row['error_code']=getattr(exc,'code',str(exc) if type(exc) is ValueError else type(exc).__name__)
            raise

    try:
        while not session.done:
            observed_update=digest(session.observed_user_update) if session.observed_user_update else None
            if planner and (not valid_plan or observed_update!=seen_update):
                reason='initial' if not valid_plan else 'user_intent_changed'
                base=session.messages()
                messages=[{'role':'system','content':PLAN_PROTOCOL+'\n可信工具 Schema：'+canonical(session.tools)},*base[1:],
                          {'role':'user','content':canonical({'phase':'plan','reason':reason,
                              'superseded_remaining_steps':[s for s in plan if s['id'] not in completed],
                              'latest_observed_user_update':session.observed_user_update})}]
                output=call('plan',messages,reason)
                replacement=validate_plan(output['text'],session.allowed_tools)
                plans.append({'revision':len(plans),'reason':reason,'steps':replacement,
                              'superseded_remaining_ids':[s['id'] for s in plan if s['id'] not in completed],
                              'after_actual_tool_calls':session.stats['actual_tool_calls'],'raw_response':output['text']})
                plan=replacement;completed=set();valid_plan=True;seen_update=observed_update
            messages=session.messages()
            ready=[s for s in plan if s['id'] not in completed and set(s['depends_on'])<=completed] if planner else []
            if planner:
                messages[0]['content']+='\n当前采用 Plan-and-Execute。工具动作必须对应 plan_state.ready 中的工具；失败保持原步骤重试。完成全部步骤后才可 final success。仍沿用原 tool/ask/final JSON 格式，不新增 step_id。'
                messages.append({'role':'user','content':canonical({'kind':'plan_state','revision':len(plans)-1,
                    'steps':plan,'completed_ids':sorted(completed),'ready':ready})})
            output=call('execute',messages)
            try:action=parse_action(output['text'])
            except ValueError:
                session.advance(output['text'],model_metadata=output);continue
            match=None
            if planner and action.get('kind')=='tool':
                match=next((s for s in ready if s['tool']==action.get('tool')),None)
                if match is None:
                    trace.append({'type':'guard','code':'PLAN_DEPENDENCY_VIOLATION','model_call_index':len(calls)-1})
                    session.abort('PLAN_DEPENDENCY_VIOLATION',attempted=False);break
            if planner and action.get('kind')=='final' and action.get('status')=='success' and len(completed)!=len(plan):
                trace.append({'type':'guard','code':'INCOMPLETE_PLAN','model_call_index':len(calls)-1})
                session.abort('INCOMPLETE_PLAN',attempted=False);break
            session.advance(output['text'],model_metadata=output)
            event=session.events[-1]
            if match is not None and event.get('tool_response',{}).get('ok') is True:
                completed.add(match['id'])
                trace.append({'type':'step_completed','revision':len(plans)-1,'step_id':match['id'],'tool':match['tool']})
    except Exception as exc:
        stop_reason=getattr(exc,'code',str(exc) if type(exc) is ValueError else type(exc).__name__)
        if not session.done:session.abort(stop_reason,attempted=False)
        trace.append({'type':'guard','code':stop_reason,'model_call_index':len(calls)-1})
    nested=session.record()
    check=replay_dialogue(task,nested)
    if not check['consistent']:raise ValueError('actual framework executor state did not replay')
    actual_summary_calls=0
    for row in calls:
        for message in row['messages']:
            if message['role']!='user':continue
            try:data=json.loads(message['content'])
            except ValueError:continue
            if type(data) is dict and data.get('kind')=='extractive_memory':actual_summary_calls+=1;break
    return {'schema_version':'planned-dialogue-v1','task_id':task['task_id'],'task_sha256':source_identity,
        'config':{'planner':planner,'memory_mode':memory_mode,'top_k':top_k,'max_model_calls':max_model_calls},
        'plans':plans,'plan_revisions':max(0,len(plans)-1),'completed_step_ids':sorted(completed),
        'model_calls':calls,'runtime_trace':trace,'dialogue':nested,'evaluation':nested['evaluation'],
        'stop_reason':trace[-1]['code'] if trace and trace[-1]['type']=='guard' else nested['evaluation']['stop_reason'],
        'stop_reason_source':'controller_guard' if trace and trace[-1]['type']=='guard' else 'dialogue_executor',
        'actual_model_calls':len(calls),'actual_tool_calls':nested['evaluation']['actual_tool_calls'],
        'actual_calls_with_extractive_summary':actual_summary_calls,
        'retrieval_calls':deepcopy(retriever.calls[retrieval_start:]) if retriever else [],
        'plan_execution_complete':bool(planner and valid_plan and len(completed)==len(plan)),
        'scope':'exact engine prompts are model_calls; nested dialogue stores original task/memory view; not SFT export'}


def replay_planned(task,record):
    """Replay exact model prompts and sandbox using archived retrieval results.

    This verifies consumption of the recorded retrieval, not a second embedding
    model evaluation. Original vectors/ranking remain separate retrieval evidence.
    """
    class RecordedRetriever:
        def __init__(self):self.calls=[];self.index=0
        def retrieve(self,query,k):
            if self.index>=len(record['retrieval_calls']):raise ValueError('RETRIEVAL_CALL_COUNT_MISMATCH')
            row=record['retrieval_calls'][self.index];self.index+=1
            if query!=row['query'] or k!=row['k']:raise ValueError('RETRIEVAL_INPUT_MISMATCH')
            names=[r['tool_id'] for r in row['ranked'] if r['executable']]
            if names!=row['selected_executable']:raise ValueError('RETRIEVAL_SELECTION_MISMATCH')
            schemas=[{'type':'function','function':{'name':name,**deepcopy(COMMERCE_SPECS[name])}} for name in names]
            if digest(schemas)!=digest(record['dialogue']['tools']):raise ValueError('RETRIEVAL_SCHEMA_MISMATCH')
            self.calls.append(deepcopy(row));return schemas
    class RecordedEngine:
        def __init__(self):self.index=0
        def generate(self,messages,**kwargs):
            if len(messages)!=1 or self.index>=len(record['model_calls']):raise ValueError('MODEL_CALL_COUNT_MISMATCH')
            expected=record['model_calls'][self.index];self.index+=1
            if digest(messages[0])!=expected['messages_sha256'] or digest(expected['messages'])!=expected['messages_sha256']:
                raise ValueError('MODEL_INPUT_MISMATCH')
            if 'output' not in expected:raise ValueError(expected['error_code'])
            return [deepcopy(expected['output'])]
    engine=RecordedEngine()
    retriever=RecordedRetriever() if record['retrieval_calls'] else None
    actual=run_planned_episode(task,engine,retriever=retriever,**record['config'])
    keys=('plans','completed_step_ids','runtime_trace','dialogue','evaluation','actual_tool_calls','plan_execution_complete','retrieval_calls')
    return {'consistent':engine.index==len(record['model_calls']) and all(digest(actual[k])==digest(record[k]) for k in keys),
            'success':actual['evaluation']['success'],
            'retrieval_scope':'recorded selection consumption; embeddings not rerun' if retriever else 'not used'}
