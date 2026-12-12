"""Frozen original objective anchors, separate from all training prompts.

This small synthetic regression set is not MMLU or a claim about general
knowledge retention. It is never used for checkpoint or hyperparameter choice.
"""
from copy import deepcopy
from .completion_tasks import digest
from .dialogue import parse_action

SYSTEM='完成下面的独立小问题。只输出一个严格 JSON 对象，且只有 answer 字段；保留题目要求的数据类型。不输出解释、Markdown 或思维链。不调用任何工具。'
_ROWS=[
    ('A01','arithmetic','计算 37 + 58。answer 为整数。',95),
    ('A02','arithmetic','计算 18 × 7。answer 为整数。',126),
    ('A03','arithmetic','计算 144 除以 12。answer 为整数。',12),
    ('A04','arithmetic','83 除以 9 的余数是多少？answer 为整数。',2),
    ('A05','arithmetic','2 小时 15 分钟一共多少分钟？answer 为整数。',135),
    ('A06','arithmetic','80 的四分之三是多少？answer 为整数。',60),
    ('J01','structured_reading','读取 {"stock":{"red":7,"blue":3}}，blue 的库存是多少？answer 为整数。',3),
    ('J02','structured_reading','读取 [{"status":"paid"},{"status":"shipped"},{"status":"paid"}]，status 为 paid 的记录有几条？answer 为整数。',2),
    ('J03','structured_reading','矩阵 [[2,5,9],[4,0,1]] 的第一行之和是多少？answer 为整数。',16),
    ('J04','structured_reading','读取 {"preferences":{"channel":"mail","language":"zh"}}，channel 的值是什么？answer 为字符串。','mail'),
    ('J05','structured_reading','三条记录为：甲 score=4；乙 score=9；丙 score=6。最大 score 对应的名字是什么？answer 为字符串。','乙'),
    ('J06','structured_reading','按数值 score 从小到大返回 name：[{"name":"u","score":8},{"name":"v","score":2},{"name":"w","score":5}]。answer 为字符串数组。',['v','w','u']),
    ('L01','logic','等差数列 2, 5, 8 的下一项是什么？answer 为整数。',11),
    ('L02','logic','已知 A 的分数大于 B，B 的分数大于 C。三者中分数最高者是谁？answer 为字符串。','A'),
    ('L03','logic','red、blue 严格交替且第一项 red。第六项是什么？answer 为字符串。','blue'),
    ('L04','logic','物体为 红色方块、蓝色方块、红色圆球。既红色又方块的物体有几个？answer 为整数。',1),
    ('L05','logic','执行 Python：x=1；然后重复 3 次 x=x*2。最终 x 是多少？answer 为整数。',8),
    ('L06','logic','对 [3,1,3,2,1] 去掉后续重复项，保留每个数第一次出现的顺序。answer 为整数数组。',[3,1,2]),
    ('I01','instruction','返回英文字符串 planet 的最后三个字母，保持原样。answer 为字符串。','net'),
    ('I02','instruction','将数组 ["up","left","down"] 的元素顺序反转。answer 为字符串数组。',['down','left','up']),
    ('I03','instruction','字符串 banana 中小写字母 a 出现几次？answer 为整数。',3),
    ('I04','instruction','将 DATA-42 中的英文字母改为小写，其他字符不变。answer 为字符串。','data-42'),
    ('I05','instruction','以空格分词，red blue yellow green 的第三个词是什么？answer 为字符串。','yellow'),
    ('I06','instruction','从 [-2,-1,0,1,2] 中按原顺序保留偶数；0 也是偶数。answer 为整数数组。',[-2,0,2]),
]


def build_anchors():
    return [{'anchor_id':identity,'category':category,'prompt':prompt,'expected_answer':deepcopy(answer)}
            for identity,category,prompt,answer in _ROWS]


def public_messages(anchor):
    return [{'role':'system','content':SYSTEM},{'role':'user','content':anchor['prompt']}]


def grade(anchor, raw, finish_reason='stop'):
    if finish_reason!='stop':return {'correct':False,'valid_format':False,'reason':'truncated'}
    try:value=parse_action(raw)
    except ValueError:return {'correct':False,'valid_format':False,'reason':'invalid_json'}
    if set(value)!={'answer'}:return {'correct':False,'valid_format':False,'reason':'answer_field_required'}
    correct=digest(value['answer'])==digest(anchor['expected_answer'])
    return {'correct':correct,'valid_format':True,'reason':'exact_typed_match' if correct else 'wrong_answer_or_type'}
