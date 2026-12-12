"""Frozen BGE CLS/cosine tool discovery, with a separate execution registry."""
from copy import deepcopy
import json
import math
from pathlib import Path
from .model_assets import verify_model
from .schema import tool_schemas
from .tasks import digest

CORE_TEXT = {
 'get_order':'查询订单当前商品、数量、订单状态和版本，读取已有订单详细信息。',
 'get_policy':'查询换货政策、服务费以及当前订单是否符合换货资格。',
 'check_inventory':'检查目标商品SKU的可用库存和指定数量是否足够，不预留库存。',
 'quote_change':'生成换货报价单quote_id，绑定订单版本，计算差价和费用。',
 'apply_change':'使用报价单quote_id和幂等键idempotency_key原子提交换货，更新订单库存。',
 'get_change':'通过change_id查询已提交的换货记录，确认换货结果和最终费用。'}

# Deliberately separate capability documents from implemented sandbox tools.
# These are original stress-test distractors, not 48 executable mock services.
DISCOVERY_TOPICS = [
 ('flight_schedule','查询航班起降时间'),('flight_seat','查询航班座位布局'),
 ('hotel_rooms','查询酒店房型'),('hotel_breakfast','查询酒店早餐供应'),
 ('train_schedule','查询高铁时刻表'),('train_platform','查询列车站台'),
 ('weather_forecast','查询城市天气预报'),('air_quality','查询城市空气质量'),
 ('map_route','计算城市步行路线'),('map_parking','查询停车场位置'),
 ('restaurant_menu','查询餐馆菜谱'),('restaurant_hours','查询餐馆营业时间'),
 ('museum_exhibit','查询博物馆展览'),('museum_hours','查询博物馆开放时间'),
 ('book_catalog','查询图书书目'),('book_author','查询图书作者介绍'),
 ('paper_title','按题名检索论文'),('paper_citation','查询论文引用书目'),
 ('calendar_events','查询日历会议'),('calendar_free_time','查询日历空闲时段'),
 ('document_title','查询文档标题'),('document_revision','查询文档历史版本'),
 ('image_dimensions','读取图片宽高'),('image_palette','读取图片主要颜色'),
 ('audio_duration','读取音频长度'),('audio_samplerate','读取音频采样率'),
 ('video_resolution','读取视频分辨率'),('video_fps','读取视频帧率'),
 ('currency_symbol','查询货币符号'),('currency_exchange','查询历史汇率'),
 ('stock_symbol','查询股票代码'),('stock_history','查询历史股票价格'),
 ('package_tracking','查询快递运输进度'),('package_pickup','查询快递取件地址'),
 ('invoice_detail','读取发票明细'),('invoice_status','查询发票开具状态'),
 ('coupon_rules','查询优惠券使用规则'),('coupon_expiry','查询优惠券截止日期'),
 ('membership_level','查询会员等级'),('membership_points','查询会员积分余额'),
 ('warranty_terms','查询保修条款'),('warranty_expiry','查询保修有效期'),
 ('product_manual','查询商品使用说明'),('product_dimensions','查询商品外观尺寸'),
 ('account_locale','查询账户语言偏好'),('account_timezone','查询账户时区'),
 ('support_hours','查询客服营业时间'),('support_faq','检索售后常见问题')]


def catalog():
    entries = [{'tool_id':s['function']['name'], 'text':s['function']['name']+' '+CORE_TEXT[s['function']['name']],
                'executable':True,'schema':s} for s in tool_schemas()]
    entries += [{'tool_id':name, 'text':name+' '+description,
                 'executable':False,'schema':None} for name,description in DISCOVERY_TOPICS]
    return entries


class BGEEncoder:
    query_instruction = '为这个句子生成表示以用于检索相关文章：'
    def __init__(self, model_dir, manifest_path, device='cuda'):
        self.assets = verify_model(model_dir,manifest_path)
        if (self.assets['model_id']!='BAAI/bge-small-zh-v1.5'
                or self.assets['revision']!='7999e1d3359715c523056ef9478215996d62a620'
                or self.assets['files_sha256'].get('model.safetensors')!='354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026'):
            raise ValueError('expected fixed BGE small zh v1.5 weights')
        import torch
        from transformers import AutoModel, AutoTokenizer
        if device not in {'cuda','cpu'} or (device=='cuda' and not torch.cuda.is_available()):
            raise ValueError('requested embedding device is unavailable')
        self.torch,self.device = torch,device
        torch.manual_seed(20261210)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.tokenizer=AutoTokenizer.from_pretrained(str(model_dir),local_files_only=True,trust_remote_code=False)
        self.model,info=AutoModel.from_pretrained(str(model_dir),local_files_only=True,trust_remote_code=False,
                use_safetensors=True,dtype=torch.float32,attn_implementation='eager',output_loading_info=True)
        if any(info.get(key) for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise ValueError('BGE checkpoint did not fully load')
        if self.model.config.model_type!='bert' or self.model.config.hidden_size!=512 or not self.tokenizer.is_fast:
            raise ValueError('unexpected BGE model/tokenizer architecture')
        self.model=self.model.to(device).eval()
        self.model.requires_grad_(False)
        if any(not bool(torch.isfinite(p).all()) for p in self.model.parameters()):
            raise ValueError('nonfinite BGE weights')
        self.loading_info={key:len(info.get(key,[])) for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')}
        torch.set_num_threads(4)

    def metadata(self):
        return {'model_id':self.assets['model_id'],'revision':self.assets['revision'],
                'device':self.device,'dtype':'float32','attention':'eager','pooling':'normalized CLS',
                'dimension':512,'torch':self.torch.__version__,'cuda':self.torch.version.cuda,
                'loading_info':self.loading_info,'training':False,'query_instruction':self.query_instruction}

    def encode(self, texts, *, query=False):
        if type(texts) is not list or not texts or any(type(t) is not str or not t.strip() for t in texts):
            raise ValueError('nonempty texts required')
        results=[]
        for start in range(0,len(texts),16):
            batch=[(self.query_instruction if query else '')+t for t in texts[start:start+16]]
            inputs=self.tokenizer(batch,padding=True,truncation=False,return_tensors='pt')
            if inputs['input_ids'].shape[1]>512: raise ValueError('BGE input exceeds 512 tokens; no silent truncation')
            with self.torch.inference_mode():
                raw=self.model(**{k:v.to(self.device) for k,v in inputs.items()}).last_hidden_state[:,0]
                vectors=self.torch.nn.functional.normalize(raw,p=2,dim=1)
            results.extend(vectors.cpu().tolist())
        return results


def normalized(vector):
    if type(vector) is not list or not vector or any(type(x) not in {int,float} or not math.isfinite(x) for x in vector):
        raise ValueError('invalid finite embedding vector')
    norm=math.hypot(*vector)
    if norm==0 or not math.isfinite(norm): raise ValueError('invalid embedding norm')
    return [x/norm for x in vector]


class ToolRetriever:
    def __init__(self, encoder, entries=None):
        self.encoder=encoder;self.entries=deepcopy(catalog() if entries is None else entries)
        names=[e['tool_id'] for e in self.entries]
        if len(names)!=len(set(names)) or not names: raise ValueError('empty or duplicate catalog')
        self.vectors=[normalized(v) for v in encoder.encode([e['text'] for e in self.entries])]
        if len(self.vectors)!=len(self.entries) or len({len(v) for v in self.vectors})!=1:
            raise ValueError('catalog embedding shape mismatch')
        self.catalog_sha256=digest(self.entries);self.calls=[];self.last_query_vector=None

    def search(self,query,k):
        if type(query) is not str or not query.strip() or len(query)>8192: raise ValueError('invalid query')
        if type(k) is not int or not 1<=k<=len(self.entries): raise ValueError('invalid k')
        vector=normalized(self.encoder.encode([query],query=True)[0])
        if len(vector)!=len(self.vectors[0]): raise ValueError('query dimension differs')
        self.last_query_vector=deepcopy(vector)
        scored=[{'tool_id':e['tool_id'],'score':sum(a*b for a,b in zip(vector,v)),
                 'executable':e['executable']} for e,v in zip(self.entries,self.vectors)]
        return sorted(scored,key=lambda row:(-row['score'],row['tool_id']))[:k]

    def retrieve(self,query,k):
        ranked=self.search(query,k)
        selected={row['tool_id'] for row in ranked if row['executable']}
        trusted={s['function']['name']:s for s in tool_schemas()}
        # Filtering cannot silently replenish missed live tools. Retrieval recall
        # and execution success are distinct quantities, both recorded.
        result=[deepcopy(trusted[r['tool_id']]) for r in ranked if r['tool_id'] in selected]
        self.calls.append({'query':query,'k':k,'ranked':ranked,
                           'query_vector':deepcopy(self.last_query_vector),
                           'selected_executable':[s['function']['name'] for s in result]})
        return result

    def export(self):
        return {'catalog_sha256':self.catalog_sha256,'entries':self.entries,'vectors':self.vectors,
                'metric':'cosine; normalized CLS','ranking_tie_break':'tool_id ascending'}


# Frozen before the first embedding/model evaluation; original synthetic queries.
RETRIEVAL_QUERIES = [
 ('R01','查看订单现在买了什么以及订单版本',['get_order']),
 ('R02','换货有什么限制，现在可以换吗',['get_policy']),
 ('R03','我想要的商品还剩多少件，够不够两件',['check_inventory']),
 ('R04','先为更换商品算一份含服务费的报价',['quote_change']),
 ('R05','按已有报价执行换货，使用同一请求标识避免重复提交',['apply_change']),
 ('R06','有换货编号了，请确认变更完成后的记录',['get_change']),
 ('R07','读取我买的商品数量和订单状态',['get_order']),
 ('R08','评估订单是否符合换货政策',['get_policy']),
 ('R09','商品库存的可用数量够指定购买量吗',['check_inventory']),
 ('R10','绑定当前订单版本生成quote_id',['quote_change']),
 ('R11','提交quote_id并原子更新库存和订单',['apply_change']),
 ('R12','根据change_id查询完成的费用和商品',['get_change'])]
