"""Readable attention, grouped heads, RMSNorm and LoRA exercise modules."""
import math
import torch
from torch import nn


def attention(query, key, value, *, keep_mask=None, causal=False):
    """B,H,L,D tensors; True means allowed. Fully masked rows return zero.

    Causal masking uses the upper-left convention, not a KV-cache position
    offset. No dropout is hidden in this reference implementation.
    """
    if any(t.ndim != 4 or not t.is_floating_point() for t in (query,key,value)):
        raise ValueError('query, key, value must be rank-four floating tensors')
    if any(t.device != query.device or t.dtype != query.dtype for t in (key,value)):
        raise ValueError('attention tensors must share device and dtype')
    if (query.shape[:2] != key.shape[:2] or key.shape[:3] != value.shape[:3]
            or query.shape[-1] != key.shape[-1] or min(*query.shape,*key.shape,*value.shape)<1):
        raise ValueError('attention dimensions are incompatible or empty')
    if not all(torch.isfinite(t).all().item() for t in (query,key,value)):
        raise ValueError('attention inputs must be finite')
    logits = query @ key.transpose(-2,-1) / math.sqrt(query.shape[-1])
    allowed = torch.ones_like(logits,dtype=torch.bool)
    if keep_mask is not None:
        if keep_mask.dtype != torch.bool or keep_mask.device != query.device:
            raise ValueError('keep_mask must be bool on the input device')
        try:
            allowed &= torch.broadcast_to(keep_mask,logits.shape)
        except RuntimeError as exc:
            raise ValueError('keep_mask is not broadcast-compatible') from exc
    if causal:
        allowed &= torch.ones(query.shape[-2],key.shape[-2],dtype=torch.bool,device=query.device).tril()
    row_exists = allowed.any(dim=-1,keepdim=True)
    masked = logits.masked_fill(~allowed,float('-inf'))
    weights = torch.softmax(torch.where(row_exists,masked,torch.zeros_like(masked)),dim=-1)
    weights = weights * allowed.to(weights.dtype)
    output = weights @ value
    if not torch.isfinite(output).all():
        raise ValueError('attention arithmetic produced non-finite output')
    return output,weights


class GroupedQueryAttention(nn.Module):
    """Self-attention: kv_heads=query_heads gives MHA, kv_heads=1 gives MQA."""
    def __init__(self,model_dim,query_heads,kv_heads):
        super().__init__()
        if any(type(x) is not int or x<1 for x in (model_dim,query_heads,kv_heads)):
            raise ValueError('dimensions must be positive integers')
        if model_dim%query_heads or query_heads%kv_heads:
            raise ValueError('model_dim divisible by query_heads; query_heads divisible by kv_heads')
        self.model_dim,self.query_heads,self.kv_heads=model_dim,query_heads,kv_heads
        self.head_dim=model_dim//query_heads
        self.q=nn.Linear(model_dim,model_dim,bias=False)
        self.k=nn.Linear(model_dim,kv_heads*self.head_dim,bias=False)
        self.v=nn.Linear(model_dim,kv_heads*self.head_dim,bias=False)
        self.out=nn.Linear(model_dim,model_dim,bias=False)

    def forward(self,x,keep_mask=None,causal=True):
        if x.ndim!=3 or x.shape[-1]!=self.model_dim:
            raise ValueError('x must have shape [batch, sequence, model_dim]')
        batch,length,_=x.shape
        q=self.q(x).reshape(batch,length,self.query_heads,self.head_dim).transpose(1,2)
        k=self.k(x).reshape(batch,length,self.kv_heads,self.head_dim).transpose(1,2)
        v=self.v(x).reshape(batch,length,self.kv_heads,self.head_dim).transpose(1,2)
        repetitions=self.query_heads//self.kv_heads
        values,_=attention(q,k.repeat_interleave(repetitions,dim=1),v.repeat_interleave(repetitions,dim=1),
                           keep_mask=keep_mask,causal=causal)
        return self.out(values.transpose(1,2).contiguous().reshape(batch,length,self.model_dim))


class RMSNorm(nn.Module):
    def __init__(self,dimensions,eps=1e-6):
        super().__init__()
        if type(dimensions) is not int or dimensions<1 or not math.isfinite(eps) or eps<=0:
            raise ValueError('positive dimensions and epsilon required')
        self.weight=nn.Parameter(torch.ones(dimensions))
        self.eps=eps

    def forward(self,x):
        if x.shape[-1]!=self.weight.numel() or not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError('RMSNorm expects finite floating values of the configured width')
        values=x.float() if x.dtype in (torch.float16,torch.bfloat16) else x
        mean_square=values.square().mean(dim=-1,keepdim=True)
        if not torch.isfinite(mean_square).all():
            raise ValueError('RMSNorm square exceeds arithmetic range')
        return (values*torch.rsqrt(mean_square+self.eps)).to(x.dtype)*self.weight


class LoRALinear(nn.Module):
    def __init__(self,in_features,out_features,rank=4,alpha=8.0):
        super().__init__()
        if type(rank) is not int or rank<1 or not math.isfinite(alpha) or alpha<=0:
            raise ValueError('positive integer rank and finite alpha required')
        self.base=nn.Linear(in_features,out_features)
        self.base.requires_grad_(False)
        self.a=nn.Parameter(torch.randn(rank,in_features)*0.02)
        self.b=nn.Parameter(torch.zeros(out_features,rank))
        self.scale=alpha/rank

    def forward(self,x):
        return self.base(x)+(x@self.a.T@self.b.T)*self.scale

    def merged_weight(self):
        return self.base.weight+self.scale*(self.b@self.a)
