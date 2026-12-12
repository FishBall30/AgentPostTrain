"""Exact supervised-position logits for batch-one Qwen causal training.

The decoder still processes the complete original context with its causal mask.
Only the final vocabulary projection skips positions whose next-token target
is -100. This is a local LLaMA-Factory collator extension using the pinned
Transformers model's public logits_to_keep and shift_labels arguments.
"""
from copy import deepcopy


def select_loss_positions(labels, attention_mask):
    import torch
    if (not isinstance(labels,torch.Tensor) or labels.dtype != torch.long or labels.ndim != 2
            or labels.shape[0] != 1 or labels.shape[1] < 2):
        raise ValueError('exactly one int64 causal sequence per microbatch required')
    if (not isinstance(attention_mask,torch.Tensor) or attention_mask.shape != labels.shape
            or attention_mask.dtype not in (torch.long,torch.int,torch.bool)
            or not bool(((attention_mask==0)|(attention_mask==1)).all())):
        raise ValueError('binary attention mask with identical dimensions required')
    if not bool(((labels>=0)|(labels==-100)).all()):
        raise ValueError('negative token IDs other than -100 are invalid')
    indices=torch.nonzero(labels[0,1:] != -100,as_tuple=False).flatten()
    if not len(indices): raise ValueError('at least one supervised next-token target required')
    if not bool((attention_mask[0,indices+1]==1).all()) or not bool((attention_mask[0,indices]==1).all()):
        raise ValueError('a padding position cannot predict or serve as a supervised target')
    return indices,labels[:,indices+1]


class SupervisedPositionCollator:
    """Wrap the real LF collator without changing any source token or label."""
    def __init__(self,base_collator):
        self.base_collator=base_collator
    def __call__(self,features):
        batch=self.base_collator(features)
        if 'logits_to_keep' in batch or 'shift_labels' in batch:
            raise ValueError('loss selection fields must not come from a dataset')
        indices,targets=select_loss_positions(batch['labels'],batch['attention_mask'])
        return {**batch,'logits_to_keep':indices,'shift_labels':targets}
