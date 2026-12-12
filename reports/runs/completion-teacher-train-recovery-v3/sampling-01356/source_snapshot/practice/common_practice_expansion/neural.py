"""Small CPU teaching kernels; no pretrained model or throughput claim."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _floating(value: Tensor, rank: int, name: str) -> None:
    if (not isinstance(value, Tensor) or value.ndim != rank
            or not value.is_floating_point() or min(value.shape, default=0) < 1
            or not torch.isfinite(value).all().item()):
        raise ValueError(f"{name}: nonempty finite rank-{rank} floating tensor required")


@dataclass(frozen=True)
class KVCache:
    """Stored tensors use Hkv, not Hq. Treat tensors as caller-owned read-only."""
    key: Tensor
    value: Tensor


def gqa_step(query: Tensor, new_key: Tensor, new_value: Tensor,
             cache: KVCache | None = None, *, max_length: int = 4096
             ) -> tuple[Tensor, KVCache]:
    """One autoregressive position, Q=[B,Hq,1,D], K/V=[B,Hkv,1,D].

    Each step can attend to every cached position plus itself. Therefore no
    upper-left triangular mask is applied to its [1, T] attention matrix.
    Projection, RoPE, padded batches, sliding windows and paging are out of scope.
    Concatenation retains autograd history; inference callers use inference_mode.
    """
    for name, value in (("query", query), ("new_key", new_key), ("new_value", new_value)):
        _floating(value, 4, name)
    if type(max_length) is not int or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if (query.shape[2] != 1 or new_key.shape[2] != 1 or new_value.shape != new_key.shape
            or query.shape[0] != new_key.shape[0] or query.shape[3] != new_key.shape[3]
            or query.shape[1] % new_key.shape[1]):
        raise ValueError("incompatible one-step GQA shapes or head grouping")
    if any(x.dtype != query.dtype or x.device != query.device for x in (new_key, new_value)):
        raise ValueError("Q/K/V dtype and device must match")
    if cache is not None:
        if not isinstance(cache, KVCache):
            raise ValueError("cache must be a KVCache or None")
        for name, value in (("cache.key", cache.key), ("cache.value", cache.value)):
            _floating(value, 4, name)
        if (cache.key.shape != cache.value.shape or cache.key.shape[:2] != new_key.shape[:2]
                or cache.key.shape[3] != new_key.shape[3]
                or any(x.dtype != query.dtype or x.device != query.device
                       for x in (cache.key, cache.value))):
            raise ValueError("cache shape, dtype and device must match the new KV")
        if cache.key.shape[2] + 1 > max_length:
            raise ValueError("cache capacity exceeded; no silent truncation")
        key = torch.cat((cache.key, new_key), dim=2)
        value = torch.cat((cache.value, new_value), dim=2)
    else:
        # Clone prevents subsequent caller changes to new_key from aliasing cache.
        key, value = new_key.clone(), new_value.clone()
    repeat = query.shape[1] // key.shape[1]
    expanded_key = key.repeat_interleave(repeat, dim=1)
    expanded_value = value.repeat_interleave(repeat, dim=1)
    scores = query @ expanded_key.transpose(-1, -2) / math.sqrt(query.shape[-1])
    if not torch.isfinite(scores).all().item():
        raise ValueError("attention scores overflowed")
    output = torch.softmax(scores, dim=-1) @ expanded_value
    if not torch.isfinite(output).all().item():
        raise ValueError("attention output overflowed")
    return output, KVCache(key, value)


def siglip_loss(image: Tensor, text: Tensor, log_scale: Tensor, bias: Tensor) -> Tensor:
    """Paired diagonal positives, all off-diagonal negatives; sum / B, not B**2.

    Implements SigLIP Algorithm 1's local-batch objective with stable softplus.
    No distributed gathering, pretrained encoder, or dataset training is implied.
    """
    _floating(image, 2, "image")
    _floating(text, 2, "text")
    if image.shape != text.shape or image.device != text.device or image.dtype != text.dtype:
        raise ValueError("image and text must share shape, dtype and device")
    for name, value in (("log_scale", log_scale), ("bias", bias)):
        if (not isinstance(value, Tensor) or value.ndim != 0 or value.dtype != image.dtype
                or value.device != image.device or not torch.isfinite(value).item()):
            raise ValueError(f"{name} must be a finite scalar tensor with feature dtype/device")
    # Rescale before norm so large finite vectors do not overflow in x**2.
    def unit(rows: Tensor) -> Tensor:
        maximum = rows.abs().amax(dim=1, keepdim=True)
        if (maximum == 0).any().item():
            raise ValueError("zero feature vectors have no unit direction")
        scaled = rows / maximum
        return scaled / torch.linalg.vector_norm(scaled, dim=1, keepdim=True)

    scale = log_scale.exp()
    if not torch.isfinite(scale).item() or scale.item() == 0:
        raise ValueError("temperature scale overflow or underflow")
    logits = (unit(image) @ unit(text).T) * scale + bias
    if not torch.isfinite(logits).all().item():
        raise ValueError("SigLIP logits overflowed")
    labels = 2 * torch.eye(len(image), dtype=image.dtype, device=image.device) - 1
    loss = F.softplus(-labels * logits).sum() / len(image)
    if not torch.isfinite(loss).item():
        raise ValueError("SigLIP reduction overflowed")
    return loss


class PatchEmbedding(nn.Module):
    """Nonoverlapping patches flattened in channel, row, column order.

    Output [B, (H/P)*(W/P), E] follows row-major patch order. No class token,
    positional embedding, interpolation, transformer or ViT pretraining here.
    """
    def __init__(self, channels: int, patch_size: int, embedding_dim: int) -> None:
        super().__init__()
        if any(type(x) is not int or x < 1 for x in (channels, patch_size, embedding_dim)):
            raise ValueError("patch dimensions must be positive integers")
        self.channels, self.patch_size = channels, patch_size
        self.projection = nn.Linear(channels * patch_size * patch_size, embedding_dim)

    def forward(self, image: Tensor) -> Tensor:
        _floating(image, 4, "image")
        if (image.shape[1] != self.channels or image.shape[2] % self.patch_size
                or image.shape[3] % self.patch_size):
            raise ValueError("wrong channels or dimensions not divisible by patch_size")
        if image.dtype != self.projection.weight.dtype or image.device != self.projection.weight.device:
            raise ValueError("image and projection must share dtype/device")
        patches = F.unfold(image, kernel_size=self.patch_size, stride=self.patch_size)
        output = self.projection(patches.transpose(1, 2))
        if not torch.isfinite(output).all().item():
            raise ValueError("patch projection overflowed")
        return output
