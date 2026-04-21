import math
import torch
import torch.nn as nn
from torch import Tensor
from typing import Callable, Optional


def _vmap_for_bhqkv(
    fn: Callable,
    prefix: tuple = (),
    out_dims: int = 0,
) -> Callable:
    """
    Vectorize a scalar function over (batch, head, q_idx, kv_idx) dimensions
    using torch.vmap. Maps over [b, h, q_idx, kv_idx] in sequence.

    For score_mod: prefix=(0,) - first input (score) is batched
    For mask_mod: prefix=()
    """
    dimensions = [
        (None, None, None, 0),  # map over kv_idx
        (None, None, 0, None),  # map over q_idx
        (None, 0, None, None),  # map over h
        (0, None, None, None),  # map over b
    ]
    for dims in dimensions:
        fn = torch.vmap(fn, in_dims=prefix + dims, out_dims=out_dims)
    return fn


def create_dense_mask_from_mask_mod(
    mask_mod: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor],
    B: int,
    H: int,
    L: int,
    S: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """
    Create a dense attention bias tensor from mask_mod.
    Returns tensor of shape (B, H, L, S) where False positions are -inf, True are 0.
    """
    b = torch.arange(B, device=device, dtype=torch.long)
    h = torch.arange(H, device=device, dtype=torch.long)
    q_idx = torch.arange(L, device=device, dtype=torch.long)
    kv_idx = torch.arange(S, device=device, dtype=torch.long)

    vmapped_mask_mod = _vmap_for_bhqkv(mask_mod, prefix=())
    mask = vmapped_mask_mod(b, h, q_idx, kv_idx)  # (B, H, L, S) bool

    attn_bias = torch.zeros(B, H, L, S, dtype=dtype, device=device)
    attn_bias.masked_fill_(~mask, float("-inf"))
    return attn_bias


def apply_score_mod(
    scores: Tensor,
    score_mod: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor],
    B: int,
    H: int,
    L: int,
    S: int,
) -> Tensor:
    """
    Apply score_mod to attention scores using vmap.
    scores: (B, H, L, S)
    """
    b = torch.arange(B, device=scores.device, dtype=torch.long)
    h = torch.arange(H, device=scores.device, dtype=torch.long)
    q_idx = torch.arange(L, device=scores.device, dtype=torch.long)
    kv_idx = torch.arange(S, device=scores.device, dtype=torch.long)

    vmapped_score_mod = _vmap_for_bhqkv(score_mod, prefix=(0,))
    return vmapped_score_mod(scores, b, h, q_idx, kv_idx)


def score_mod_example(score: Tensor, _b: Tensor, h: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
    """Relative position + head bias example."""
    return score + (q_idx - kv_idx).to(score.dtype) * 0.125 + h.to(score.dtype) * 0.25


def causal_mask(_b: Tensor, _h: Tensor, q_idx: Tensor, kv_idx: Tensor) -> Tensor:
    """Causal mask: q_idx >= kv_idx."""
    return q_idx >= kv_idx


class Model(nn.Module):
    """
    Simple model that performs Flex Attention using pure PyTorch basic ops.
    """

    def __init__(
        self,
        score_mod: Optional[Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]] = None,
        mask_mod: Optional[Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]] = None,
        scale: Optional[float] = None,
        enable_gqa: bool = False,
    ):
        """
        Initializes the Flex Attention layer.

        Args:
            score_mod (Callable, optional): (score, b, h, q_idx, kv_idx) -> modified_score.
                Defaults to None (no score modification).
            mask_mod (Callable, optional): (b, h, q_idx, kv_idx) -> bool (True = attend).
                Defaults to None (full attention).
            scale (float, optional): Scale factor before softmax. If None, uses 1/sqrt(head_dim).
                Defaults to None.
            enable_gqa (bool, optional): Whether to enable Grouped Query Attention.
                Defaults to False.
        """
        super(Model, self).__init__()
        self.score_mod = score_mod
        self.mask_mod = mask_mod
        self.scale = scale
        self.enable_gqa = enable_gqa

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """
        Applies Flex Attention to the input tensors.

        Args:
            query (torch.Tensor): Query tensor of shape (batch, num_heads, seq_len, head_dim).
            key (torch.Tensor): Key tensor of shape (batch, num_heads, seq_len, head_dim).
            value (torch.Tensor): Value tensor of shape (batch, num_heads, seq_len, head_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch, num_heads, seq_len, head_dim).
        """
        B, H, L, E = query.shape
        S = key.size(-2)
        scale_factor = 1 / math.sqrt(query.size(-1)) if self.scale is None else self.scale

        if self.enable_gqa:
            key = key.repeat_interleave(query.size(-3) // key.size(-3), -3)
            value = value.repeat_interleave(query.size(-3) // value.size(-3), -3)

        scores = query @ key.transpose(-2, -1) * scale_factor

        if self.score_mod is not None:
            scores = apply_score_mod(scores, self.score_mod, B, H, L, S)

        if self.mask_mod is not None:
            attn_bias = create_dense_mask_from_mask_mod(
                self.mask_mod, B, H, L, S, query.device, query.dtype
            )
            scores = scores + attn_bias

        attn_weight = torch.softmax(scores, dim=-1)
        return attn_weight @ value


batch_size = 8
num_heads = 32
seq_len = 4096
head_dim = 128


def get_inputs():
    query = torch.rand(batch_size, num_heads, seq_len, head_dim)
    key = torch.rand(batch_size, num_heads, seq_len, head_dim)
    value = torch.rand(batch_size, num_heads, seq_len, head_dim)
    return [query, key, value]


def get_init_inputs():
    return [score_mod_example, causal_mask, None, False]
