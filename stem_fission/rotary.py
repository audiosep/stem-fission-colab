# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Rotary position embeddings shared by the encoder and the separator."""

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _rope_inplace_kernel(
        Q_ptr,
        K_ptr,
        COS_ptr,
        SIN_ptr,
        stride_qb,
        stride_qh,
        stride_ql,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kl,
        stride_kd,
        stride_cl,
        stride_cd,
        B,
        H,
        L,
        HALF_D: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_l = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        d_offs = tl.arange(0, HALF_D)
        l_mask = l_offs < L
        c = tl.load(
            COS_ptr + l_offs[:, None] * stride_cl + d_offs[None, :] * stride_cd, mask=l_mask[:, None], other=1.0
        ).to(tl.float32)
        s = tl.load(
            SIN_ptr + l_offs[:, None] * stride_cl + d_offs[None, :] * stride_cd, mask=l_mask[:, None], other=0.0
        ).to(tl.float32)

        q_row = Q_ptr + b * stride_qb + h * stride_qh + l_offs[:, None] * stride_ql
        qr_ptrs = q_row + (2 * d_offs[None, :]) * stride_qd
        qi_ptrs = q_row + (2 * d_offs[None, :] + 1) * stride_qd
        qr = tl.load(qr_ptrs, mask=l_mask[:, None], other=0.0).to(tl.float32)
        qi = tl.load(qi_ptrs, mask=l_mask[:, None], other=0.0).to(tl.float32)
        tl.store(qr_ptrs, (qr * c - qi * s).to(Q_ptr.dtype.element_ty), mask=l_mask[:, None])
        tl.store(qi_ptrs, (qr * s + qi * c).to(Q_ptr.dtype.element_ty), mask=l_mask[:, None])

        k_row = K_ptr + b * stride_kb + h * stride_kh + l_offs[:, None] * stride_kl
        kr_ptrs = k_row + (2 * d_offs[None, :]) * stride_kd
        ki_ptrs = k_row + (2 * d_offs[None, :] + 1) * stride_kd
        kr = tl.load(kr_ptrs, mask=l_mask[:, None], other=0.0).to(tl.float32)
        ki = tl.load(ki_ptrs, mask=l_mask[:, None], other=0.0).to(tl.float32)
        tl.store(kr_ptrs, (kr * c - ki * s).to(K_ptr.dtype.element_ty), mask=l_mask[:, None])
        tl.store(ki_ptrs, (kr * s + ki * c).to(K_ptr.dtype.element_ty), mask=l_mask[:, None])


def rotary_embedding(angles: Tensor) -> Tensor:
    """Returns cosine and sine tables that rotate by ``angles`` [length, head_dim / 2]."""
    angles = angles.float()
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


def apply_rotary(x: Tensor, rotary: Tensor) -> Tensor:
    """Rotates each pair of adjacent channels of ``x`` [..., length, head_dim]."""
    real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = rotary.unbind(-1)
    out = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    return out.flatten(-2).type_as(x)


def apply_rotary_qk(q: Tensor, k: Tensor, rotary: Tensor) -> tuple[Tensor, Tensor]:
    """Rotates ``q`` and ``k`` [batch, heads, length, head_dim], using fused Triton on eager CUDA."""
    is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    if (
        _HAS_TRITON
        and not is_compiling
        and q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape == k.shape
        and q.ndim == 4
        and q.shape[-1] % 2 == 0
        and (q.shape[-1] // 2) & ((q.shape[-1] // 2) - 1) == 0
    ):
        cos, sin = rotary[..., 0].contiguous(), rotary[..., 1].contiguous()
        q_out = q if q.is_contiguous() else q.contiguous()
        k_out = k if k.is_contiguous() else k.contiguous()
        batch, heads, length, head_dim = q_out.shape
        block_l = 16
        grid = (batch * heads, triton.cdiv(length, block_l))
        _rope_inplace_kernel[grid](
            q_out,
            k_out,
            cos,
            sin,
            *q_out.stride(),
            *k_out.stride(),
            *cos.stride(),
            batch,
            heads,
            length,
            HALF_D=head_dim // 2,
            BLOCK_L=block_l,
            num_warps=4,
        )
        return q_out, k_out
    return apply_rotary(q, rotary), apply_rotary(k, rotary)
