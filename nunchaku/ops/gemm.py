"""
Python wrappers for Nunchaku's high-performance quantized GEMM (General Matrix-Matrix Multiplication) CUDA kernels.
"""

import math

import torch

from .._C import ops
from .layout import W4A4Layout, coerce_w4a4_layout


def svdq_gemm_w4a4_cuda(
    act: torch.Tensor,
    wgt: torch.Tensor,
    out: torch.Tensor | None = None,
    qout: torch.Tensor | None = None,
    ascales: torch.Tensor | None = None,
    wscales: torch.Tensor | None = None,
    oscales: torch.Tensor | None = None,
    poolout: torch.Tensor | None = None,
    lora_act_in: torch.Tensor | None = None,
    lora_up: torch.Tensor | None = None,
    lora_down: torch.Tensor | None = None,
    lora_act_out: torch.Tensor | None = None,
    norm_q: torch.Tensor | None = None,
    norm_k: torch.Tensor | None = None,
    rotary_emb: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    smooth_factor: torch.Tensor | None = None,
    out_vk: torch.Tensor | None = None,
    out_linearattn: torch.Tensor | None = None,
    act_unsigned: bool = False,
    lora_scales: list[float] | None = None,
    fuse_silu: bool = False,
    fp4: bool = False,
    alpha: float | None = 1.0,
    wcscales: torch.Tensor | None = None,
    out_q: torch.Tensor | None = None,
    out_k: torch.Tensor | None = None,
    out_v: torch.Tensor | None = None,
    attn_tokens: int = 0,
    rope_mode: int = 0,
    layout: W4A4Layout | tuple[int, int, int] | None = None,
):
    """
    Quantized GEMM using SVDQuant W4A4 CUDA kernel, with support for LoRA, rotary embeddings, normalization, and fused activations.

    Parameters
    ----------
    act : torch.Tensor, shape (M, K // 2), dtype int8
        Packed input activations.
    wgt : torch.Tensor, shape (N, K // 2), dtype int8
        Packed quantized weights.
    out : torch.Tensor or None, shape (M, N), dtype float16 or bfloat16, optional
        Output tensor for the linear layer.
    qout : torch.Tensor or None, shape (M, N // 2), dtype int8, optional
        Packed quantized input for the next layer.
    ascales : torch.Tensor or None, shape (K // G, M), dtype float16/bfloat16 (INT4) or float8_e4m3fn (NVFP4), optional
        Activation scales.
    wscales : torch.Tensor or None, shape (K // G, N), dtype float16/bfloat16 (INT4) or float8_e4m3fn (NVFP4), optional
        Weight scales.
    oscales : torch.Tensor or None, shape (N // G, M), dtype float16/bfloat16 (INT4) or float8_e4m3fn (NVFP4), optional
        Output scales.
    poolout : torch.Tensor or None, optional
        Reserved for future use.
    lora_act_in : torch.Tensor or None, shape (M, R), dtype float32, optional
        LoRA down-projection activations.
    lora_up : torch.Tensor or None, shape (N, R), dtype float16 or bfloat16, optional
        Packed LoRA up-projection weights.
    lora_down : torch.Tensor or None, shape (N, R), dtype float16 or bfloat16, optional
        Packed LoRA down-projection weights for the next layer.
    lora_act_out : torch.Tensor or None, shape (M, R), dtype float32, optional
        Output for LoRA down-projection in the next layer.
    norm_q : torch.Tensor or None, shape (HEAD_DIM,), dtype float16 or bfloat16, optional
        Query RMS normalization.
    norm_k : torch.Tensor or None, shape (HEAD_DIM,), dtype float16 or bfloat16, optional
        Key RMS normalization.
    rotary_emb : torch.Tensor or None, shape (M, HEAD_DIM // 2, 2, 2), dtype float32, optional
        Packed rotary embeddings. For ``rope_mode=1`` this is the simple
        ``[M, HEAD_DIM]`` layout (first half sin, second half cos).
    bias : torch.Tensor or None, shape (N,), dtype float16 or bfloat16, optional
        Bias tensor.
    smooth_factor : torch.Tensor or None, shape (N,), dtype float16 or bfloat16, optional
        Smoothing factor for quantization in the next layer.
    out_vk : torch.Tensor or None, optional
        Used only in SANA. Leave as None.
    out_linearattn : torch.Tensor or None, optional
        Used only in SANA. Leave as None.
    act_unsigned : bool, default=False
        If True, activations are unsigned (e.g., after GeLU, shifted by 0.171875). This is only used for INT4 to enable unsigned INT4 activation quantization for better quantization quality.
    lora_scales : list of float or None, optional
        Per-group LoRA scaling factors (16 channels per group). Defaults to 1.0 per group.
    fuse_silu : bool, default=False
        If True, fuse SiLU activation.
    fp4 : bool, default=False
        If True, use 4-bit floating point quantization (NVFP4).
    alpha : float or None, default=1.0
        Per-tensor scaling factor for NVFP4.
    wcscales : torch.Tensor or None, shape (N,), dtype float8_e4m3fn, optional
        Per-channel scaling for NVFP4.
    out_q : torch.Tensor or None, shape (B, H, M, D), dtype int8, optional
        Packed quantized Q for attention (used in ``nunchaku-fp16`` attention).
    out_k : torch.Tensor or None, shape (B, H, M, D), dtype int8, optional
        Packed quantized K for attention (used in ``nunchaku-fp16`` attention).
    out_v : torch.Tensor or None, shape (B, H, M, D), dtype int8, optional
        Packed quantized V for attention (used in ``nunchaku-fp16`` attention).
    attn_tokens : int, default=0
        Number of attention tokens.
    rope_mode : int, default=0
        0 = interleaved RoPE (existing behavior), 1 = half-split RoPE with the
        simple sin|cos layout.
    layout : W4A4Layout or tuple of (block_m, block_n, num_warps), optional
        W4A4 tile layout used for this launch. Defaults to ``(256, 128, 8)``.

    Returns
    -------
    None
        Results are written in-place to the provided output tensors.

    Notes
    -----
    Notations:

    - M: batch size (input tokens)
    - K: input channels (feature dimension)
    - N: output channels
    - G: group size (64 for INT4, 16 for NVFP4)
    - R: LoRA rank
    - B: batch size for attention
    - H: number of heads
    - D: head dimension
    """
    if lora_scales is None:
        rank = lora_up.shape[1]
        lora_scales = [1.0] * math.ceil(rank / 16)
    if alpha is None:
        alpha = 1.0
    layout_args = coerce_w4a4_layout(layout).as_tuple()
    ops.gemm_w4a4(
        act,
        wgt,
        out,
        qout,
        ascales,
        wscales,
        oscales,
        poolout,
        lora_act_in,
        lora_up,
        lora_down,
        lora_act_out,
        norm_q,
        norm_k,
        rotary_emb,
        bias,
        smooth_factor,
        out_vk,
        out_linearattn,
        act_unsigned,
        lora_scales,
        fuse_silu,
        fp4,
        alpha,
        wcscales,
        out_q,
        out_k,
        out_v,
        attn_tokens,
        rope_mode,
        *layout_args,
    )


def svdq_gemm_w4a4_gated_residual_cuda(
    act: torch.Tensor,
    wgt: torch.Tensor,
    out: torch.Tensor,
    ascales: torch.Tensor,
    wscales: torch.Tensor,
    lora_act_in: torch.Tensor,
    lora_up: torch.Tensor,
    wcscales: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    fp4: bool = True,
    alpha: float | None = 1.0,
    layout: W4A4Layout | tuple[int, int, int] | None = None,
):
    """W4A4 GEMM with the MOSS gated-residual epilogue.

    Computes ``out = residual + gemm(act, wgt) * gate`` in the phase 2 epilogue.
    ``gate`` is a per-sample vector broadcast over tokens.
    """
    if alpha is None:
        alpha = 1.0
    if gate.ndim != 1:
        gate = gate.reshape(-1)
    if not gate.is_contiguous():
        gate = gate.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()

    layout_args = coerce_w4a4_layout(layout).as_tuple()
    ops.gemm_w4a4_gated_residual(
        act,
        wgt,
        out,
        ascales,
        wscales,
        lora_act_in,
        lora_up,
        wcscales,
        residual,
        gate,
        fp4,
        alpha,
        *layout_args,
    )
