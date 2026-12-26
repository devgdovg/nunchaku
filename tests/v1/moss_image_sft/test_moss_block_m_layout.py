"""Compare MOSS projection outputs across the compiled BLOCK_M tile layouts.

Layout changes alter the block schedule used by op1's atomic LoRA-down
reduction, which can introduce tiny FP32 ordering differences.  Comparing a
full block with random modulation/rope amplifies those differences through
attention and FFN; the project-level comparisons below keep the inputs fixed
and are the correctness gate for BLOCK_M layout changes.
"""

import os
from pathlib import Path

import pytest
import torch

from nunchaku import NunchakuMOSSImageTransformer
from nunchaku.ops.layout import SUPPORTED_W4A4_LAYOUTS
from nunchaku.utils import get_precision

ckpt_path = os.environ.get("MOSS_IMAGE_CKPT", "")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the W4A4 kernel"),
    pytest.mark.skipif(
        not ckpt_path or not Path(ckpt_path).is_file(),
        reason="set MOSS_IMAGE_CKPT to a quantized MOSS-Image-SFT safetensors file",
    ),
]


def _check(tag, actual, expected, atol, rtol):
    diff = (actual.float() - expected.float()).abs()
    print(
        f"{tag}: max_abs_diff={diff.max().item():.6f}, mean_abs_diff={diff.mean().item():.6f}, "
        f"max_abs_value={expected.float().abs().max().item():.6f}"
    )
    torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)


def test_moss_projections_across_block_m_layouts():
    if get_precision() != "fp4":
        pytest.skip("MOSS layout validation currently requires nvfp4/Blackwell")

    seq_lens = [int(item) for item in os.environ.get("MOSS_LAYOUT_SEQ_LENS", "1024,1088").split(",")]
    bf16_eps = torch.finfo(torch.bfloat16).eps
    atol = float(os.environ.get("MOSS_LAYOUT_ATOL", str(16 * bf16_eps)))
    rtol = float(os.environ.get("MOSS_LAYOUT_RTOL", "0.01"))

    torch.manual_seed(0)
    transformer = NunchakuMOSSImageTransformer.from_pretrained(
        ckpt_path,
        torch_dtype=torch.bfloat16,
        device="cuda",
    )
    block = transformer.layers[0]
    text_block = transformer.text_embedder.blocks[0]
    dim = transformer.config.dim
    ffn_dim = transformer.config.ffn_dim
    head_dim = dim // transformer.config.num_heads

    # The original checkpoint is packed with warp_n=128, so this test only
    # exercises the BLOCK_N=128 layout family.
    block_m_layouts = tuple(layout for layout in SUPPORTED_W4A4_LAYOUTS if layout.block_n == 128)

    baseline_layout = block_m_layouts[0]

    for seq_len in seq_lens:
        y = torch.randn(1, seq_len, dim, device="cuda", dtype=torch.bfloat16)
        attn = torch.randn(1, seq_len, dim, device="cuda", dtype=torch.bfloat16)
        residual = torch.randn(1, seq_len, dim, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(1, 1, dim, device="cuda", dtype=torch.bfloat16)
        ffn_in = torch.randn(1, seq_len, ffn_dim, device="cuda", dtype=torch.bfloat16)
        sin = torch.rand(1, seq_len, head_dim // 2, device="cuda", dtype=torch.float32)
        cos = torch.rand(1, seq_len, head_dim // 2, device="cuda", dtype=torch.float32)
        rope = torch.cat((sin, cos), dim=-1)

        def collect(layout):
            transformer.set_w4a4_layout(layout)
            with torch.no_grad():
                qkv_fused = block._qkv_fused(y, rope)
                qkv_plain = block.proj["qkv"](y)
                o = block.proj["o"](attn, residual=residual, gate=gate)
                up_gate = block.proj["ffn_up_gate"](y)
                down = block.proj["ffn_down"](ffn_in)
                text_qkv = text_block._qkv_fused(y, rope)
                text_proj = text_block.proj(y)
                text_up_gate = text_block.ffn_up_gate(y)
                text_down = text_block.ffn_down(ffn_in)
            return {
                "qkv_fused": qkv_fused,
                "qkv_plain": qkv_plain,
                "o": o,
                "up_gate": up_gate,
                "down": down,
                "text_qkv": text_qkv,
                "text_proj": text_proj,
                "text_up_gate": text_up_gate,
                "text_down": text_down,
            }

        reference = collect(baseline_layout)
        for layout in block_m_layouts[1:]:
            actual = collect(layout)
            for name, expected in reference.items():
                _check(f"seq_len={seq_len} layout={layout.as_tuple()} {name}", actual[name], expected, atol, rtol)

    transformer.set_w4a4_layout(baseline_layout)
