"""Validate the repacked BLOCK_N=64 checkpoint against the original BLOCK_N=128 checkpoint."""

import os
from pathlib import Path

import pytest
import torch

from nunchaku import NunchakuMOSSImageTransformer
from nunchaku.ops.layout import SUPPORTED_W4A4_LAYOUTS
from nunchaku.utils import get_precision

ckpt_path = os.environ.get("MOSS_IMAGE_CKPT", "")
ckpt_n64_path = os.environ.get("MOSS_IMAGE_CKPT_N64", "")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the W4A4 kernel"),
    pytest.mark.skipif(
        not ckpt_path or not Path(ckpt_path).is_file(),
        reason="set MOSS_IMAGE_CKPT to the original quantized MOSS-Image-SFT safetensors file",
    ),
    pytest.mark.skipif(
        not ckpt_n64_path or not Path(ckpt_n64_path).is_file(),
        reason="set MOSS_IMAGE_CKPT_N64 to a BLOCK_N=64 repacked MOSS-Image-SFT safetensors file",
    ),
]


def _check(tag, actual, expected, atol, rtol):
    diff = (actual.float() - expected.float()).abs()
    print(
        f"{tag}: max_abs_diff={diff.max().item():.6f}, mean_abs_diff={diff.mean().item():.6f}, "
        f"max_abs_value={expected.float().abs().max().item():.6f}"
    )
    torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)


def test_moss_block_n64_matches_original_ckpt():
    if get_precision() != "fp4":
        pytest.skip("MOSS layout validation currently requires nvfp4/Blackwell")

    seq_lens = [int(item) for item in os.environ.get("MOSS_LAYOUT_SEQ_LENS", "1024,1088").split(",")]
    bf16_eps = torch.finfo(torch.bfloat16).eps
    atol = float(os.environ.get("MOSS_LAYOUT_ATOL", str(16 * bf16_eps)))
    rtol = float(os.environ.get("MOSS_LAYOUT_RTOL", "0.01"))
    n64_layouts = tuple(layout for layout in SUPPORTED_W4A4_LAYOUTS if layout.block_n == 64)
    baseline_layout = SUPPORTED_W4A4_LAYOUTS[0]

    torch.manual_seed(0)
    reference_model = NunchakuMOSSImageTransformer.from_pretrained(
        ckpt_path,
        torch_dtype=torch.bfloat16,
        device="cuda",
    )
    dim = reference_model.config.dim
    ffn_dim = reference_model.config.ffn_dim
    head_dim = dim // reference_model.config.num_heads
    inputs = {}
    for seq_len in seq_lens:
        inputs[seq_len] = {
            "y": torch.randn(1, seq_len, dim, device="cuda", dtype=torch.bfloat16),
            "attn": torch.randn(1, seq_len, dim, device="cuda", dtype=torch.bfloat16),
            "residual": torch.randn(1, seq_len, dim, device="cuda", dtype=torch.bfloat16),
            "gate": torch.randn(1, 1, dim, device="cuda", dtype=torch.bfloat16),
            "ffn_in": torch.randn(1, seq_len, ffn_dim, device="cuda", dtype=torch.bfloat16),
            "rope": torch.cat(
                (
                    torch.rand(1, seq_len, head_dim // 2, device="cuda", dtype=torch.float32),
                    torch.rand(1, seq_len, head_dim // 2, device="cuda", dtype=torch.float32),
                ),
                dim=-1,
            ),
        }

    def collect(model, layout):
        model.set_w4a4_layout(layout)
        block = model.layers[0]
        text_block = model.text_embedder.blocks[0]
        out = {}
        for seq_len, item in inputs.items():
            with torch.no_grad():
                out[seq_len] = {
                    "qkv_fused": block._qkv_fused(item["y"], item["rope"]).cpu(),
                    "qkv_plain": block.proj["qkv"](item["y"]).cpu(),
                    "o": block.proj["o"](item["attn"], residual=item["residual"], gate=item["gate"]).cpu(),
                    "up_gate": block.proj["ffn_up_gate"](item["y"]).cpu(),
                    "down": block.proj["ffn_down"](item["ffn_in"]).cpu(),
                    "text_qkv": text_block._qkv_fused(item["y"], item["rope"]).cpu(),
                    "text_proj": text_block.proj(item["y"]).cpu(),
                    "text_up_gate": text_block.ffn_up_gate(item["y"]).cpu(),
                    "text_down": text_block.ffn_down(item["ffn_in"]).cpu(),
                }
        return out

    reference = collect(reference_model, baseline_layout)
    del reference_model
    torch.cuda.empty_cache()

    converted_model = NunchakuMOSSImageTransformer.from_pretrained(
        ckpt_n64_path,
        torch_dtype=torch.bfloat16,
        device="cuda",
    )
    block = converted_model.layers[0]
    text_block = converted_model.text_embedder.blocks[0]
    for layout in n64_layouts:
        converted_model.set_w4a4_layout(layout)
        assert block.proj["qkv"].layout.block_n == 128
        assert block.proj["o"].layout.block_n == 64
        assert text_block.qkv.layout.block_n == 128
        assert text_block.ffn_down.layout.block_n == 64

        actual = collect(converted_model, layout)
        for seq_len in seq_lens:
            for name in reference[seq_len]:
                _check(
                    f"seq_len={seq_len} layout={layout.as_tuple()} {name}",
                    actual[seq_len][name],
                    reference[seq_len][name],
                    atol,
                    rtol,
                )

    converted_model.set_w4a4_layout(n64_layouts[0])
