"""Compare MOSS block outputs across the compiled BLOCK_M tile layouts."""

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


def test_moss_block_outputs_across_block_m_layouts():
    if get_precision() != "fp4":
        pytest.skip("MOSS layout validation currently requires nvfp4/Blackwell")

    seq_lens = [int(item) for item in os.environ.get("MOSS_LAYOUT_SEQ_LENS", "1024,1088").split(",")]
    bf16_eps = torch.finfo(torch.bfloat16).eps
    atol = float(os.environ.get("MOSS_LAYOUT_ATOL", str(4 * bf16_eps)))
    rtol = float(os.environ.get("MOSS_LAYOUT_RTOL", "0.02"))

    torch.manual_seed(0)
    transformer = NunchakuMOSSImageTransformer.from_pretrained(
        ckpt_path,
        torch_dtype=torch.bfloat16,
        device="cuda",
    )
    block = transformer.layers[0]
    dim = transformer.config.dim
    head_dim = dim // transformer.config.num_heads

    baseline_layout = SUPPORTED_W4A4_LAYOUTS[0]
    transformer.set_w4a4_layout(baseline_layout)

    for seq_len in seq_lens:
        x = torch.randn(1, seq_len, dim, device="cuda", dtype=torch.bfloat16)
        modulation = torch.randn(1, 6, dim, device="cuda", dtype=torch.bfloat16)
        sin = torch.rand(1, seq_len, head_dim // 2, device="cuda", dtype=torch.float32)
        cos = torch.rand(1, seq_len, head_dim // 2, device="cuda", dtype=torch.float32)
        rope = torch.cat((sin, cos), dim=-1)

        transformer.set_w4a4_layout(baseline_layout)
        with torch.no_grad():
            reference = block(x, rope, modulation)

        for layout in SUPPORTED_W4A4_LAYOUTS[1:]:
            transformer.set_w4a4_layout(layout)
            with torch.no_grad():
                actual = block(x, rope, modulation)
            diff = (actual.float() - reference.float()).abs()
            print(
                f"seq_len={seq_len} layout={layout.as_tuple()}: "
                f"max_abs_diff={diff.max().item():.6f}, mean_abs_diff={diff.mean().item():.6f}, "
                f"max_abs_value={reference.float().abs().max().item():.6f}"
            )
            torch.testing.assert_close(actual.float(), reference.float(), atol=atol, rtol=rtol)

    transformer.set_w4a4_layout(baseline_layout)
