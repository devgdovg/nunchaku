"""Unit tests for the W4A4 layout selector (no GPU required)."""

import pytest
from torch import nn

from nunchaku.models.linear import SVDQW4A4Linear
from nunchaku.models.transformers.transformer_mossimage import NunchakuMOSSImageTransformer
from nunchaku.ops.layout import DEFAULT_W4A4_LAYOUT, SUPPORTED_W4A4_LAYOUTS, W4A4Layout, coerce_w4a4_layout


def test_default_layout():
    assert DEFAULT_W4A4_LAYOUT == W4A4Layout(256, 128, 8)
    assert coerce_w4a4_layout(None) is DEFAULT_W4A4_LAYOUT
    assert coerce_w4a4_layout((128, 128, 4)) == W4A4Layout(128, 128, 4)


@pytest.mark.parametrize("layout", SUPPORTED_W4A4_LAYOUTS)
def test_supported_layouts_normalize(layout):
    assert coerce_w4a4_layout(layout) is layout
    assert coerce_w4a4_layout(layout.as_tuple()) == layout


@pytest.mark.parametrize(
    "value",
    [
        (0, 128, 8),
        (256, 128, 0),
        (256, 128, 3),
        (200, 128, 8),
        (256, 96, 8),
        (256, 128, 4),  # not in the compiled dispatch table
    ],
)
def test_invalid_layout_rejected(value):
    with pytest.raises(ValueError):
        coerce_w4a4_layout(value)


def test_invalid_layout_type_rejected():
    with pytest.raises(TypeError):
        coerce_w4a4_layout("256x128x8")


def test_moss_layout_keeps_qkv_block_n_128():
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.ModuleDict(
                {
                    "qkv": SVDQW4A4Linear(16, 16, rank=16, precision="nvfp4"),
                    "o": SVDQW4A4Linear(16, 16, rank=16, precision="nvfp4"),
                }
            )

    dummy = Dummy()
    NunchakuMOSSImageTransformer.set_w4a4_layout(dummy, (128, 64, 4))
    assert dummy.proj["qkv"].layout == W4A4Layout(128, 128, 4)
    assert dummy.proj["o"].layout == W4A4Layout(128, 64, 4)
