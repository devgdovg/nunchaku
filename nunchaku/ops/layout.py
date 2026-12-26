"""W4A4 tile layout selection shared by the Python wrappers and model modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class W4A4Layout:
    """Tile layout for the SVDQ W4A4 kernels.

    Parameters
    ----------
    block_m : int, default=256
        Number of tokens processed by one CTA in the M direction.
    block_n : int, default=128
        Number of output/input channels processed by one CTA in the N direction.
        Note: qkv projections with half-split RoPE require ``block_n`` to be a
        multiple of 128 and cannot use the ``block_n=64`` layouts.
    num_warps : int, default=8
        Number of warps per CTA. The kernel requires ``block_m / num_warps`` to
        be a multiple of 32 for the current W4A4 implementation.
    """

    block_m: int = 256
    block_n: int = 128
    num_warps: int = 8

    def __post_init__(self) -> None:
        for name in ("block_m", "block_n", "num_warps"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.block_m % self.num_warps:
            raise ValueError(f"block_m ({self.block_m}) must be divisible by num_warps ({self.num_warps})")
        if (self.block_m // self.num_warps) % 32:
            raise ValueError(
                f"block_m / num_warps ({self.block_m // self.num_warps}) must be a multiple of 32"
            )
        if self.block_n % 32:
            raise ValueError(f"block_n ({self.block_n}) must be a multiple of 32")

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.block_m, self.block_n, self.num_warps)


DEFAULT_W4A4_LAYOUT = W4A4Layout()

# Keep this list in sync with invoke_launch() in src/kernels/zgemm/gemm_w4a4.cu.
SUPPORTED_W4A4_LAYOUTS: tuple[W4A4Layout, ...] = (
    W4A4Layout(block_m=256, block_n=128, num_warps=8),
    W4A4Layout(block_m=128, block_n=128, num_warps=4),
    W4A4Layout(block_m=64, block_n=128, num_warps=2),
    W4A4Layout(block_m=256, block_n=64, num_warps=8),
    W4A4Layout(block_m=128, block_n=64, num_warps=4),
    W4A4Layout(block_m=64, block_n=64, num_warps=2),
)


def coerce_w4a4_layout(layout: W4A4Layout | tuple[int, int, int] | None) -> W4A4Layout:
    """Normalize and validate a layout selector."""

    if layout is None:
        return DEFAULT_W4A4_LAYOUT
    if isinstance(layout, W4A4Layout):
        candidate = layout
    elif isinstance(layout, (tuple, list)) and len(layout) == 3:
        candidate = W4A4Layout(*layout)
    else:
        raise TypeError(f"layout must be a W4A4Layout, a 3-tuple, or None, got {layout!r}")
    if candidate not in SUPPORTED_W4A4_LAYOUTS:
        raise ValueError(
            f"unsupported W4A4 layout {candidate.as_tuple()}; supported layouts: "
            f"{[item.as_tuple() for item in SUPPORTED_W4A4_LAYOUTS]}"
        )
    return candidate
