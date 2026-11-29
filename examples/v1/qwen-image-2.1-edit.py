import os
import sys

# See qwen-image-2.1.py: keep the example runnable by CI only when a local
# quantized checkpoint and edit image are explicitly provided.
ckpt_path = os.environ.get("QWEN_IMAGE_21_CKPT", "")
edit_image_path = os.environ.get("QWEN_IMAGE_21_EDIT_IMAGE", "")
if not ckpt_path or not os.path.isfile(ckpt_path) or not edit_image_path or not os.path.isfile(edit_image_path):
    print(
        "Set QWEN_IMAGE_21_CKPT and QWEN_IMAGE_21_EDIT_IMAGE to existing files to run "
        "the Qwen Image 2.1 editing example; skipping."
    )
    sys.exit(0)

import torch  # noqa: E402
from diffusers import QwenImage21Pipeline  # noqa: E402
from PIL import Image  # noqa: E402

from nunchaku import NunchakuQwenImage21Transformer2DModel  # noqa: E402
from nunchaku.utils import get_precision  # noqa: E402

if __name__ == "__main__":
    precision = get_precision()
    if precision != "fp4":
        print(f"Qwen Image 2.1 nunchaku inference currently requires nvfp4/Blackwell; detected {precision!r}.")
        sys.exit(0)

    model_path = os.environ.get("QWEN_IMAGE_21_MODEL", "Qwen/Qwen-Image-2.1")
    prompt = os.environ.get(
        "QWEN_IMAGE_21_EDIT_PROMPT",
        "change the text on the sign to read 'Qwen Image 2.1'",
    )
    output_path = os.environ.get("QWEN_IMAGE_21_EDIT_OUTPUT", "qwen-image-2.1-edit-nunchaku.png")
    offload = os.environ.get("QWEN_IMAGE_21_OFFLOAD", "model").strip().lower()
    image = Image.open(edit_image_path).convert("RGB")

    transformer = NunchakuQwenImage21Transformer2DModel.from_pretrained(
        ckpt_path,
        torch_dtype=torch.bfloat16,
        device="cpu",
    )
    pipe = QwenImage21Pipeline.from_pretrained(
        model_path,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
    )
    if offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        raise ValueError("QWEN_IMAGE_21_OFFLOAD must be 'sequential' or 'model'")

    result = pipe(
        prompt=prompt,
        image=image,
        num_inference_steps=25,
        use_kv_cache=True,
        generator=torch.Generator().manual_seed(12345),
    ).images[0]
    result.save(output_path)
    print(f"saved {output_path}")
