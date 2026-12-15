"""Move one masked object in a source photograph with UniPersp."""

import argparse
import gc
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")

import numpy as np
from PIL import Image, ImageOps
import torch

from geometry import SIZE, build_plan, depth_condition, token_map


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="512 x 512 source image")
    parser.add_argument("--mask", type=Path, required=True, help="white object on a black background")
    parser.add_argument("--prompt", required=True, help="motion instruction")
    parser.add_argument("--dx", type=float, required=True, help="horizontal translation in pixels")
    parser.add_argument("--dy", type=float, required=True, help="vertical translation in pixels")
    parser.add_argument("--dz", type=float, default=0.0, help="depth change in metres, positive away")
    parser.add_argument("--scale", type=float, default=1.0, help="uniform size multiplier")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--depth", type=Path, help="optional aligned metric Z depth in a NumPy file")
    parser.add_argument("--assets", type=Path, default=Path(__file__).with_name("assets.local.json"),
                        help="local paths to the inference runtime and weights")
    parser.add_argument("--output", type=Path, required=True, help="destination PNG file")
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("An editing instruction is required")
    if not np.isfinite([args.dx, args.dy, args.dz, args.scale]).all():
        parser.error("All controls must be finite")
    if args.scale <= 0 or not (args.dx or args.dy):
        parser.error("Provide a positive scale and a nonzero translation")
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose a new output filename ending in .png")
    return args


def read_image(path, mode):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.size != (SIZE, SIZE):
            raise ValueError(f"{path} must be {SIZE} x {SIZE} after orientation correction")
        return image.convert(mode)


@torch.no_grad()
def main():
    args = parse_args()
    rgb = read_image(args.image, "RGB")
    mask = np.asarray(read_image(args.mask, "L")) > 127
    if not token_map(mask).any():
        raise ValueError("No foreground survives the 32 x 32 positional grid")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("UniPersp requires a CUDA device with BF16 support")
    if not args.assets.is_file():
        raise FileNotFoundError(f"Set --assets to a local asset manifest. Missing {args.assets}")
    torch.set_num_threads(4)
    from runtime import estimate_depth, load_assets, pipeline
    from inference import render

    assets = load_assets(args.assets)
    if args.depth is None:
        print("Estimating source depth", flush=True)
        depth = estimate_depth(assets, rgb)
        gc.collect()
        torch.cuda.empty_cache()
    else:
        depth = np.load(args.depth, allow_pickle=False)
    depth = np.asarray(depth, dtype=np.float32)
    plan = build_plan(mask, depth, args.dx, args.dy, args.dz, args.scale)
    field, support = depth_condition(mask, depth, plan, assets.depth_ops)
    if not support.any():
        raise ValueError("The target object falls entirely outside the image")
    if not np.isfinite(field).all():
        raise ValueError("The target depth field contains non-finite values")
    pe = np.asarray(assets.depth_ops.to_pefield(field), dtype=np.float32)
    print("Perspective correction", plan["decision"]["reason"], flush=True)
    print("Loading the image editor", flush=True)
    with pipeline(assets) as (pipe, api):
        edited = render(pipe, api, rgb, mask, plan, pe, args.prompt, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        edited.save(stream, format="PNG")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
