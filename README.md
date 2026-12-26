<h1 align="center">UniPersp</h1>
<p align="center">
  <strong>Single-Image Object Relocation via Unified Geometry and Perspective Correction</strong><br>
  Honggang Zhao &nbsp;·&nbsp; Yi-jun Yang &nbsp;·&nbsp; Wei Zeng<br>
  Xi’an Jiaotong University
</p>
<p align="center">
  <a href="https://haizhu12.github.io/UniPersp/"><strong>Project page</strong></a> &nbsp;·&nbsp;
  <a href="https://haizhu12.github.io/UniPersp/#video"><strong>Watch video</strong></a> &nbsp;·&nbsp;
  <a href="#qualitative-results">11 examples</a> &nbsp;·&nbsp;
  <a href="#framework">Method</a> &nbsp;·&nbsp;
  <a href="#quick-check">Quick start</a> &nbsp;·&nbsp;
  <a href="https://github.com/haizhu12/UniPersp/releases/tag/V1">V1 release</a>
</p>

<a href="https://haizhu12.github.io/UniPersp/#video">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="project/poster.jpg">
    <img src="project/preview.webp" width="100%" alt="Eleven side-by-side comparisons of source images and UniPersp edits. Open the video walkthrough.">
  </picture>
</a>
<p align="center">
  <a href="https://haizhu12.github.io/UniPersp/#examples">Compare with the slider</a> &nbsp;·&nbsp;
  <a href="https://haizhu12.github.io/UniPersp/project/unipersp.mp4">Open MP4 (1080p, 38.5 s)</a>
</p>

UniPersp moves a masked object in a single image. You specify the displacement, scale, and depth change. UniPersp uses one geometric transform to guide both depth and appearance, and adjusts local perspective when the source depth supports it. The editor uses frozen weights.

## Qualitative results

The video presents **11 individual image edits**. Each pair below shows the original 512 × 512 input and output files. Scale factors indicate the requested scale.

### Relocation in photographs

<table>
  <tr><th width="25%">Source</th><th width="25%">UniPersp</th><th width="25%">Source</th><th width="25%">UniPersp</th></tr>
  <tr>
    <td><img src="figures/078-frame-source.png" alt="Wooden frame on the left of a sunlit table" width="100%"></td>
    <td><img src="figures/078-frame-unipersp.png" alt="Frame partly hidden by the toy on the right" width="100%"></td>
    <td><img src="figures/144-bust-source.png" alt="Bust behind the plant pot" width="100%"></td>
    <td><img src="figures/144-bust-unipersp.png" alt="A larger bust in front of the pot" width="100%"></td>
  </tr>
  <tr>
    <td colspan="2" align="center">Frame behind the toy · 1.00×</td>
    <td colspan="2" align="center">Bust in front of the pot · 1.18×</td>
  </tr>
  <tr>
    <td><img src="figures/090-tripod-source.png" alt="Tripod on the left of a yellow tabletop" width="100%"></td>
    <td><img src="figures/090-tripod-unipersp.png" alt="A larger tripod to the right of the picture frame" width="100%"></td>
    <td><img src="figures/174-dish-source.png" alt="Small dish to the right of a red bottle" width="100%"></td>
    <td><img src="figures/174-dish-unipersp.png" alt="Dish partly hidden on the left of the bottle" width="100%"></td>
  </tr>
  <tr>
    <td colspan="2" align="center">Tripod to the right · 1.20×</td>
    <td colspan="2" align="center">Dish behind the bottle · 0.68×</td>
  </tr>
</table>

These [ObjMove-A](https://huggingface.co/datasets/Andyx/ObjectMover-Benchmark) examples (078, 144, 090, 174) use seed 123 and 40 sampling steps.

### Relocation at the original scale

The top row shows the source photographs. The bottom row shows the UniPersp results. Look at the exposed pattern on the mat, the reflection on the table, and the overlap between the bottle and the can.

<table>
  <tr><th width="33%">Jar on a mat</th><th width="33%">Carton on a reflective table</th><th width="33%">Bottle in front of a can</th></tr>
  <tr>
    <td><img src="figures/111-jar-source.png" alt="Jar on the left of a printed mat" width="100%"></td>
    <td><img src="figures/063-carton-source.png" alt="White carton to the left of a bottle" width="100%"></td>
    <td><img src="figures/142-pump-source.png" alt="Pump bottle on the left of the counter" width="100%"></td>
  </tr>
  <tr>
    <td><img src="figures/111-jar-unipersp.png" alt="Jar farther right on the mat" width="100%"></td>
    <td><img src="figures/063-carton-unipersp.png" alt="Carton between a bottle and a glass" width="100%"></td>
    <td><img src="figures/142-pump-unipersp.png" alt="Pump bottle in front of a can" width="100%"></td>
  </tr>
</table>

From left to right, the examples are R111, R063, and R142 from ObjMove-A (seeds 789, 789, and 123). The requested scale is 1.00× throughout.

### Matched scenes with and without occlusion

<table>
  <tr><th width="25%">Source</th><th width="25%">UniPersp</th><th width="25%">Source</th><th width="25%">UniPersp</th></tr>
  <tr>
    <td><img src="figures/061-train-source.png" alt="Small toy train at the back left" width="100%"></td>
    <td><img src="figures/061-train-unipersp.png" alt="Larger toy train in the foreground" width="100%"></td>
    <td><img src="figures/062-train-rail-source.png" alt="Train on the left and railing on the right" width="100%"></td>
    <td><img src="figures/062-train-rail-unipersp.png" alt="Train partly hidden by the railing" width="100%"></td>
  </tr>
  <tr>
    <td colspan="2" align="center">Train · Open view · 1.25×</td>
    <td colspan="2" align="center">Train · Railing · 1.25×</td>
  </tr>
  <tr>
    <td><img src="figures/041-seat-source.png" alt="Swing seat in the foreground" width="100%"></td>
    <td><img src="figures/041-seat-unipersp.png" alt="Smaller swing seat farther back" width="100%"></td>
    <td><img src="figures/042-seat-panel-source.png" alt="Swing seat and a foreground panel" width="100%"></td>
    <td><img src="figures/042-seat-panel-unipersp.png" alt="Seat partly hidden by the panel" width="100%"></td>
  </tr>
  <tr>
    <td colspan="2" align="center">Seat · Open view · 0.75×</td>
    <td colspan="2" align="center">Seat · Panel · 0.75×</td>
  </tr>
</table>

These rendered T-Edit scenes use objects from Google Scanned Objects. Within each row, the right-hand pair adds an obstacle while keeping the motion fixed. The toy train moves closer (T061 and T062, seed 123). The swing seat moves farther away (T041 and T042, seed 456). In both seat examples, the estimated local correction falls below the one-pixel threshold, so UniPersp uses the global transform.

## Framework

[Watch the 3D method walkthrough (4 min)](https://haizhu12.github.io/UniPersp/#method-video) · [Download MP4](https://haizhu12.github.io/UniPersp/project/method.mp4?v=4cc9cb39ca)

![UniPersp maps a single geometric transform to depth projection and continuous token positions, with adaptive perspective correction](figures/unipersp.png)

1. **[Continuous positions](geometry.py#L190-L207).** A common pixel-space transform maps token centers to continuous positions. Even a shift smaller than one token stride changes the rotary phases.
2. **[Adaptive perspective correction](geometry.py#L28-L128).** A local depth fit estimates the change in shape. UniPersp removes translation and uniform scale from the correction and attenuates it when the geometry is unreliable.
3. **[Coordinated depth and appearance](inference.py#L40-L60).** Depth projection resolves visibility. Token positions guide appearance under the same transform.

## Quick check

[Installation](#installation) · [Model assets](#model-assets) · [Run an edit](#run-an-edit) · [Validation](#validation) · [Troubleshooting](#troubleshooting)

**[V1](https://github.com/haizhu12/UniPersp/releases/tag/V1)** provides single-image inference with frozen weights. It takes a 512 × 512 image and an aligned mask and writes one RGB PNG. You can provide metric depth or estimate it from the source. No target photograph, clean background plate, or additional training is required.

Clone the tagged version. Run the examples in PowerShell from the checkout root. The project page and gallery are on the main branch.

```powershell
git clone --branch V1 --depth 1 https://github.com/haizhu12/UniPersp.git
Set-Location UniPersp
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install --upgrade pip
```

If the Windows launcher cannot find Python 3.12, substitute the path to your Python 3.12 executable for `py -3.12` when creating the environment.

If you only want to inspect the geometry, install the following CPU dependencies. For GPU editing, use [Installation](#installation) instead. The check below works with either environment.

```powershell
& $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
& $py -m pip install numpy==2.4.4 opencv-python==4.13.0.92 Pillow==12.2.0
```

This small test uses a synthetic square with a known depth gradient. It exercises the perspective correction and the fallback on flat depth. It needs no weights, runtime checkout, or input files.

```powershell
@'
import numpy as np
from geometry import build_plan, token_grid

mask = np.zeros((512, 512), dtype=bool)
mask[216:297, 216:297] = True
depth = 4.5 - (np.indices(mask.shape)[1] - 256) / 80.0
plan = build_plan(mask, depth, dx=45, dy=0, dz=0, scale=1)
assert plan["decision"]["enabled"]
np.testing.assert_allclose(plan["matrix"], [[33/32, 0, 37], [0, 31/32, 8]], atol=1e-9)
flat = build_plan(mask, np.full(mask.shape, 4.5), 45, 0, 0, 1)
assert not flat["decision"]["enabled"]
np.testing.assert_allclose(flat["matrix"], [[1, 0, 45], [0, 1, 0]], atol=1e-9)
x, y = token_grid(flat)
assert (x[16, 16].item(), y[16, 16].item()) == (16 + 45 / 16, 16)
print("UniPersp geometry OK")
'@ | & $py -
```

## Installation

The reference configuration uses Windows, Python 3.12, PyTorch 2.11 with CUDA 12.8, an NVIDIA RTX 4090 with 24 GB of VRAM, and 48 GB of system RAM. Minimum memory requirements have not been measured. Allow about **60 GB for weights alone** plus room for Python packages, sources, and temporary downloads. Local SSD storage is recommended.

Use a fresh virtual environment for GPU inference. If you installed the CPU-only wheel above, replace it with the CUDA build. The following commands use the `$py` variable from the checkout step.

```powershell
& $py -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()"
& $py .\unipersp.py --help
```

The runner uses BF16 computation and FP8 storage for resident transformer weights. It binds a positional update function in the external runtime during sampling. Use one editing process per GPU and keep the pinned runtime isolated from other installations of DiffSynth.

## Model assets

V1 contains the inference code. Download the external source trees and weights separately. The following revisions match the research environment.

| Asset | Source | Local path |
|---|---|---|
| Editing runtime, including the paired DiffSynth code | [RoPEMover at `7bf27db`](https://github.com/ipekoztas/RoPEMover/tree/7bf27db12f6b718990dadcba48f57676c9fb03a8) | `assets/runtime/` |
| Base image editor | [Qwen-Image-Edit-2511 at `6f3ccc0`](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) | `assets/base/` |
| Motion LoRA | [RoPEMover weights at `bffc524`](https://huggingface.co/ipekoztas/RoPEMover/tree/bffc524bf568340745e994b83b176c05ff45f71d) | `assets/ropemover_qwen_image_edit_2511_lora.safetensors` |
| Optional depth estimator source | [MoGe at `085eb03`](https://github.com/microsoft/MoGe/tree/085eb036a49278290eb3d00e8d0d7b53b0fce8dc) | `assets/depth_source/` |
| Optional metric depth model | [MoGe-2 ViT-L at `645fabb`](https://huggingface.co/microsoft/moge-2-vitl-normal/tree/645fabb53d03bef4aba84af20855c47b5dc0fe50) | `assets/model.pt` |

### Download the editor

Start with a new `assets` directory or point the manifest below at an existing installation. The source directory must contain both `ropemover/` and `diffsynth/`. Keep their original layout.

```powershell
New-Item -ItemType Directory -Force -Path .\assets | Out-Null
git clone --no-checkout https://github.com/ipekoztas/RoPEMover.git .\assets\runtime
git -C .\assets\runtime checkout --detach 7bf27db12f6b718990dadcba48f57676c9fb03a8
@'
from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download(
    "Qwen/Qwen-Image-Edit-2511",
    revision="6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
    local_dir="assets/base",
    allow_patterns=[
        "tokenizer/*", "processor/*", "transformer/*.safetensors",
        "text_encoder/*.safetensors", "vae/*.safetensors",
    ],
    max_workers=2,
)
hf_hub_download(
    "ipekoztas/RoPEMover",
    "ropemover_qwen_image_edit_2511_lora.safetensors",
    revision="bffc524bf568340745e994b83b176c05ff45f71d",
    local_dir="assets",
)
'@ | & $py -
```

The base directory must contain `tokenizer/`, `processor/`, and exactly ten tensor files across `transformer/` (5), `text_encoder/` (4), and `vae/` (1).

### Choose a depth source

**Automatic depth** uses the following source checkout, geometry dependency, and checkpoint.

```powershell
git clone --no-checkout https://github.com/microsoft/MoGe.git .\assets\depth_source
git -C .\assets\depth_source checkout --detach 085eb036a49278290eb3d00e8d0d7b53b0fce8dc
& $py -m pip install "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
& $py -c "from huggingface_hub import hf_hub_download; hf_hub_download('microsoft/moge-2-vitl-normal', 'model.pt', revision='645fabb53d03bef4aba84af20855c47b5dc0fe50', local_dir='assets')"
```

**Precomputed depth** skips this section's downloads. Pass `--depth depth.npy` and remove both `depth_source` and `depth_weights` from the manifest. Supply a numeric array with shape `(512, 512)` containing finite, positive camera-axis depths in metres, aligned with the source after orientation correction. A normalized grayscale image or inverse-depth array will give incorrect geometry.

### Configure local paths

Save this example as `assets.local.json` next to `unipersp.py`. The manifest is local and ignored by Git.

```json
{
  "runtime": "assets/runtime",
  "base": "assets/base",
  "adapter": "assets/ropemover_qwen_image_edit_2511_lora.safetensors",
  "depth_source": "assets/depth_source",
  "depth_weights": "assets/model.pt"
}
```

Paths are absolute or relative to the manifest. The optional `shards` key can point to another storage root containing `transformer/`, `text_encoder/`, and `vae/`. The tokenizer and processor always come from `base`. The optional `python_paths` list adds local dependency directories to the import path. Use trusted source trees and checkpoints. The editor reads local assets during inference.

## Run an edit

Prepare `source.png` and `mask.png` with identical orientation and cropping. Both must be 512 × 512 after EXIF orientation correction. Use a white foreground on a black background. The mask is converted to grayscale and thresholded at values greater than 127. Keep some visible background outside the mask.

This example moves the object 140 pixels right and 12 pixels up. It increases the camera-axis distance by 0.4 metres and reduces the requested size to 90% of the original.

```powershell
$move = @(
    '--image', 'source.png',
    '--mask', 'mask.png',
    '--prompt', 'Move the object to the right and slightly farther away.',
    '--dx', '140', '--dy', '-12',
    '--dz', '0.4', '--scale', '0.90',
    '--seed', '123'
)
& $py -B .\unipersp.py @move --output .\output\edited.png
```

For an aligned depth map, reuse the motion arguments with a different output path.

```powershell
& $py -B .\unipersp.py @move --depth .\depth.npy --assets .\assets.local.json --output .\output\with_depth.png
```

The program prints the perspective decision before loading the editor, reports progress every ten denoising steps, and creates missing output directories. It refuses to overwrite a file. A successful run ends with `Saved` followed by the PNG path.

### Command-line reference

| Argument | Meaning | Default |
|---|---|---|
| `--image` | Source photograph, converted to RGB | Required |
| `--mask` | Aligned foreground mask | Required |
| `--prompt` | Nonempty instruction consistent with the numeric controls | Required |
| `--dx` | Horizontal displacement in pixels, positive to the right | Required |
| `--dy` | Vertical displacement in pixels, positive downwards | Required |
| `--dz` | Depth change in metres, positive away from the camera | `0` |
| `--scale` | Positive uniform scale about the source bounding-box center | `1` |
| `--depth` | Aligned metric depth array in `.npy` format | Estimate with MoGe-2 |
| `--seed` | Integer seed for the initial latent noise | `123` |
| `--assets` | JSON file with local asset paths | `assets.local.json` beside the script |
| `--output` | New PNG file | Required |

At least one of `--dx` and `--dy` must be nonzero. Fractional translations are supported. Scale and depth are independent controls. For example, `--dz 0.4` changes depth ordering and the perspective estimate. Use `--scale` separately to request a smaller projected size. Choose a depth change that keeps the object in front of the camera.

## Validation

The CPU check verifies the expected affine map on a sloped square and confirms that a flat depth map preserves the requested translation. A 45-pixel shift moves a token by exactly 2.8125 grid units.

The V1 geometry port was also checked against the full research implementation on 18 real-image inputs. The affine maps, projected support, depth fields, token grids, and sampled embedding updates agreed for all 18 inputs. The correction was enabled for 6 cases and fell back to the global map for 12. These comparisons measure consistency between implementations. They do not measure image quality.

On an RTX 4090, the V1 command-line editor processed ObjMove-A sample 107 with automatic depth estimation, seed 123, and all 40 sampling steps. The resulting 512 × 512 PNG matched the archived full-model output byte for byte. This is a single-case regression check. Hardware and software differences may affect reproducibility.

### Scope and limitations

- V1 handles one object at a time. It supports translation and scale with a local first-order correction. It has no independent rotation or camera control.
- Thin parts can disappear when the mask is sampled on the token grid. Occlusion boundaries, large viewpoint changes, reflections, and previously hidden surfaces remain difficult.
- A single plane cannot describe every face of a complex object. The reliability test can suppress a useful correction or retain an imperfect one.
- This checkout includes inference code and selected examples. Training code, the complete benchmark, machine-specific configuration, model weights, and experiment archives are excluded.

## Troubleshooting

| Symptom | What to check |
|---|---|
| No foreground survives the grid | Confirm the mask polarity and alignment. The sampled foreground must contain at least one token. |
| No clean background | Leave valid background pixels beyond the three-pixel expansion of the source mask. |
| Target falls outside the frame | Reduce the requested displacement or scale. At least part of the projection must remain in frame. |
| `flat_plane` or `subpixel_rms` | The proposed shape change was negligible. The requested translation and scale still apply. |
| `ill_conditioned_plane`, `unstable_support`, `no_shape_residual`, or `degenerate_transform` | The geometry did not pass a fit, projection, or stability check. Inspect foreground coverage and depth units. |
| Runtime package, hook, or adapter errors | Check the pinned source revision, directory layout, and adapter file. Use a fresh environment if another DiffSynth package was already imported. |
| Weight-loading errors | Verify the 5/4/1 shard counts and the tokenizer and processor directories. Ensure the downloads are complete. |
| GPU or host memory pressure | Stop competing jobs. The first 47 of 60 transformer blocks use resident FP8 weights. The remaining blocks stream through pinned host memory. |
| Output file already exists | Select a new `--output` path for every run. |

## Repository layout

| File | Role |
|---|---|
| [unipersp.py](unipersp.py) | Command-line interface, input validation, depth selection, and PNG output |
| [geometry.py](geometry.py) | Robust depth fit, reliability, residual projection, visibility, and continuous positional updates |
| [runtime.py](runtime.py) | Asset resolution, model loading, LoRA attachment, and weight streaming |
| [inference.py](inference.py) | Image and prompt conditioning, guided denoising, and decoding |
| [requirements.txt](requirements.txt) | Python package requirements |
| [figures/](figures/) | Paper overview and unmodified source and output images for the gallery |
| [index.html](index.html) and [project/](project/) | Project page, interactive comparisons, and video |

## Acknowledgments

UniPersp builds on [RoPEMover](https://github.com/ipekoztas/RoPEMover) and its [depth-aware relocation method](https://arxiv.org/abs/2606.27332). The frozen image editor is [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511), and automatic depth estimation uses [MoGe-2](https://github.com/microsoft/MoGe). The real-image checks use the ObjMove-A subset of [ObjectMover-Benchmark](https://huggingface.co/datasets/Andyx/ObjectMover-Benchmark). Refer to the respective projects for citations, licenses, and terms of use.
