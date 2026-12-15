# UniPersp

**Single-image object relocation with unified geometry and adaptive perspective correction**

Move one masked object in a photograph with a text instruction, a pixel displacement, a scale, and a change in depth. UniPersp uses the same geometric map for depth projection and spatial position encoding. When the object's depth varies reliably across its surface, a bounded correction changes its local shape while preserving the requested global motion on the source mask.

**[V1](https://github.com/haizhu12/UniPersp/releases/tag/V1)** provides single-image inference with frozen weights. It takes a 512 × 512 image and an aligned mask and writes one RGB PNG. You can provide metric depth or estimate it from the source. No target photograph, clean background plate, or additional training is required.

[Quick check](#quick-check) · [Installation](#installation) · [Model assets](#model-assets) · [Run an edit](#run-an-edit) · [Method](#method) · [Validation](#validation) · [Troubleshooting](#troubleshooting)

```mermaid
flowchart TB
    S["Image and mask"] --> C["Image and prompt encoding"]
    P["Text instruction"] --> C
    S --> D["Source depth and mask"]
    U["Motion controls"] --> G["Global motion"]
    D --> G
    U --> R["Adaptive perspective residual"]
    D --> R
    G --> T["Shared transform"]
    R --> T
    T --> Z["Depth projection and visibility"]
    D --> Z
    U --> Z
    T --> W["Continuous token positions"]
    Z --> A["Depth at token locations"]
    W --> A
    C --> F["Frozen diffusion transformer"]
    Z --> F
    W --> F
    A --> F
    F --> O["Edited image"]
```

## Quick check

Clone the tagged version. Run the examples in PowerShell from the checkout root. Use an account with access to the repository.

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
from geometry import build_plan

mask = np.zeros((512, 512), dtype=bool)
mask[216:297, 216:297] = True
depth = 4.5 - (np.indices(mask.shape)[1] - 256) / 80.0
plan = build_plan(mask, depth, dx=45, dy=0, dz=0, scale=1)
assert plan["decision"]["enabled"]
np.testing.assert_allclose(plan["matrix"], [[33/32, 0, 37], [0, 31/32, 8]], atol=1e-9)
flat = build_plan(mask, np.full(mask.shape, 4.5), 45, 0, 0, 1)
assert not flat["decision"]["enabled"]
np.testing.assert_allclose(flat["matrix"], [[1, 0, 45], [0, 1, 0]], atol=1e-9)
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

## Method

### One map for pixels and tokens

For a source foreground pixel $p$, let $c$ be the center of the mask's bounding box, $\mu$ its pixel centroid, $t=(\Delta x,\Delta y)^\top$ the requested displacement, and $s$ the scale. The editor constructs one affine map before sampling.

$$
T(p)=c+t+s(p-c)+L(p-\mu).
$$

The first three terms describe the global motion. The last term is the local correction, anchored at the mask centroid. These centers differ on asymmetric masks.

- **Depth projection.** The editor fills the vacated region in the source depth map, inverse-samples the object mask and depth with $T^{-1}$, adds $\Delta z$, and keeps the nearer surface. It blends the projected boundary and normalizes the depth field for the transformer.
- **Token placement.** On the $32\times32$ grid, token $u$ has pixel center $16u+7.5$ on each axis. The forward map sends that center to a continuous target location. UniPersp computes rotary position embedding (RoPE) phases there and bilinearly samples the source token's depth at the same location. The spatial phases also update on selected mask tokens.

### Reliability-guided perspective correction

Six iterations of robust weighted least squares fit $Z(p)\approx Z_0+g^\top(p-c)$ on the foreground. The first-order perspective displacement depends jointly on the requested motion and the object's depth gradient.

$$
J_0=-\frac{t g^\top}{Z_0+\Delta z},\qquad
R_g=\frac{e_s^2}{e_s^2+e_r^2+e_u^2}.
$$

Here $e_s$ measures the root-mean-square displacement, $e_r$ converts depth residuals into pixel units, and $e_u$ measures the change across four fits that each omit one spatial quadrant. The reliability score controls the correction strength. It is not a probability of editing success.

The candidate $W=aJ_0$ uses a gain capped at $0.5R_g$. A relative strain limit of $0.15$ and an 8-pixel maximum residual displacement further bound the candidate. An unreliable fit or a candidate RMS below one pixel gives $L=0$, preserving the global edit.

For $q=p-\mu$ and source foreground $M$, the model removes the component of the candidate displacement parallel to uniform scaling and reapplies the bounds with a scalar $\eta$.

$$
\rho^\star=\frac{\sum_{p\in M}q^\top Wq}{\sum_{p\in M}q^\top q},
\qquad L=\eta(W-\rho^\star I).
$$

The resulting residual has zero mean and is orthogonal to uniform scaling over the full source foreground. This preserves the least-squares translation and scale before rasterization, clipping, and occlusion. Generated pixels may still depart from the requested geometry.

### Sampling

The source image and mask condition both the text and empty-prompt passes. The transformer uses the projected depth field for all **40 steps**. It updates selected spatial positions during the **first 20 steps**. Classifier-free guidance uses a scale of **4.0**. The model decodes the final latent once.

## Validation

The CPU check above has an analytic solution. On the sloped square, the residual matrix is $\mathrm{diag}(1/32,-1/32)$. On flat depth it vanishes.

The V1 geometry port was also checked against the full research implementation on 18 real-image inputs. The affine maps, projected support, depth fields, token grids, and sampled embedding updates agreed for all 18 inputs. The correction was enabled for 6 cases and fell back to the global map for 12. These comparisons measure consistency between implementations. They do not measure image quality.

On an RTX 4090, the V1 command-line editor processed ObjMove-A sample 107 with automatic depth estimation, seed 123, and all 40 sampling steps. The resulting 512 × 512 PNG matched the archived full-model output byte for byte. This is a single-case regression check. Hardware and software differences may affect reproducibility.

### Scope and limitations

- V1 handles one object at a time. It supports translation and scale with a local first-order correction. It has no independent rotation or camera control.
- Thin parts can disappear when the mask is sampled on the token grid. Occlusion boundaries, large viewpoint changes, reflections, and previously hidden surfaces remain difficult.
- A single plane cannot describe every face of a complex object. The reliability test can suppress a useful correction or retain an imperfect one.
- This checkout contains the inference implementation. Training code, benchmark data, machine-specific configuration, weights, and experiment archives are excluded.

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

## Acknowledgments

UniPersp builds on [RoPEMover](https://github.com/ipekoztas/RoPEMover) and its [depth-aware relocation method](https://arxiv.org/abs/2606.27332). The frozen image editor is [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511), and automatic depth estimation uses [MoGe-2](https://github.com/microsoft/MoGe). The real-image checks use the ObjMove-A subset of [ObjectMover-Benchmark](https://huggingface.co/datasets/Andyx/ObjectMover-Benchmark). Refer to the respective projects for citations, licenses, and terms of use.
