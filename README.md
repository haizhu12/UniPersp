# UniPersp

**Single-Image Object Relocation with Unified Geometry and Adaptive Perspective Correction**

UniPersp moves one masked object to a specified location in a photograph. A single continuous transform controls both the spatial embeddings and the target depth field. When the source depth supports a reliable local shape change, UniPersp adds a bounded perspective correction while preserving the requested global motion on the source mask.

The editor takes a source image, a binary mask, an instruction, and motion parameters. It writes one edited PNG. It requires no target photograph, empty background, or additional training.

## Environment

Use Python 3.12 with a CUDA device supporting BF16 arithmetic and FP8 weight storage. The reference configuration uses 24 GB of device memory, 48 GB of system memory, and an SSD for the model files. Run one image per process.

The following commands use PowerShell from the repository root. Install the CUDA wheels appropriate for the host before resolving the remaining packages.

```powershell
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.11.0 torchvision==0.26.0
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

Both device checks should return `True`. The reference environment uses CUDA 12.8. If the installed wheels lack CUDA support, install the corresponding GPU builds in this environment.

## Local assets

UniPersp uses an external image editing runtime and pretrained weights. Obtain the compatible source snapshots and weights separately, keeping their original package layout and notices. Use only trusted local files. The inference command does not download models.

Create `assets.local.json` in the project root. Paths may be absolute or relative to the JSON file. The following names are examples of local directories.

```json
{
  "runtime": "assets/runtime",
  "base": "assets/base",
  "adapter": "assets/adapter.safetensors",
  "depth_source": "assets/depth_source",
  "depth_weights": "assets/depth.pt"
}
```

| Key | Required contents | Reference revision |
|---|---|---|
| `runtime` | Source root containing the editor package, its paired `pipeline.py` and `depth.py`, and the bundled inference engine | `7bf27db12f6b718990dadcba48f57676c9fb03a8` |
| `base` | Local image editing checkpoint, tokenizer and processor | `6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9` |
| `adapter` | Path to the motion adapter tensor file | `bffc524bf568340745e994b83b176c05ff45f71d` |
| `depth_source` | Source root for the metric depth estimator | `085eb036a49278290eb3d00e8d0d7b53b0fce8dc` |
| `depth_weights` | Path to the metric depth checkpoint | `645fabb53d03bef4aba84af20855c47b5dc0fe50` |

The revision identifiers specify the compatible snapshots. They are not download commands. The copyright notices and usage terms for external assets remain with their respective distributions.

The base directory should contain the following components, with their original file names.

```text
base/
  tokenizer/
  processor/
  transformer/     5 tensor shards
  text_encoder/    4 tensor shards
  vae/             1 tensor file
```

Keep all ten `.safetensors` files in the indicated subdirectories. To store them on a separate SSD, set the optional `shards` key to a directory containing the three tensor subdirectories. The tokenizer and processor still come from `base`. An optional `python_paths` array can specify additional local dependency directories.

### Providing depth

Choose one of the following input paths.

- **Automatic estimation** requires `depth_source` and `depth_weights`. Install the geometry utility required by the pinned depth source. With the example layout, the following commands read that dependency from the supplied source package.
- **Precomputed depth** uses `--depth` with a 512 × 512 NumPy array containing positive, finite camera-axis distances in metres. The array must align with the source pixels. Omit both depth assets and the optional installation step in this case.

```powershell
$utility = & $py -c "import tomllib, pathlib; deps=tomllib.loads(pathlib.Path('assets/depth_source/pyproject.toml').read_text(encoding='utf-8'))['project']['dependencies']; print(next(d for d in deps if d.startswith('utils3d')))"
if ($LASTEXITCODE -ne 0) { throw 'Check the depth source path and revision.' }
& $py -m pip install $utility
```

## Move an object

Prepare `source.png` and `mask.png` at 512 × 512 with identical cropping and orientation. Use white pixels for the object and black for the background. Keep a small amount of clean background around the object.

The example moves the object 140 pixels to the right and 12 pixels up, increases its depth by 0.4 metres, and scales it to 90% of its original size.

```powershell
$move = @(
    '--image', 'source.png',
    '--mask', 'mask.png',
    '--prompt', 'Move the object to the right and slightly farther away.',
    '--dx', '140', '--dy', '-12', '--dz', '0.4', '--scale', '0.90'
)
& $py -B .\unipersp.py @move --output .\output\edited.png
```

To supply an existing depth map or an alternate asset file, reuse the same motion parameters.

```powershell
& $py -B .\unipersp.py @move --assets .\assets.local.json --depth .\depth.npy --output .\output\with_depth.png
```

| Argument | Meaning | Default |
|---|---|---|
| `--image` | Source photograph | Required |
| `--mask` | Object mask, grayscale values above 127 select the foreground | Required |
| `--prompt` | Instruction consistent with the numeric motion | Required |
| `--dx`, `--dy` | Pixel translation, positive right and down respectively | Required |
| `--dz` | Change in camera-axis depth in metres, positive away from the camera | 0 |
| `--scale` | Positive multiplier for projected object size | 1 |
| `--depth` | Aligned metric Z array in `.npy` format | Estimate from the image |
| `--seed` | Initial noise seed | 123 |
| `--assets` | Local asset manifest | `assets.local.json` next to the script |
| `--output` | New PNG path. Missing parent directories are created | Required |

Choose a fresh output filename for each edit. At least one translation component must be nonzero. Depth change and scale are separate controls. The former affects depth ordering and the perspective estimate, while the latter specifies the requested projected size.

## How UniPersp works

### Unified geometry

Let $p$ be a foreground pixel, $c$ the center of the source bounding box, $\mu$ the mean foreground pixel position, $t$ the requested translation and $s$ the requested scale. The same mapping is used for every foreground pixel and selected token center.

$$
T(p)=c+t+s(p-c)+L(p-\mu).
$$

A token at index $u$ corresponds to pixel coordinate $16u+7.5$. The mapping is applied in pixel space before converting back to continuous token coordinates. The editor reconstructs the spatial phases and bilinearly samples the depth channel.

### Adaptive perspective correction

A six-iteration robust plane fit estimates source depth as $Z(p)\approx z_c+g^\top(p-c)$. With $q=p-\mu$, the first-order displacement matrix is $J_0=-t g^\top/(z_c+\Delta z)$. UniPersp combines the root-mean-square displacement $P$, the depth fit residual expressed in pixels $N$, and the disagreement $U$ across four leave-one-quadrant-out fits.

$$
R=\frac{P^2}{P^2+N^2+U^2}.
$$

The candidate gain is limited by $0.5R$, a relative strain bound of $0.15$, and a maximum displacement of 8 pixels. If the proposed root-mean-square displacement is below one pixel or the fit is unstable, the editor uses $L=0$.

For candidate matrix $K$, the component parallel to uniform scaling is removed over the source foreground $M$.

$$
\beta=\frac{\sum_{p\in M}q^\top Kq}{\sum_{p\in M}q^\top q},
\qquad L=\eta(K-\beta I).
$$

The factor $\eta$ reapplies the strain and displacement bounds. The residual has zero mean and is orthogonal to uniform scaling on the continuous source mask. These constraints hold before clipping, visibility changes, and image synthesis.

### Rendering

The editor fills the old location in the depth field, projects the object with $T$, applies the requested depth offset, and resolves overlap by keeping the nearer surface. Spatial control is active in the first 20 of 40 sampling steps. The depth field remains active for all 40 steps. The guidance scale is 4. The decoder produces the final image.

## Source files

| File | Role |
|---|---|
| `unipersp.py` | Command-line interface, input preparation, output writing |
| `geometry.py` | Depth fitting, reliability estimation, shared geometry and positional updates |
| `runtime.py` | Local model loading, adapter binding and memory management |
| `inference.py` | Conditioning, sampling and decoding |
| `requirements.txt` | Python dependencies |

## Troubleshooting

- **Empty foreground grid.** A very thin object can disappear at the 32 × 32 token resolution. Check the mask orientation and selected area.
- **Target outside the frame.** Reduce the translation or scale so that some foreground remains visible.
- **Perspective correction disabled.** Flat or uncertain depth may produce little reliable shape information. The requested translation and scale still apply.
- **Import or asset errors.** Verify the source revisions, directory structure, dependency versions, and local paths. The runtime must expose its native depth utilities, positional warp hook, and image conditioning units.
- **Memory pressure.** Run a single process and keep the tensor files on local storage. The first 47 transformer blocks use resident FP8 weights. The remaining blocks stream from pinned host memory, with BF16 computation.

UniPersp handles one object per edit. It does not provide an independent rotation parameter. Large viewpoint changes, severe occlusion and thin foreground structures can still cause visible artifacts.
