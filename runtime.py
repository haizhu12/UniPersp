"""Local asset loading and memory management for UniPersp."""

from contextlib import contextmanager, redirect_stdout
from functools import lru_cache
from importlib import import_module
import inspect
import json
import os
from pathlib import Path
import re
import struct
import sys
from types import SimpleNamespace
from typing import get_type_hints

import torch


def _one(items, description):
    items = list(items)
    if len(items) != 1:
        raise RuntimeError(f"Expected one {description}, found {len(items)}. Check the runtime revision.")
    return items[0]


def load_assets(filename):
    """Resolve paths relative to a local JSON file and load the external runtime."""
    filename = Path(filename).resolve()
    settings = json.loads(filename.read_text(encoding="utf-8-sig"))

    def resolve(name):
        return (filename.parent / Path(name).expanduser()).resolve()

    assets = {k: resolve(settings[k]) for k in ("runtime", "base", "adapter")}
    for key in ("depth_source", "depth_weights", "shards"):
        if settings.get(key):
            assets[key] = resolve(settings[key])
    packages = [resolve(p) for p in settings.get("python_paths", [])]
    packages.append(assets["runtime"])
    if "depth_source" in assets:
        packages.append(assets["depth_source"])
    for folder in packages:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
    sys.path[:0] = [str(folder) for folder in packages]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # The reference runtime uses the built-in tensor operations.
    import transformers.utils.import_utils as imports
    imports._kernels_available = False
    sys.modules["kernels"] = None

    unit = _one((p.parent for p in assets["runtime"].glob("*/pipeline.py")
                 if p.with_name("depth.py").is_file()), "runtime package")
    entry = import_module(unit.name + ".pipeline")
    if Path(entry.__file__).resolve().parent != unit.resolve():
        raise ImportError("A different runtime package is already loaded")
    return SimpleNamespace(**assets, depth_ops=import_module(unit.name + ".depth"),
                           pipeline_type=get_type_hints(entry.load_pipeline)["return"])


@torch.no_grad()
def estimate_depth(assets, rgb):
    if not hasattr(assets, "depth_weights") or not assets.depth_weights.is_file():
        raise FileNotFoundError("Set depth_weights in the asset file or provide --depth")
    estimator = _one((cls for name, cls in vars(assets.depth_ops).items()
                      if name.endswith("DepthEstimator") and inspect.isclass(cls)),
                     "metric depth estimator")
    model = estimator(str(assets.depth_weights), device="cuda")
    try:
        return model(rgb)
    finally:
        del model
        torch.cuda.empty_cache()


def _block(name):
    match = re.search(r"(?:^|\.)transformer_blocks\.(\d+)\.", name)
    return int(match[1]) if match else -1


@contextmanager
def _streaming(disk, layers, resident):
    """Keep the last transformer blocks in pinned memory for repeated sampling."""
    cache = {}
    open_file = disk.safe_open
    read_tensor = disk.DiskMap.__getitem__
    load_linear = layers.AutoWrappedLinear.load_from_disk

    @lru_cache(maxsize=None)
    def header(path):
        with open(path, "rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < size < 2 ** 27:
                raise ValueError(f"Invalid tensor header in {path}")
            return size + 8, json.loads(stream.read(size))

    def read(mapping, name):
        key = (id(mapping), name)
        if key in cache:
            return cache[key]
        raw = mapping.rename_dict[name] if mapping.rename_dict is not None else name
        path = mapping.path[mapping.name_map[raw]]
        base, entries = header(path)
        spec = entries[raw]
        kinds = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16,
                 "I64": torch.int64, "I32": torch.int32}
        if spec["dtype"] not in kinds:
            return read_tensor(mapping, name)
        begin, end = spec["data_offsets"]
        buf = bytearray(end - begin)
        with open(path, "rb", buffering=0) as stream:
            stream.seek(base + begin)
            if stream.readinto(buf) != len(buf):
                raise EOFError(f"Incomplete tensor {raw}")
        tensor = torch.frombuffer(buf, dtype=kinds[spec["dtype"]]).reshape(spec["shape"])
        if mapping.torch_dtype is not None:
            tensor = tensor.to(mapping.torch_dtype)
        if _block(name) >= resident:
            tensor = tensor.pin_memory()
            cache[key] = tensor
        return tensor

    def load(layer, torch_dtype, device, assign=True):
        if assign or _block(layer.name) < resident:
            return load_linear(layer, torch_dtype, device, assign)
        weight = layer.disk_map[layer.name + ".weight"].to(device=device, dtype=torch_dtype, non_blocking=True)
        bias = None
        if layer.bias is not None:
            bias = layer.disk_map[layer.name + ".bias"].to(device=device, dtype=torch_dtype, non_blocking=True)
        return weight, bias

    try:
        disk.safe_open = lambda path, framework, device: open_file(path, framework=framework, device="cpu")
        disk.DiskMap.__getitem__ = read
        layers.AutoWrappedLinear.load_from_disk = load
        yield
    finally:
        disk.safe_open = open_file
        disk.DiskMap.__getitem__ = read_tensor
        layers.AutoWrappedLinear.load_from_disk = load_linear
        cache.clear()


def _load_pipeline(assets, layers, resident):
    config = inspect.getmodule(assets.pipeline_type).ModelConfig
    blocks = []
    root = getattr(assets, "shards", assets.base)
    for group, count in (("transformer", 5), ("text_encoder", 4), ("vae", 1)):
        files = sorted((root / group).glob("*.safetensors"))
        if len(files) != count:
            raise FileNotFoundError(f"Expected {count} tensor files under {root / group}")
        blocks.append(config(
            path=[str(f) for f in files], skip_download=True,
            offload_device="disk", offload_dtype="disk", onload_device="disk", onload_dtype="disk",
            preparing_device="cuda", computation_device="cuda", computation_dtype=torch.bfloat16,
            preparing_dtype=torch.float8_e4m3fn if group == "transformer" else torch.bfloat16,
        ))
    for folder in ("tokenizer", "processor"):
        if not (assets.base / folder).is_dir():
            raise FileNotFoundError(assets.base / folder)
    if not assets.adapter.is_file():
        raise FileNotFoundError(assets.adapter)
    pipe = assets.pipeline_type.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda", model_configs=blocks,
        tokenizer_config=config(path=str(assets.base / "tokenizer"), skip_download=True),
        processor_config=config(path=str(assets.base / "processor"), skip_download=True),
        vram_limit=19.5,
    )
    # Use the runtime's adapter API that supports on-demand loading.
    attach = _one((fn for name, fn in inspect.getmembers(type(pipe), inspect.isfunction)
                   if name.startswith("load_") and {"module", "alpha", "hotload"}
                   <= set(inspect.signature(fn).parameters)), "adapter loader")
    attach(pipe, pipe.dit, str(assets.adapter), verbose=0)
    attached = False
    for name, layer in pipe.dit.named_modules():
        if isinstance(layer, layers.AutoTorchModule):
            keep = _block(name) < resident
            layer.check_free_vram = lambda keep=keep: keep
            if any(key.endswith("_A_weights") and len(value) for key, value in vars(layer).items()):
                attached = True
    if not attached:
        raise ValueError("No motion adapter weights matched the editor")
    return pipe


@contextmanager
def pipeline(assets):
    """Open the single-image pipeline and expose its conditioning units."""
    package = assets.pipeline_type.__module__.split(".")[0]
    disk = import_module(package + ".core.vram.disk_map")
    layers = import_module(package + ".core.vram.layers")
    resident = 47
    with _streaming(disk, layers, resident):
        # Keep local checkpoint paths out of the console. Errors still propagate.
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
            pipe = _load_pipeline(assets, layers, resident)
        module = inspect.getmodule(pipe.model_fn)
        warp_name = _one((name for name in vars(module) if name.startswith("_warp_single_")),
                         "positional warp function")
        units = {key: type(unit) for unit in pipe.units for key in unit.fetch_output_params()}
        api = SimpleNamespace(image_encoder=units["edit_latents"], prompt_encoder=units["prompt_emb"],
                              noise_initializer=units["noise"], forward=pipe.model_fn,
                              module=module, warp_name=warp_name)
        yield pipe, api
