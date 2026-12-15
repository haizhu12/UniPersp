"""UniPersp single-image inference."""

from contextlib import redirect_stdout
import os
from threading import Lock

import numpy as np
from PIL import Image
import torch

from geometry import make_warp, token_map


SIZE = 512
STEPS = 40
WARP_STEPS = 20
GUIDANCE = 4.0
_RENDER_LOCK = Lock()


def _encode(pipe, api, rgb, mask, prompt):
    """Encode the source and the binary mask in that order for both prompts."""
    mask_image = Image.fromarray(mask.astype(np.uint8) * 255).convert("RGB")
    encoded = api.image_encoder().process(
        pipe, [rgb, mask_image], tiled=False, tile_size=128, tile_stride=64,
        edit_image_auto_resize=False,
    )
    encoder = api.prompt_encoder()
    prompts = [encoder.process(pipe, text, encoded["edit_image"]) for text in (prompt, "")]
    return encoded["edit_latents"], prompts


def _sample(pipe, api, mask, plan, pe, seed, edits, prompts):
    # Moving the denoiser and decoder onto the device releases the text encoder.
    pipe.load_models_to_device([*pipe.in_iteration_models, "vae"])
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    pipe.scheduler.set_timesteps(
        STEPS, denoising_strength=1.0, dynamic_shift_len=1024, exponential_shift_mu=None
    )
    depth = torch.as_tensor(pe, device=pipe.device, dtype=torch.float32)
    tokens = torch.as_tensor(token_map(mask), device=pipe.device, dtype=pipe.torch_dtype)
    fields = dict(
        height=SIZE, width=SIZE, edit_latents=edits, zero_cond_t=True,
        latents=api.noise_initializer().process(pipe, SIZE, SIZE, seed, "cpu", None)["noise"],
        drag_bx=plan["dx"], drag_by=plan["dy"], drag_scale=plan["scale"], drag_theta=0.0,
        drag_token_mask=tokens[None, None], depth=depth, source_depth=depth,
        inject_noise_in_vacated_positions=False, num_inference_steps=STEPS,
        warp_end_step=WARP_STEPS,
    )

    original = getattr(api.module, api.warp_name)
    setattr(api.module, api.warp_name, make_warp(plan))
    try:
        with open(os.devnull, "w") as quiet:
            for i, step in enumerate(pipe.scheduler.timesteps):
                t = step.unsqueeze(0).to(device=pipe.device, dtype=pipe.torch_dtype)
                # Separate passes preserve the two variable-length prompt sequences.
                with redirect_stdout(quiet):
                    pos, neg = [
                        api.forward(**models, timestep=t, progress_id=i, **text, **fields)
                        for text in prompts
                    ]
                prediction = neg + GUIDANCE * (pos - neg)
                fields["latents"] = pipe.step(
                    pipe.scheduler, progress_id=i, noise_pred=prediction, **fields
                )
                if (i + 1) % 10 == 0:
                    print(f"Sampling {i + 1}/{STEPS}", flush=True)
    finally:
        setattr(api.module, api.warp_name, original)
    return fields["latents"]


@torch.no_grad()
def render(pipe, api, rgb, mask, plan, pe, prompt, seed):
    """Return the edited RGB image using a motion plan and its normalized depth field."""
    # The positional transform is bound to the runtime module during sampling.
    with _RENDER_LOCK:
        try:
            edits, prompts = _encode(pipe, api, rgb, mask, prompt)
            latent = _sample(pipe, api, mask, plan, pe, seed, edits, prompts)
            decoded = pipe.vae.decode(
                latent, device=pipe.device, tiled=False, tile_size=128, tile_stride=64
            )
            return pipe.vae_output_to_image(decoded)
        finally:
            pipe.load_models_to_device([])
