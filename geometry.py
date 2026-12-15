"""UniPersp geometry for one foreground mask and a metric depth map."""

from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image


PATCH = 16
SIDE = 32
SIZE = PATCH * SIDE
MAX_GAIN = 0.5
MAX_STRAIN = 0.15
MAX_SHIFT = PATCH / 2
MIN_RMS = 1.0
MIN_DEPTH = 1e-3


def token_map(mask):
    """Select foreground tokens on the 32 x 32 image grid."""
    binary = np.asarray(mask, dtype=bool).astype(np.uint8) * 255
    grid = Image.fromarray(binary).resize((SIDE, SIDE), Image.Resampling.NEAREST)
    return np.asarray(grid) > 127


def _fit_plane(mask, depth, pivot, dz):
    """Fit a robust depth plane around a fixed pivot, including on partial masks."""
    y, x = np.nonzero(mask)
    if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
        return None
    xy = np.stack([x - x.mean(), y - y.mean()])
    spectrum = np.linalg.eigvalsh(xy @ xy.T)
    if spectrum[0] <= spectrum[1] * 1e-8:
        return None

    design = np.column_stack((x - pivot[0], y - pivot[1], np.ones_like(x)))
    z = depth[mask].astype(float)
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)[mask]
    weights = np.minimum(distance, 4.0) ** 2
    plane = np.array([0.0, 0.0, np.median(z)])
    for _ in range(6):
        error = z - design @ plane
        width = max(1.5 * float(np.median(np.abs(error))), 0.002 * plane[2])
        if not width > 0:
            return None
        root = np.sqrt(weights / (1 + (error / width) ** 2))
        try:
            plane = np.linalg.lstsq(design * root[:, None], z * root, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None
    if not np.isfinite(plane).all() or plane[2] + dz <= MIN_DEPTH:
        return None
    return plane


def _shape(mask, depth, pivot, shift, dz, scale):
    """Keep the depth-driven flow orthogonal to translation and uniform scaling."""
    y, x = np.nonzero(mask)
    mu = np.array([x.mean(), y.mean()])
    q = np.stack([x - mu[0], y - mu[1]])
    identity = np.eye(2)
    info = dict(enabled=False, confidence=0.0, gain=0.0, eta=0.0, scale_component=0.0,
                rms_before=0.0, rms_after=0.0, peak_px=0.0, centroid=mu.tolist())

    def fallback(reason):
        return np.zeros((2, 2)), None, dict(info, reason=reason)

    plane = _fit_plane(mask, depth, pivot, dz)
    if plane is None:
        return fallback("ill_conditioned_plane")
    z = plane[2] + dz
    jacobian = -np.outer(shift, plane[:2]) / z
    radius = np.linalg.norm(jacobian @ q, axis=0)
    signal2 = float(np.mean(radius ** 2))
    if signal2 <= 1e-20:
        return fallback("flat_plane")

    # Convert the fit error to an estimated displacement in pixels.
    xy = np.stack([x - pivot[0], y - pivot[1]])
    error = depth[mask] - plane[:2] @ xy - plane[2]
    noise = float(1.4826 * np.median(np.abs(error)) * np.linalg.norm(shift) / z)

    # Drop one quadrant at a time. Compare each refit on the full foreground.
    quadrants = (x >= mu[0]).astype(int) + 2 * (y >= mu[1])
    changes = []
    for block in range(4):
        partial = mask.copy()
        remove = quadrants == block
        partial[y[remove], x[remove]] = False
        alt = _fit_plane(partial, depth, pivot, dz)
        if alt is None:
            return fallback("unstable_support")
        other = -np.outer(shift, alt[:2]) / (alt[2] + dz)
        changes.append(float(np.mean(np.sum(((other - jacobian) @ q) ** 2, axis=0))))
    variation2 = 0.75 * sum(changes)
    confidence = signal2 / (signal2 + noise ** 2 + variation2)
    strain = float(np.linalg.norm(jacobian, 2) / scale)
    gain = min(MAX_GAIN * confidence, MAX_STRAIN / strain, MAX_SHIFT / float(radius.max()))
    info.update(confidence=confidence, proposed_rms_px=gain * signal2 ** 0.5)
    if info["proposed_rms_px"] < MIN_RMS:
        return fallback("subpixel_rms")

    candidate = gain * jacobian
    if np.linalg.det(scale * identity + candidate) < 0.01:
        return fallback("degenerate_transform")

    # Project the candidate flow onto the scaling direction and subtract it.
    flow = candidate @ q
    beta = float((flow * q).sum() / (q * q).sum())
    info.update(scale_component=beta, rms_before=float(np.sqrt((flow * flow).sum() / len(x))))
    shape = candidate - beta * identity
    norm = float(np.linalg.norm(shape, 2))
    peak = float(np.linalg.norm(shape @ q, axis=0).max())
    if peak <= 1e-10 or norm <= 1e-12:
        return fallback("no_shape_residual")

    # Projection can increase individual displacements. Bound the final flow too.
    eta = min(1.0, MAX_STRAIN * scale / norm, MAX_SHIFT / peak)
    linear = eta * shape
    if min(np.linalg.det(s * identity + linear) for s in (1.0, scale)) < 0.01:
        return fallback("degenerate_transform")
    delta = linear @ q
    info.update(enabled=True, reason="enabled", gain=eta * gain, eta=eta,
                rms_after=float(np.sqrt((delta * delta).sum() / len(x))),
                peak_px=float(np.linalg.norm(delta, axis=0).max()))
    return linear, plane.tolist(), info


def build_plan(mask, depth, dx, dy, dz, scale):
    """Build the shared pixel and token transform from source information."""
    mask = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth)
    shift = np.array([dx, dy], dtype=float)
    dz, scale = float(dz), float(scale)
    if mask.shape != (SIZE, SIZE) or not mask.any() or depth.shape != mask.shape:
        raise ValueError("Expected a nonempty 512 x 512 mask and aligned depth")
    if not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("Source depth must contain finite positive values in metres")
    if not np.isfinite([*shift, dz, scale]).all() or scale <= 0 or not np.any(shift):
        raise ValueError("Use finite controls, a positive scale and nonzero translation")
    active = token_map(mask)
    if not active.any():
        raise ValueError("No foreground tokens on the 32 x 32 grid")
    if not np.any(cv2.distanceTransform(mask.astype(np.uint8) ^ 1, cv2.DIST_L1, 3) > 3):
        raise ValueError("Mask leaves no clean background for depth completion")

    y, x = np.nonzero(mask)
    pivot = np.array([(x.max() + x.min()) / 2, (y.max() + y.min()) / 2])
    matrix = cv2.getRotationMatrix2D(tuple(pivot), 0, scale)
    matrix[:, 2] += shift
    center = matrix[:, :2] @ pivot + matrix[:, 2]

    # Scale about the box center, but anchor the residual at the mask centroid.
    residual, slope, decision = _shape(mask, depth, pivot, shift, dz, scale)
    centroid = np.asarray(decision["centroid"])
    linear = scale * np.eye(2) + residual
    offset = residual @ (centroid - pivot)
    if decision["enabled"]:
        origin = center - scale * pivot - residual @ centroid
        matrix = np.column_stack((linear, origin))

    return dict(dx=float(shift[0]), dy=float(shift[1]), dz=dz, scale=scale,
                pivot=pivot.tolist(), center=center.tolist(), slope=slope,
                B=linear.tolist(), J=residual.tolist(), offset=offset.tolist(),
                matrix=matrix.tolist(), gain=decision["gain"],
                displacement_px=decision["peak_px"], selected_tokens=int(active.sum()),
                perspective=decision["enabled"], decision=decision)


def depth_condition(mask, depth, plan, depth_ops):
    """Project the foreground and keep the closest depth at each target pixel."""
    matrix = np.asarray(plan["matrix"])
    mask = np.asarray(mask, dtype=bool)

    def project(values):
        return cv2.warpAffine(values, matrix, (SIZE, SIZE), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    support = project(mask.astype(np.uint8)).astype(bool)
    projected = project(depth)
    scene = depth_ops.safe_border_inpaint(depth, hole_mask=mask, safety_px=3, method="laplace")
    z = projected[support] + plan["dz"]
    field = scene.copy()
    field[support] = np.where(z < scene[support], z, scene[support])
    return depth_ops.blend_boundaries(field, support, scene, radius=3), support


def token_grid(plan):
    """Map token centers to continuous target indices before boundary clamping."""
    half = (PATCH - 1) / 2
    cx, cy = [(v - half) / PATCH for v in plan["pivot"]]
    axis = torch.arange(SIDE).float()
    row, col = torch.meshgrid(axis, axis, indexing="ij")
    dx, dy, scale = plan["dx"] / PATCH, plan["dy"] / PATCH, plan["scale"]
    if scale != 1.0:
        x = cx + (col - cx) * scale + dx
        y = cy + (row - cy) * scale + dy
    else:
        x, y = col + dx, row + dy
    if plan["gain"]:
        residual = np.asarray(plan["B"]) - scale * np.eye(2)
        ox, oy = plan["offset"]
        x = x + (col - cx) * float(residual[0, 0]) + (row - cy) * float(residual[0, 1]) - ox / PATCH
        y = y + (col - cx) * float(residual[1, 0]) + (row - cy) * float(residual[1, 1]) - oy / PATCH
    return x, y


def make_warp(plan):
    """Return a positional embedding transform with cached interpolation weights."""
    count = SIDE * SIDE

    @lru_cache(maxsize=2)
    def coordinates(device):
        x, y = token_grid(plan)
        x = x.clamp(0, SIDE - 1).flatten()
        y = y.clamp(0, SIDE - 1).flatten()
        x0, y0 = x.floor().long(), y.floor().long()
        x1, y1 = (x0 + 1).clamp(max=SIDE - 1), (y0 + 1).clamp(max=SIDE - 1)
        indices = torch.stack((y0 * SIDE + x0, y0 * SIDE + x1,
                               y1 * SIDE + x0, y1 * SIDE + x1))
        omega = 1.0 / torch.pow(10000, torch.arange(0, 56, 2).float().div(56))
        phase = torch.cat((torch.outer(y - SIDE // 2, omega),
                           torch.outer(x - SIDE // 2, omega)), dim=-1)
        spatial = torch.polar(torch.ones_like(phase), phase)
        return indices.to(device), (x - x0).to(device), (y - y0).to(device), spatial.to(device)

    def warp(emb, drag_token_mask, drag_bx, drag_by, drag_scale, progress_id, num_inference_steps,
             inject_noise_in_vacated_positions=True, warp_end_step=None, drag_theta=0.0):
        if warp_end_step is not None and progress_id >= warp_end_step:
            return emb
        if not emb.is_complex() or emb.ndim not in (2, 3) or drag_token_mask is None:
            return emb
        if (drag_bx, drag_by, drag_scale, drag_theta) != (plan["dx"], plan["dy"], plan["scale"], 0.0):
            raise ValueError("The supplied motion does not match the geometry plan")
        batch = emb if emb.ndim == 3 else emb.unsqueeze(0)
        if batch.shape[1] < count or batch.shape[-1] != 64:
            raise ValueError("Unexpected positional embedding dimensions")
        head = batch[:, :count]
        selected = drag_token_mask[:, 0].reshape(-1, count).to(emb.device) > 0.5

        # Interpolate the depth coordinate and rebuild the spatial phases.
        indices, wx, wy, spatial = coordinates(emb.device)
        z = head[..., 0][:, indices]
        top = z[:, 0] + wx * (z[:, 1] - z[:, 0])
        bottom = z[:, 2] + wx * (z[:, 3] - z[:, 2])
        moved = top + wy * (bottom - top)
        target = torch.cat((moved[..., None], head[..., 1:8],
                            spatial.expand(len(head), -1, -1)), dim=-1)
        result = torch.cat((torch.where(selected[..., None], target, head), batch[:, count:]), dim=1)
        return result if emb.ndim == 3 else result[0]

    return warp
