from typing import List, Tuple

import bpy
import numpy as np

from .atlas_packer import _resample_strip
from .gradient_solver import perceptual_distance


def _detect_horizontal_bands(arr: np.ndarray) -> List[Tuple[int, int]]:
    """
    Detects horizontal gradient bands (row_start, row_end) in an existing palette image
    by looking for sharp row-to-row color discontinuities.
    """
    h, w, _ = arr.shape
    if h <= 4:
        return [(0, h)]

    row_diffs = np.mean(perceptual_distance(arr[1:], arr[:-1]), axis=1)
    mean_diff = float(np.mean(row_diffs))
    std_diff = float(np.std(row_diffs))
    thresh = max(0.12, mean_diff + 2.0 * std_diff)

    splits = [0]
    for r in range(1, h - 1):
        if row_diffs[r - 1] > thresh and (r - splits[-1]) >= 4:
            splits.append(r)
    splits.append(h)

    bands = [(splits[i], splits[i + 1]) for i in range(len(splits) - 1) if splits[i + 1] - splits[i] >= 2]
    return bands if bands else [(0, h)]


def match_existing_palette(
    eval_data: dict,
    palette_image: bpy.types.Image,
) -> List[np.ndarray]:
    """
    Vectorized matching of each processed face's solid color or 1D gradient strip
    against a user-provided gradient palette image.
    """
    w, h = palette_image.size[0], palette_image.size[1]
    if w == 0 or h == 0:
        raise ValueError("Selected existing palette image is empty.")

    buf = np.empty(w * h * 4, dtype=np.float32)
    palette_image.pixels.foreach_get(buf)
    arr = buf.reshape((h, w, 4))

    bands = _detect_horizontal_bands(arr)

    # Pre-stack candidate strips per band height for vectorized matching
    band_groups = {}
    for y0, y1 in bands:
        bh = y1 - y0
        # (W, bh, 4)
        strips_for_band = np.transpose(arr[y0:y1, :, :], (1, 0, 2)).copy()
        band_groups.setdefault(bh, []).append((y0, y1, strips_for_band))

    flat_rgb = arr.reshape((-1, 4))
    is_solid = eval_data["is_solid"]
    solid_colors = eval_data["solid_colors"]
    strip_colors = eval_data["strip_colors"]
    loop_ts_list = eval_data["loop_ts_list"]

    n_proc = len(is_solid)
    face_uvs: List[np.ndarray] = [None] * n_proc

    # 1. Batch match solid faces
    solid_idx = np.flatnonzero(is_solid)
    if len(solid_idx) > 0:
        # Process in chunks to keep memory bounded
        chunk = 2048
        for s0 in range(0, len(solid_idx), chunk):
            sub = solid_idx[s0:s0 + chunk]
            sc = solid_colors[sub]  # (C, 4)
            dists = perceptual_distance(sc[:, None, :], flat_rgb[None, :, :])  # (C, H*W)
            best_flat = np.argmin(dists, axis=1)
            rows = best_flat // w
            cols = best_flat % w
            u_vals = (cols + 0.5) / w
            v_vals = (rows + 0.5) / h
            for k, f_idx in enumerate(sub):
                n_loops = len(loop_ts_list[f_idx])
                uvs = np.empty((n_loops, 2), dtype=np.float32)
                uvs[:, 0] = u_vals[k]
                uvs[:, 1] = v_vals[k]
                face_uvs[f_idx] = uvs

    # 2. Match gradient faces against band candidates
    grad_idx = np.flatnonzero(~is_solid)
    if len(grad_idx) > 0:
        # Flatten all band candidates into a list of (y0, y1, col_count, strips_W_bh_4)
        for f_idx in grad_idx:
            st = strip_colors[f_idx]
            best_err = float("inf")
            best_col = 0
            best_y0, best_y1 = 0, h
            best_rev = False

            for bh, grp_list in band_groups.items():
                rs = _resample_strip(st, bh)
                rs_rev = rs[::-1]
                for y0, y1, cand_arr in grp_list:
                    d_f = np.mean(perceptual_distance(cand_arr, rs[None, :, :]), axis=1)
                    d_b = np.mean(perceptual_distance(cand_arr, rs_rev[None, :, :]), axis=1)
                    cf = int(np.argmin(d_f))
                    cb = int(np.argmin(d_b))
                    if d_f[cf] < best_err:
                        best_err = float(d_f[cf])
                        best_col = cf
                        best_y0, best_y1 = y0, y1
                        best_rev = False
                    if d_b[cb] < best_err:
                        best_err = float(d_b[cb])
                        best_col = cb
                        best_y0, best_y1 = y0, y1
                        best_rev = True

            ts = (1.0 - loop_ts_list[f_idx]) if best_rev else loop_ts_list[f_idx]
            uvs = np.empty((len(ts), 2), dtype=np.float32)
            uvs[:, 0] = (best_col + 0.5) / w
            v_min = (best_y0 + 0.5) / h
            v_max = (best_y1 - 0.5) / h
            uvs[:, 1] = v_min + ts * (v_max - v_min)
            face_uvs[f_idx] = uvs

    return face_uvs
