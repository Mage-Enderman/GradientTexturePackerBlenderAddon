from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ClusteredPalette:
    solids: np.ndarray                   # (K_s, 4) float32
    strips: np.ndarray                   # (K_g, L, 4) float32
    patches: np.ndarray                  # (K_p, 2, 2, 4) float32
    rm_solids: np.ndarray                # (K_s, 2) float32
    rm_strips: np.ndarray                # (K_g, L, 2) float32
    rm_patches: np.ndarray               # (K_p, 2, 2, 2) float32
    face_kind: np.ndarray                # (F,) int8: 0=solid, 1=strip, 2=patch
    face_pal_idx: np.ndarray             # (F,) int32
    loop_ts: List[np.ndarray]            # Per-face (N_loops,) float32


def perceptual_distance(c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Fast perceptual RGB distance (redmean-weighted). Inputs (..., 3+) -> (...)."""
    dr = c1[..., 0] - c2[..., 0]
    dg = c1[..., 1] - c2[..., 1]
    db = c1[..., 2] - c2[..., 2]
    rmean = 0.5 * (c1[..., 0] + c2[..., 0])
    w_r = 2.0 + rmean
    w_g = 4.0
    w_b = 3.0 - rmean
    return np.sqrt(np.maximum(0.0, w_r * dr * dr + w_g * dg * dg + w_b * db * db) / 9.0)


def _rgb_to_hue_chroma_lum(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts (..., 3) RGB in [0, 1] to:
      chroma_vec: (..., 2) brightness-normalized opponent color (R-G, 0.5*(R+G)-B)
      lum: (...,) luminance in [0, 1]
    """
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    norm = lum + 0.18
    ca = (r - g) / norm
    cb = (0.5 * (r + g) - b) / norm
    chroma = np.stack([ca, cb], axis=-1)
    return chroma, lum


def fit_triangles_batch(
    tri_loop_uvs: np.ndarray,
    sample_uvs_pts: np.ndarray,
    sample_colors: np.ndarray,
    strip_length: int,
    solid_threshold: float,
    rm_colors: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fully vectorized batch fitting for N polygons with identical vertex count.
    """
    n, s, _ = sample_colors.shape
    v = tri_loop_uvs.shape[1]

    mean_color = np.mean(sample_colors, axis=1)  # (N, 4)
    dists_from_mean = perceptual_distance(sample_colors, mean_color[:, None, :])  # (N, S)
    max_delta = np.max(dists_from_mean, axis=1).astype(np.float32)  # (N,)

    if rm_colors is not None:
        rm_mean = np.clip(np.mean(rm_colors, axis=1), 0.0, 1.0).astype(np.float32)
    else:
        rm_mean = np.broadcast_to(np.array([0.0, 0.5], dtype=np.float32), (n, 2)).copy()

    is_solid = max_delta <= solid_threshold
    solid_colors = np.clip(mean_color, 0.0, 1.0).astype(np.float32)
    strip_colors = np.zeros((n, strip_length, 4), dtype=np.float32)
    loop_ts = np.full((n, v), 0.5, dtype=np.float32)
    fit_errors = max_delta.copy()
    rm_strips = np.zeros((n, strip_length, 2), dtype=np.float32)

    grad_mask = ~is_solid
    if not np.any(grad_mask) or s < 3:
        return is_solid, solid_colors, strip_colors, loop_ts, fit_errors, rm_mean, rm_strips

    g_uv = sample_uvs_pts[grad_mask]
    g_col = sample_colors[grad_mask]
    g_loop_uv = tri_loop_uvs[grad_mask]
    g_mean = mean_color[grad_mask, :3]
    g = g_uv.shape[0]

    uv_center = np.mean(g_uv, axis=1, keepdims=True)
    uv_rel = g_uv - uv_center
    col_rel = g_col[:, :, :3] - g_mean[:, None, :]

    A = np.einsum("gsi,gsj->gij", uv_rel, uv_rel)
    A[:, 0, 0] += 1e-6
    A[:, 1, 1] += 1e-6
    B = np.einsum("gsi,gsc->gic", uv_rel, col_rel)
    W = np.linalg.solve(A, B)

    cov = np.einsum("gic,gjc->gij", W, W)
    _, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, :, -1]
    norms = np.linalg.norm(axis, axis=1, keepdims=True)
    bad_norm = (norms[:, 0] < 1e-8)
    axis = np.where(norms > 1e-8, axis / np.maximum(norms, 1e-8), np.array([0.0, 1.0], dtype=np.float32))

    loop_proj = np.einsum("gvi,gi->gv", g_loop_uv - uv_center, axis)
    p_min = np.min(loop_proj, axis=1, keepdims=True)
    p_max = np.max(loop_proj, axis=1, keepdims=True)
    span = p_max - p_min
    bad_span = (span[:, 0] < 1e-7) | bad_norm
    safe_span = np.where(span > 1e-7, span, 1.0)

    g_loop_ts = np.clip((loop_proj - p_min) / safe_span, 0.0, 1.0).astype(np.float32)
    sample_proj = np.einsum("gsi,gi->gs", uv_rel, axis)
    sample_ts = np.clip((sample_proj - p_min) / safe_span, 0.0, 1.0)

    stops_t = np.linspace(0.0, 1.0, strip_length, dtype=np.float32)
    sigma = max(1.0 / max(strip_length - 1, 1), 0.12)
    diff_t = stops_t[None, :, None] - sample_ts[:, None, :]
    weights = np.exp(-0.5 * (diff_t / sigma) ** 2)
    w_sum = np.sum(weights, axis=2, keepdims=True) + 1e-8
    g_strips = np.clip(np.einsum("gls,gsc->glc", weights, g_col) / w_sum, 0.0, 1.0).astype(np.float32)

    if rm_colors is not None:
        g_rm = rm_colors[grad_mask]
        g_rm_strips = np.clip(np.einsum("gls,gsc->glc", weights, g_rm) / w_sum, 0.0, 1.0).astype(np.float32)
    else:
        g_rm_strips = np.broadcast_to(rm_mean[grad_mask, None, :], (g, strip_length, 2)).copy()

    interp_idx = sample_ts * (strip_length - 1)
    i0 = np.clip(np.floor(interp_idx).astype(np.int32), 0, strip_length - 1)
    i1 = np.clip(i0 + 1, 0, strip_length - 1)
    frac = (interp_idx - i0)[:, :, None]
    g_idx = np.arange(g)[:, None]
    reconstructed = g_strips[g_idx, i0] * (1.0 - frac) + g_strips[g_idx, i1] * frac
    g_fit_err = np.max(perceptual_distance(g_col, reconstructed), axis=1).astype(np.float32)

    g_is_solid = bad_span
    g_loop_ts[bad_span] = 0.5

    is_solid[grad_mask] = g_is_solid
    strip_colors[grad_mask] = g_strips
    loop_ts[grad_mask] = g_loop_ts
    fit_errors[grad_mask] = np.where(bad_span, max_delta[grad_mask], g_fit_err)
    rm_strips[grad_mask] = g_rm_strips

    return is_solid, solid_colors, strip_colors, loop_ts, fit_errors, rm_mean, rm_strips


def cluster_gradients_fast(
    is_solid: np.ndarray,
    solid_colors: np.ndarray,
    strip_colors: np.ndarray,
    rm_solids: np.ndarray,
    rm_strips: np.ndarray,
    loop_ts_list: List[np.ndarray],
    color_tolerance: float,
    fit_errors: Optional[np.ndarray] = None,
    loop_colors_list: Optional[List[np.ndarray]] = None,
    patch_threshold: float = 999.0,
) -> ClusteredPalette:
    """
    Hue-Family Ramp Clustering:
    Groups faces with consistent hue/chromaticity into full-range light-to-dark
    gradient ramps (and maps each vertex's luminance continuously onto the ramp)
    so adjacent quads/triangles blend seamlessly across shared edges.
    High-hue-variance faces (eyes, lips, emblems) retain dedicated local strips.
    """
    n_faces = len(is_solid)
    l_out = strip_colors.shape[1]
    face_kind = np.zeros(n_faces, dtype=np.int8)
    face_pal_idx = np.zeros(n_faces, dtype=np.int32)
    out_loop_ts = [t.copy() for t in loop_ts_list]

    # If loop_colors_list is available, use Hue-Family Ramp mode for smooth quad-to-quad blending
    if loop_colors_list is not None and n_faces > 0:
        # Compute per-face hue/chroma and hue variance across its corners
        face_mean_col = solid_colors  # (F, 4) already holds mean color of every face
        face_chroma, face_lum = _rgb_to_hue_chroma_lum(face_mean_col[:, :3])

        # Check hue consistency in opponent (a, b) space so smooth stone/skin/cloth
        # stays on shared Hue-Family Ramps instead of fragmenting into a quad checkerboard.
        hue_consistent = np.ones(n_faces, dtype=bool)
        for f_idx in range(n_faces):
            vc = loop_colors_list[f_idx]
            if vc is not None and len(vc) >= 2:
                v_chr, _ = _rgb_to_hue_chroma_lum(vc[:, :3])
                c_diff = np.max(np.linalg.norm(v_chr - face_chroma[f_idx], axis=1))
                if c_diff > max(0.20, color_tolerance * 3.5):
                    hue_consistent[f_idx] = False
                elif fit_errors is not None and fit_errors[f_idx] > 0.06:
                    hue_consistent[f_idx] = False

        # Only literal zero-variance faces become flat solids; all shaded quads stay on smooth ramps
        solid_mask = is_solid & (
            (fit_errors <= 0.0005) if fit_errors is not None else True
        )
        ramp_mask = (~solid_mask) & hue_consistent
        local_strip_mask = (~solid_mask) & (~hue_consistent) & (~is_solid)
        # Any remaining is_solid face with hue_consistent=False goes to solid_mask
        solid_mask = solid_mask | (is_solid & (~hue_consistent))

        bin_step = max(color_tolerance * 0.5, 0.008)

        # 1. Cluster ultra-flat solids
        solid_indices = np.flatnonzero(solid_mask)
        n_solids = 0
        solid_centroids_buf = np.zeros((0, 4), dtype=np.float32)
        solid_rm_buf = np.zeros((0, 2), dtype=np.float32)
        if len(solid_indices) > 0:
            s_cols = solid_colors[solid_indices]
            s_rm = rm_solids[solid_indices]
            q_keys = np.round(s_cols[:, :3] / bin_step).astype(np.int32)
            b_map: Dict[Tuple[int, int, int], int] = {}
            b_sum, b_rm_sum, b_cnt = [], [], []
            l_assign = np.empty(len(solid_indices), dtype=np.int32)
            for i in range(len(solid_indices)):
                key = (int(q_keys[i, 0]), int(q_keys[i, 1]), int(q_keys[i, 2]))
                b = b_map.get(key)
                if b is None:
                    b = len(b_sum)
                    b_map[key] = b
                    b_sum.append(s_cols[i].copy())
                    b_rm_sum.append(s_rm[i].copy())
                    b_cnt.append(1)
                else:
                    b_sum[b] += s_cols[i]
                    b_rm_sum[b] += s_rm[i]
                    b_cnt[b] += 1
                l_assign[i] = b
            b_means = np.array([b_sum[k] / b_cnt[k] for k in range(len(b_sum))], dtype=np.float32)
            b_rms = np.array([b_rm_sum[k] / b_cnt[k] for k in range(len(b_sum))], dtype=np.float32)
            b_order = np.argsort(-np.array(b_cnt, dtype=np.int32))
            b_remap = np.empty(len(b_means), dtype=np.int32)
            solid_centroids_buf = np.empty((len(b_means), 4), dtype=np.float32)
            solid_rm_buf = np.empty((len(b_means), 2), dtype=np.float32)
            for k in b_order:
                if n_solids == 0:
                    b_remap[k] = 0
                    solid_centroids_buf[0] = b_means[k]
                    solid_rm_buf[0] = b_rms[k]
                    n_solids = 1
                else:
                    dists = perceptual_distance(solid_centroids_buf[:n_solids], b_means[k][None, :])
                    best = int(np.argmin(dists))
                    if dists[best] <= color_tolerance:
                        b_remap[k] = best
                    else:
                        b_remap[k] = n_solids
                        solid_centroids_buf[n_solids] = b_means[k]
                        solid_rm_buf[n_solids] = b_rms[k]
                        n_solids += 1
            face_kind[solid_indices] = 0
            face_pal_idx[solid_indices] = b_remap[l_assign]

        # 2. Cluster Hue-Consistent Faces into Full-Range Luminance Ramps
        ramp_indices = np.flatnonzero(ramp_mask)
        strip_list: List[np.ndarray] = []
        strip_rm_list: List[np.ndarray] = []

        if len(ramp_indices) > 0:
            chroma_tol = max(0.035, color_tolerance * 0.85)
            q_chr = np.round(face_chroma[ramp_indices] / max(chroma_tol * 0.5, 0.01)).astype(np.int32)
            c_map: Dict[Tuple[int, int], int] = {}
            c_sum, c_cnt = [], []
            c_local = np.empty(len(ramp_indices), dtype=np.int32)
            for i in range(len(ramp_indices)):
                key = (int(q_chr[i, 0]), int(q_chr[i, 1]))
                b = c_map.get(key)
                if b is None:
                    b = len(c_sum)
                    c_map[key] = b
                    c_sum.append(face_chroma[ramp_indices[i]].copy())
                    c_cnt.append(1)
                else:
                    c_sum[b] += face_chroma[ramp_indices[i]]
                    c_cnt[b] += 1
                c_local[i] = b

            cb_means = np.array([c_sum[k] / c_cnt[k] for k in range(len(c_sum))], dtype=np.float32)
            cb_order = np.argsort(-np.array(c_cnt, dtype=np.int32))
            cb_remap = np.empty(len(cb_means), dtype=np.int32)
            hue_centroids = np.empty((len(cb_means), 2), dtype=np.float32)
            n_hues = 0
            for k in cb_order:
                if n_hues == 0:
                    cb_remap[k] = 0
                    hue_centroids[0] = cb_means[k]
                    n_hues = 1
                else:
                    dists = np.linalg.norm(hue_centroids[:n_hues] - cb_means[k][None, :], axis=1)
                    best = int(np.argmin(dists))
                    if dists[best] <= chroma_tol:
                        cb_remap[k] = best
                    else:
                        cb_remap[k] = n_hues
                        hue_centroids[n_hues] = cb_means[k]
                        n_hues += 1

            # Group faces by hue family and build sorted luminance ramps
            family_faces: List[List[int]] = [[] for _ in range(n_hues)]
            for i, f_idx in enumerate(ramp_indices):
                fam_id = int(cb_remap[c_local[i]])
                family_faces[fam_id].append(int(f_idx))

            stops_t = np.linspace(0.0, 1.0, l_out, dtype=np.float32)
            sigma = max(1.0 / max(l_out - 1, 1), 0.025)

            for fam_id, f_list in enumerate(family_faces):
                if not f_list:
                    continue
                # Collect all vertex colors + face mean colors in this hue family
                fam_cols = [face_mean_col[f_i] for f_i in f_list]
                fam_rms = [rm_solids[f_i] for f_i in f_list]
                for f_i in f_list:
                    vc = loop_colors_list[f_i]
                    if vc is not None:
                        for row_c in vc:
                            fam_cols.append(row_c)
                            fam_rms.append(rm_solids[f_i])

                fam_cols_arr = np.asarray(fam_cols, dtype=np.float32)
                fam_rms_arr = np.asarray(fam_rms, dtype=np.float32)
                _, fam_lums = _rgb_to_hue_chroma_lum(fam_cols_arr[:, :3])

                l_min = float(np.min(fam_lums))
                l_max = float(np.max(fam_lums))
                l_span = l_max - l_min

                if l_span < 1e-3:
                    mean_c = np.clip(np.mean(fam_cols_arr, axis=0), 0.0, 1.0).astype(np.float32)
                    mean_rm = np.clip(np.mean(fam_rms_arr, axis=0), 0.0, 1.0).astype(np.float32)
                    ramp_strip = np.broadcast_to(mean_c, (l_out, 4)).copy()
                    ramp_rm = np.broadcast_to(mean_rm, (l_out, 2)).copy()
                else:
                    fam_ts = np.clip((fam_lums - l_min) / l_span, 0.0, 1.0)
                    diff_t = stops_t[:, None] - fam_ts[None, :]
                    weights = np.exp(-0.5 * (diff_t / sigma) ** 2)
                    w_sum = np.sum(weights, axis=1, keepdims=True) + 1e-8
                    ramp_strip = np.clip((weights @ fam_cols_arr) / w_sum, 0.0, 1.0).astype(np.float32)
                    ramp_rm = np.clip((weights @ fam_rms_arr) / w_sum, 0.0, 1.0).astype(np.float32)

                pal_idx = len(strip_list)
                strip_list.append(ramp_strip)
                strip_rm_list.append(ramp_rm)

                # Map every face's vertices in this family onto [l_min, l_max]
                for f_i in f_list:
                    face_kind[f_i] = 1
                    face_pal_idx[f_i] = pal_idx
                    if l_span < 1e-3:
                        out_loop_ts[f_i] = np.full(len(out_loop_ts[f_i]), 0.5, dtype=np.float32)
                    else:
                        vc = loop_colors_list[f_i]
                        if vc is not None and len(vc) > 0:
                            _, v_lums = _rgb_to_hue_chroma_lum(vc[:, :3])
                            out_loop_ts[f_i] = np.clip((v_lums - l_min) / l_span, 0.0, 1.0).astype(np.float32)

        # 3. Cluster Multi-Hue Local Detail Faces (eyes, lips, emblem, denim rips)
        local_indices = np.flatnonzero(local_strip_mask)
        if len(local_indices) > 0:
            g_strips = strip_colors[local_indices]
            g_rm = rm_strips[local_indices]
            sample_stops = [0, l_out // 2, l_out - 1]
            sig_fwd = np.round(g_strips[:, sample_stops, :3] / bin_step).astype(np.int32)
            s_bmap: Dict[Tuple[int, ...], int] = {}
            s_bsum, s_brm_sum, s_bcnt = [], [], []
            l_assign = np.empty(len(local_indices), dtype=np.int32)
            l_rev = np.zeros(len(local_indices), dtype=bool)
            for i in range(len(local_indices)):
                kf = tuple(int(x) for x in sig_fwd[i].ravel())
                kb = tuple(int(x) for x in sig_fwd[i, ::-1, :].ravel())
                if kf <= kb:
                    key, rev = kf, False
                else:
                    key, rev = kb, True
                b = s_bmap.get(key)
                st = g_strips[i, ::-1] if rev else g_strips[i]
                rm_st = g_rm[i, ::-1] if rev else g_rm[i]
                if b is None:
                    b = len(s_bsum)
                    s_bmap[key] = b
                    s_bsum.append(st.copy())
                    s_brm_sum.append(rm_st.copy())
                    s_bcnt.append(1)
                else:
                    s_bsum[b] += st
                    s_brm_sum[b] += rm_st
                    s_bcnt[b] += 1
                l_assign[i] = b
                l_rev[i] = rev

            sb_means = np.array([s_bsum[k] / s_bcnt[k] for k in range(len(s_bsum))], dtype=np.float32)
            sb_rms = np.array([s_brm_sum[k] / s_bcnt[k] for k in range(len(s_bsum))], dtype=np.float32)
            sb_order = np.argsort(-np.array(s_bcnt, dtype=np.int32))
            sb_remap = np.empty(len(sb_means), dtype=np.int32)
            sb_rev = np.zeros(len(sb_means), dtype=bool)
            local_buf = np.empty((len(sb_means), l_out, 4), dtype=np.float32)
            local_rm_buf = np.empty((len(sb_means), l_out, 2), dtype=np.float32)
            n_loc = 0
            for k in sb_order:
                if n_loc == 0:
                    sb_remap[k] = 0
                    local_buf[0] = sb_means[k]
                    local_rm_buf[0] = sb_rms[k]
                    n_loc = 1
                else:
                    c_view = local_buf[:n_loc]
                    d_f = np.mean(perceptual_distance(c_view, sb_means[k][None, :, :]), axis=1)
                    d_b = np.mean(perceptual_distance(c_view, sb_means[k, ::-1][None, :, :]), axis=1)
                    bf, bb = int(np.argmin(d_f)), int(np.argmin(d_b))
                    if d_f[bf] <= d_b[bb] and d_f[bf] <= color_tolerance * 1.25:
                        sb_remap[k] = bf
                        sb_rev[k] = False
                    elif d_b[bb] < d_f[bf] and d_b[bb] <= color_tolerance * 1.25:
                        sb_remap[k] = bb
                        sb_rev[k] = True
                    else:
                        sb_remap[k] = n_loc
                        local_buf[n_loc] = sb_means[k]
                        local_rm_buf[n_loc] = sb_rms[k]
                        n_loc += 1

            base_strip_idx = len(strip_list)
            for k in range(n_loc):
                strip_list.append(local_buf[k])
                strip_rm_list.append(local_rm_buf[k])
            for i, f_idx in enumerate(local_indices):
                b = l_assign[i]
                face_kind[f_idx] = 1
                face_pal_idx[f_idx] = base_strip_idx + int(sb_remap[b])
                if l_rev[i] ^ sb_rev[b]:
                    out_loop_ts[f_idx] = 1.0 - out_loop_ts[f_idx]

        return ClusteredPalette(
            solids=solid_centroids_buf[:n_solids] if n_solids > 0 else np.zeros((0, 4), dtype=np.float32),
            strips=np.asarray(strip_list, dtype=np.float32) if strip_list else np.zeros((0, l_out, 4), dtype=np.float32),
            patches=np.zeros((0, 2, 2, 4), dtype=np.float32),
            rm_solids=solid_rm_buf[:n_solids] if n_solids > 0 else np.zeros((0, 2), dtype=np.float32),
            rm_strips=np.asarray(strip_rm_list, dtype=np.float32) if strip_rm_list else np.zeros((0, l_out, 2), dtype=np.float32),
            rm_patches=np.zeros((0, 2, 2, 2), dtype=np.float32),
            face_kind=face_kind,
            face_pal_idx=face_pal_idx,
            loop_ts=out_loop_ts,
        )

    # Fallback (when loop_colors_list is not passed)
    face_kind[~is_solid] = 1
    return ClusteredPalette(
        solids=np.zeros((0, 4), dtype=np.float32),
        strips=np.zeros((0, l_out, 4), dtype=np.float32),
        patches=np.zeros((0, 2, 2, 4), dtype=np.float32),
        rm_solids=np.zeros((0, 2), dtype=np.float32),
        rm_strips=np.zeros((0, l_out, 2), dtype=np.float32),
        rm_patches=np.zeros((0, 2, 2, 2), dtype=np.float32),
        face_kind=face_kind,
        face_pal_idx=face_pal_idx,
        loop_ts=out_loop_ts,
    )


def fit_palette_to_capacity(
    is_solid: np.ndarray,
    solid_colors: np.ndarray,
    strip_colors: np.ndarray,
    rm_solids: np.ndarray,
    rm_strips: np.ndarray,
    loop_ts_list: List[np.ndarray],
    base_tolerance: float,
    fits_fn,
    fit_errors: Optional[np.ndarray] = None,
    loop_colors_list: Optional[List[np.ndarray]] = None,
) -> Tuple[ClusteredPalette, float]:
    """
    Finds the smallest color_tolerance >= base_tolerance whose clustered palette
    satisfies fits_fn(n_strips, n_solids, n_patches).
    """
    best_pal = cluster_gradients_fast(
        is_solid, solid_colors, strip_colors, rm_solids, rm_strips,
        loop_ts_list, base_tolerance, fit_errors, loop_colors_list
    )
    if fits_fn(len(best_pal.strips), len(best_pal.solids), len(best_pal.patches)):
        return best_pal, base_tolerance

    lo = base_tolerance
    hi = min(0.45, max(base_tolerance * 2.0, 0.10))
    hi_pal = None
    while hi <= 0.45:
        pal = cluster_gradients_fast(
            is_solid, solid_colors, strip_colors, rm_solids, rm_strips,
            loop_ts_list, hi, fit_errors, loop_colors_list
        )
        if fits_fn(len(pal.strips), len(pal.solids), len(pal.patches)):
            hi_pal = pal
            break
        lo = hi
        if hi >= 0.45:
            return pal, hi
        hi = min(0.45, hi * 1.6)

    if hi_pal is None:
        return best_pal, base_tolerance

    best_tol = hi
    best_pal = hi_pal
    for _ in range(4):
        mid = 0.5 * (lo + hi)
        pal = cluster_gradients_fast(
            is_solid, solid_colors, strip_colors, rm_solids, rm_strips,
            loop_ts_list, mid, fit_errors, loop_colors_list
        )
        if fits_fn(len(pal.strips), len(pal.solids), len(pal.patches)):
            best_pal = pal
            best_tol = mid
            hi = mid
        else:
            lo = mid

    return best_pal, best_tol


def smooth_shared_strip_ts(
    mesh,
    palette: ClusteredPalette,
    proc_indices: Optional[np.ndarray] = None,
) -> None:
    """
    Averages loop_ts at shared mesh vertices among adjacent faces assigned to the
    same gradient strip, eliminating step seams between neighboring quads/triangles.
    """
    n_polys = len(mesh.polygons)
    if proc_indices is None:
        proc_indices = np.arange(n_polys, dtype=np.int32)

    loop_starts = np.empty(n_polys, dtype=np.int32)
    loop_totals = np.empty(n_polys, dtype=np.int32)
    loop_verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_starts)
    mesh.polygons.foreach_get("loop_total", loop_totals)
    mesh.loops.foreach_get("vertex_index", loop_verts)

    acc_sum: Dict[Tuple[int, int], float] = {}
    acc_cnt: Dict[Tuple[int, int], int] = {}

    grad_local = np.flatnonzero(palette.face_kind == 1)
    for f_loc in grad_local:
        p_id = int(proc_indices[f_loc])
        st = int(loop_starts[p_id])
        tot = int(loop_totals[p_id])
        pal_id = int(palette.face_pal_idx[f_loc])
        ts = palette.loop_ts[f_loc]
        for i in range(tot):
            key = (int(loop_verts[st + i]), pal_id)
            acc_sum[key] = acc_sum.get(key, 0.0) + float(ts[i])
            acc_cnt[key] = acc_cnt.get(key, 0) + 1

    for f_loc in grad_local:
        p_id = int(proc_indices[f_loc])
        st = int(loop_starts[p_id])
        tot = int(loop_totals[p_id])
        pal_id = int(palette.face_pal_idx[f_loc])
        ts = palette.loop_ts[f_loc]
        for i in range(tot):
            key = (int(loop_verts[st + i]), pal_id)
            cnt = acc_cnt.get(key, 1)
            if cnt > 1:
                ts[i] = acc_sum[key] / cnt
