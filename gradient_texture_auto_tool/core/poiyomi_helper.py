from typing import Dict, List, Optional, Tuple

import bpy
import numpy as np

from .gradient_solver import ClusteredPalette
from .sampler import ChannelSource, MaterialSampler, sample_uvs


def reorder_uvs_for_poiyomi(mesh: bpy.types.Mesh, orig_uv_name: str) -> None:
    """
    Ensures 'GradientUV' is UV0 (Poiyomi Main Texture) and '<orig> (original)' is UV1
    (Poiyomi Detail Texture / Decals).
    In Blender, UV layer order is adjusted by copying/re-creating if needed.
    """
    grad = mesh.uv_layers.get("GradientUV")
    orig = mesh.uv_layers.get(orig_uv_name) or mesh.uv_layers.get(f"{orig_uv_name} (original)")
    if grad is None or orig is None:
        return
    if mesh.uv_layers[0] == grad:
        return

    # Copy both into temp arrays, clear, and recreate in [GradientUV, orig] order
    n_loops = len(mesh.loops)
    grad_buf = np.empty(n_loops * 2, dtype=np.float32)
    orig_buf = np.empty(n_loops * 2, dtype=np.float32)
    grad.uv.foreach_get("vector", grad_buf)
    orig.uv.foreach_get("vector", orig_buf)
    orig_final_name = orig.name

    while len(mesh.uv_layers) > 0:
        mesh.uv_layers.remove(mesh.uv_layers[0])

    new_grad = mesh.uv_layers.new(name="GradientUV")
    new_grad.uv.foreach_set("vector", grad_buf)
    new_orig = mesh.uv_layers.new(name=orig_final_name)
    new_orig.uv.foreach_set("vector", orig_buf)

    mesh.uv_layers.active = new_grad
    new_grad.active_render = True
    mesh.update()


def bake_poiyomi_rgba_vertex_colors(
    mesh: bpy.types.Mesh,
    palette: ClusteredPalette,
    proc_indices: Optional[np.ndarray] = None,
    attr_name: str = "Poiyomi_RGBA",
) -> None:
    """
    Encodes the top 4 gradient/material regions into a Linear FLOAT_COLOR attribute
    (zero VRAM) for Poiyomi RGBA Color Masking.
    """
    n_polys = len(mesh.polygons)
    if proc_indices is None:
        proc_indices = np.arange(n_polys, dtype=np.int32)

    # Find top 4 most frequent strip IDs
    grad_mask = palette.face_kind == 1
    counts: Dict[int, int] = {}
    for f_loc in np.flatnonzero(grad_mask):
        pid = int(palette.face_pal_idx[f_loc])
        counts[pid] = counts.get(pid, 0) + 1
    top4 = [pid for pid, _ in sorted(counts.items(), key=lambda x: -x[1])[:4]]
    pid_to_ch = {pid: ch for ch, pid in enumerate(top4)}

    existing = mesh.color_attributes.get(attr_name)
    if existing is not None:
        mesh.color_attributes.remove(existing)
    attr = mesh.color_attributes.new(name=attr_name, type="FLOAT_COLOR", domain="CORNER")

    n_loops = len(mesh.loops)
    cols = np.zeros((n_loops, 4), dtype=np.float32)
    cols[:, 3] = 0.0

    loop_starts = np.empty(n_polys, dtype=np.int32)
    loop_totals = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_starts)
    mesh.polygons.foreach_get("loop_total", loop_totals)

    for f_loc, p_id in enumerate(proc_indices):
        if palette.face_kind[f_loc] == 1:
            ch = pid_to_ch.get(int(palette.face_pal_idx[f_loc]), -1)
            if ch >= 0:
                st = int(loop_starts[p_id])
                tot = int(loop_totals[p_id])
                cols[st:st + tot, ch] = 1.0

    attr.data.foreach_set("color", cols.ravel())
    mesh.update()


def bake_poiyomi_rgba_texture(
    mesh: bpy.types.Mesh,
    palette: ClusteredPalette,
    atlas_w: int,
    atlas_h: int,
    proc_indices: Optional[np.ndarray] = None,
    image_name: str = "Poiyomi_RGBAMask",
) -> bpy.types.Image:
    """
    Bakes a compact Non-Color RGBA Mask texture aligned to GradientUV (UV0).
    """
    res = min(256, max(64, atlas_w // 2))
    buf = np.zeros((res, res, 4), dtype=np.float32)

    grad_mask = palette.face_kind == 1
    counts: Dict[int, int] = {}
    for f_loc in np.flatnonzero(grad_mask):
        pid = int(palette.face_pal_idx[f_loc])
        counts[pid] = counts.get(pid, 0) + 1
    top4 = [pid for pid, _ in sorted(counts.items(), key=lambda x: -x[1])[:4]]
    pid_to_ch = {pid: ch for ch, pid in enumerate(top4)}

    grad_uv = mesh.uv_layers.get("GradientUV")
    if grad_uv is not None:
        n_polys = len(mesh.polygons)
        if proc_indices is None:
            proc_indices = np.arange(n_polys, dtype=np.int32)
        n_loops = len(mesh.loops)
        uv_arr = np.empty(n_loops * 2, dtype=np.float32)
        grad_uv.uv.foreach_get("vector", uv_arr)
        uv_arr = uv_arr.reshape((n_loops, 2))
        loop_starts = np.empty(n_polys, dtype=np.int32)
        loop_totals = np.empty(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", loop_starts)
        mesh.polygons.foreach_get("loop_total", loop_totals)

        for f_loc, p_id in enumerate(proc_indices):
            if palette.face_kind[f_loc] == 1:
                ch = pid_to_ch.get(int(palette.face_pal_idx[f_loc]), -1)
                if ch >= 0:
                    st = int(loop_starts[p_id])
                    tot = int(loop_totals[p_id])
                    f_uvs = uv_arr[st:st + tot]
                    xs = np.clip((f_uvs[:, 0] * res).astype(np.int32), 0, res - 1)
                    ys = np.clip((f_uvs[:, 1] * res).astype(np.int32), 0, res - 1)
                    buf[int(np.min(ys)):int(np.max(ys)) + 1, int(np.min(xs)):int(np.max(xs)) + 1, ch] = 1.0

    img = bpy.data.images.new(name=image_name, width=res, height=res, alpha=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(buf.ravel())
    img.pack()
    return img


def bake_poiyomi_detail_textures(
    sampler: MaterialSampler,
    grad_atlas_image: bpy.types.Image,
    mesh: bpy.types.Mesh,
    orig_uv_name: str,
    detail_res: int = 512,
    image_prefix: str = "Poiyomi",
) -> Tuple[bpy.types.Image, bpy.types.Image]:
    """
    Generates a multiplicative Detail Texture (sRGB) and Detail Mask (Non-Color, Red channel)
    in UV1 (Original) space for Poiyomi's Detail Texture module.
    """
    # Sample original base color at detail_res x detail_res
    d = int(detail_res)
    bc_src = sampler.get_source(0, "base_color")

    gs = (np.arange(d, dtype=np.float32) + 0.5) / d
    uu, vv = np.meshgrid(gs, gs, indexing="xy")
    grid_uvs = np.stack([uu.ravel(), vv.ravel()], axis=1)
    orig_cols = sample_uvs(bc_src, grid_uvs).reshape((d, d, 4))

    # Reconstruct approximate gradient colors in UV1 space by rasterizing triangles from UV1 -> UV0
    aw, ah = grad_atlas_image.size[0], grad_atlas_image.size[1]
    abuf = np.empty(aw * ah * 4, dtype=np.float32)
    grad_atlas_image.pixels.foreach_get(abuf)
    atlas_src = ChannelSource(pixels=abuf.reshape((ah, aw, 4)), constant=np.ones(4, dtype=np.float32), extension="EXTEND")

    grad_uv = mesh.uv_layers.get("GradientUV")
    orig_uv = mesh.uv_layers.get(orig_uv_name) or mesh.uv_layers.get(f"{orig_uv_name} (original)")
    recon_cols = np.ones((d, d, 4), dtype=np.float32)

    if grad_uv is not None and orig_uv is not None:
        n_loops = len(mesh.loops)
        n_polys = len(mesh.polygons)
        uv0 = np.empty(n_loops * 2, dtype=np.float32)
        uv1 = np.empty(n_loops * 2, dtype=np.float32)
        grad_uv.uv.foreach_get("vector", uv0)
        orig_uv.uv.foreach_get("vector", uv1)
        uv0 = uv0.reshape((n_loops, 2))
        uv1 = uv1.reshape((n_loops, 2))

        loop_cols_uv0 = sample_uvs(atlas_src, uv0)
        loop_starts = np.empty(n_polys, dtype=np.int32)
        loop_totals = np.empty(n_polys, dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", loop_starts)
        mesh.polygons.foreach_get("loop_total", loop_totals)

        # Fast splat of polygon centroids & corners into recon_cols grid
        recon_sum = np.zeros((d, d, 4), dtype=np.float32)
        recon_cnt = np.zeros((d, d), dtype=np.float32)
        xs = np.clip((uv1[:, 0] * d).astype(np.int32), 0, d - 1)
        ys = np.clip((uv1[:, 1] * d).astype(np.int32), 0, d - 1)
        np.add.at(recon_sum, (ys, xs), loop_cols_uv0)
        np.add.at(recon_cnt, (ys, xs), 1.0)
        valid = recon_cnt > 0
        recon_cols[valid] = recon_sum[valid] / recon_cnt[valid, None]
        # Where no vertex landed, use original color so detail = 1.0 (neutral)
        recon_cols[~valid] = orig_cols[~valid]

    # Multiplicative detail: orig / recon (clamped to [0.2, 1.0], neutral = 1.0)
    detail_rgb = np.clip(orig_cols[:, :, :3] / np.maximum(recon_cols[:, :, :3], 0.08), 0.2, 1.0)
    diff = np.sqrt(np.mean((orig_cols[:, :, :3] - recon_cols[:, :, :3]) ** 2, axis=2))
    mask_r = np.clip((diff - 0.02) / 0.12, 0.0, 1.0).astype(np.float32)

    # Blend detail toward white (1.0) where mask is 0
    detail_rgb = 1.0 * (1.0 - mask_r[:, :, None]) + detail_rgb * mask_r[:, :, None]

    detail_buf = np.ones((d, d, 4), dtype=np.float32)
    detail_buf[:, :, :3] = detail_rgb

    mask_buf = np.zeros((d, d, 4), dtype=np.float32)
    mask_buf[:, :, 0] = mask_r
    mask_buf[:, :, 3] = 1.0

    detail_img = bpy.data.images.new(name=f"{image_prefix}_DetailTex", width=d, height=d, alpha=False)
    detail_img.colorspace_settings.name = "sRGB"
    detail_img.pixels.foreach_set(detail_buf.ravel())
    detail_img.pack()

    mask_img = bpy.data.images.new(name=f"{image_prefix}_DetailMask", width=d, height=d, alpha=False)
    mask_img.colorspace_settings.name = "Non-Color"
    mask_img.pixels.foreach_set(mask_buf.ravel())
    mask_img.pack()

    return detail_img, mask_img


def bake_poiyomi_decals(
    sampler: MaterialSampler,
    eval_data: dict,
    n_decals: int = 2,
    decal_res: int = 128,
    image_prefix: str = "Poiyomi_Decal",
) -> List[Dict]:
    """
    Finds up to `n_decals` localized high-error UV regions in Original UV space,
    crops them into tight RGBA decal images, and returns their Poiyomi Position & Scale.
    """
    if n_decals <= 0:
        return []

    fit_errors = eval_data["fit_errors"]
    proc_indices = eval_data["proc_indices"]
    loop_uvs_all = eval_data["loop_uvs_all"]
    loop_starts = eval_data["loop_starts"]
    loop_totals = eval_data["loop_totals"]

    # Rank faces by fit error
    high_order = np.argsort(-fit_errors)
    bc_src = sampler.get_source(0, "base_color")

    decals: List[Dict] = []
    used_boxes: List[Tuple[float, float, float, float]] = []

    for f_loc in high_order:
        if len(decals) >= n_decals:
            break
        if fit_errors[f_loc] < 0.015:
            break
        p_id = int(proc_indices[f_loc])
        st = int(loop_starts[p_id])
        tot = int(loop_totals[p_id])
        f_uv = loop_uvs_all[st:st + tot]
        uc = float(np.mean(f_uv[:, 0]))
        vc = float(np.mean(f_uv[:, 1]))

        # Skip if inside an already-captured decal box
        if any(u0 <= uc <= u1 and v0 <= vc <= v1 for (u0, u1, v0, v1) in used_boxes):
            continue

        half_w = 0.06
        u0 = max(0.0, uc - half_w)
        u1 = min(1.0, uc + half_w)
        v0 = max(0.0, vc - half_w)
        v1 = min(1.0, vc + half_w)
        used_boxes.append((u0, u1, v0, v1))

        gs = np.linspace(u0, u1, decal_res, dtype=np.float32)
        gt = np.linspace(v0, v1, decal_res, dtype=np.float32)
        uu, vv = np.meshgrid(gs, gt, indexing="xy")
        pts = np.stack([uu.ravel(), vv.ravel()], axis=1)
        crop = sample_uvs(bc_src, pts.astype(np.float32)).reshape((decal_res, decal_res, 4))

        d_idx = len(decals)
        img = bpy.data.images.new(name=f"{image_prefix}_{d_idx}", width=decal_res, height=decal_res, alpha=True)
        img.colorspace_settings.name = "sRGB"
        img.pixels.foreach_set(crop.astype(np.float32).ravel())
        img.pack()

        decals.append({
            "slot": d_idx,
            "image": img,
            "pos": ((u0 + u1) * 0.5, (v0 + v1) * 0.5),
            "scale": (u1 - u0, v1 - v0),
        })

    return decals
