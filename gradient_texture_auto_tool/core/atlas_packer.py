from dataclasses import dataclass
from typing import List, Optional, Tuple

import bpy
import numpy as np

from .gradient_solver import ClusteredPalette


@dataclass
class PackedAtlasResult:
    color_image: bpy.types.Image
    rm_image: Optional[bpy.types.Image]
    face_uvs: List[np.ndarray]   # Per-face (N_loops, 2) float32
    final_width: int
    final_height: int
    auto_expanded: bool
    fill_pct: float = 100.0
    atlas_tip: str = ""


def _resample_strip(strip: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resamples a (L, C) strip to (target_len, C)."""
    src_len = len(strip)
    if src_len == target_len:
        return strip
    src_t = np.linspace(0.0, 1.0, src_len, dtype=np.float32)
    dst_t = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.empty((target_len, strip.shape[1]), dtype=np.float32)
    for c in range(strip.shape[1]):
        out[:, c] = np.interp(dst_t, src_t, strip[:, c])
    return out


def _plan_shelf_layout(
    n_strips: int,
    n_solids: int,
    n_patches: int,
    strip_block_w: int,
    strip_block_h: int,
    solid_block_size: int,
    patch_block_size: int,
    width: int,
    height: int,
    n_tiles: int = 0,
    tile_block_size: int = 0,
) -> Optional[Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]]:
    """Attempts to pack strips, patches, tiles, and solids into width x height. Returns None if overflow."""
    x = 0
    y = 0
    row_h = 0

    strip_coords: List[Tuple[int, int]] = []
    for _ in range(n_strips):
        if x + strip_block_w > width:
            x = 0
            y += row_h
            row_h = 0
        if y + strip_block_h > height or strip_block_w > width:
            return None
        strip_coords.append((x, y))
        x += strip_block_w
        row_h = max(row_h, strip_block_h)

    patch_coords: List[Tuple[int, int]] = []
    for _ in range(n_patches):
        if x + patch_block_size > width:
            x = 0
            y += row_h
            row_h = 0
        if y + patch_block_size > height or patch_block_size > width:
            return None
        patch_coords.append((x, y))
        x += patch_block_size
        row_h = max(row_h, patch_block_size)

    tile_coords: List[Tuple[int, int]] = []
    for _ in range(n_tiles):
        if x + tile_block_size > width:
            x = 0
            y += row_h
            row_h = 0
        if y + tile_block_size > height or tile_block_size > width:
            return None
        tile_coords.append((x, y))
        x += tile_block_size
        row_h = max(row_h, tile_block_size)

    solid_coords: List[Tuple[int, int]] = []
    for _ in range(n_solids):
        if x + solid_block_size > width:
            x = 0
            y += row_h
            row_h = 0
        if y + solid_block_size > height or solid_block_size > width:
            return None
        solid_coords.append((x, y))
        x += solid_block_size
        row_h = max(row_h, solid_block_size)

    return strip_coords, patch_coords, tile_coords, solid_coords


def compute_optimal_strip_length(
    n_strips: int,
    n_solids: int,
    base_size: int,
    resolution_scale: int,
    strip_width: int,
    base_strip_length: int,
    mipmap_padding: int,
    n_patches: int = 0,
    max_cap: int = 64,
) -> int:
    """Finds the largest strip_length (up to max_cap) that still fits in the target atlas."""
    w = base_size * max(1, int(resolution_scale))
    eff_w = max(1, int(strip_width))
    eff_pad = max(0, int(mipmap_padding))
    best_len = base_strip_length
    for cand_len in (24, 32, 48, 64):
        if cand_len <= base_strip_length or cand_len > max_cap:
            continue
        if _plan_shelf_layout(
            n_strips, n_solids, n_patches,
            eff_w + 2 * eff_pad, cand_len + 2 * eff_pad,
            eff_w + 2 * eff_pad, 2 + 2 * eff_pad,
            w, w,
        ) is not None:
            best_len = cand_len
        else:
            break
    return best_len


def compute_max_detail_tiles(
    n_strips: int,
    n_solids: int,
    base_size: int,
    resolution_scale: int,
    strip_width: int,
    strip_length: int,
    mipmap_padding: int,
    tile_size: int,
    n_patches: int = 0,
) -> int:
    """Computes how many T x T 2D detail tiles fit in the remaining atlas space."""
    w = base_size * max(1, int(resolution_scale))
    eff_w = max(1, int(strip_width))
    eff_pad = max(0, int(mipmap_padding))
    tile_bs = max(4, int(tile_size)) + 2 * eff_pad

    # Binary search max tiles
    lo, hi = 0, (w // tile_bs) * (w // tile_bs)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if _plan_shelf_layout(
            n_strips, n_solids, n_patches,
            eff_w + 2 * eff_pad, strip_length + 2 * eff_pad,
            eff_w + 2 * eff_pad, 2 + 2 * eff_pad,
            w, w, n_tiles=mid, tile_block_size=tile_bs,
        ) is not None:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def can_fit_in_atlas(
    n_strips: int,
    n_solids: int,
    base_size: int,
    resolution_scale: int,
    strip_width: int,
    strip_length: int,
    mipmap_padding: int,
    n_patches: int = 0,
) -> bool:
    scale = max(1, int(resolution_scale))
    eff_w = max(1, int(strip_width))
    eff_len = max(2, int(strip_length))
    eff_pad = max(0, int(mipmap_padding))
    w = base_size * scale
    return _plan_shelf_layout(
        n_strips,
        n_solids,
        n_patches,
        eff_w + 2 * eff_pad,
        eff_len + 2 * eff_pad,
        eff_w + 2 * eff_pad,
        2 + 2 * eff_pad,
        w,
        w,
    ) is not None


def pack_gradient_atlas(
    palette: ClusteredPalette,
    base_size: int,
    resolution_scale: int,
    strip_width: int,
    strip_length: int,
    mipmap_padding: int,
    include_rm: bool,
    image_name: str = "GradientAtlas",
    detail_tile_face_locs: Optional[np.ndarray] = None,
    detail_color_tiles: Optional[np.ndarray] = None,
    detail_rm_tiles: Optional[np.ndarray] = None,
    detail_tile_size: int = 12,
) -> PackedAtlasResult:
    """
    Packs clustered solid colors, 1D gradient strips, and optional 2D detail tiles
    into a power-of-two atlas with configurable mipmap-safe edge-clamped padding.
    """
    scale = max(1, int(resolution_scale))
    eff_w = max(1, int(strip_width))
    eff_len = max(2, int(strip_length))
    eff_pad = max(0, int(mipmap_padding))

    n_tiles = len(detail_tile_face_locs) if detail_tile_face_locs is not None else 0
    tile_sz = max(4, int(detail_tile_size))
    tile_bs = tile_sz + 2 * eff_pad

    strip_bw = eff_w + 2 * eff_pad
    strip_bh = eff_len + 2 * eff_pad
    solid_bs = eff_w + 2 * eff_pad
    patch_bs = 2 + 2 * eff_pad

    target_w = base_size * scale
    target_h = base_size * scale
    auto_expanded = False

    layout = None
    w, h = target_w, target_h
    while w <= 2048 and h <= 2048:
        layout = _plan_shelf_layout(
            len(palette.strips),
            len(palette.solids),
            len(palette.patches),
            strip_bw,
            strip_bh,
            solid_bs,
            patch_bs,
            w,
            h,
            n_tiles=n_tiles,
            tile_block_size=tile_bs,
        )
        if layout is not None:
            break
        auto_expanded = True
        w *= 2
        h *= 2

    if layout is None:
        raise RuntimeError("Too many unique gradients/solids to fit even in a 2048x2048 atlas.")

    strip_coords, patch_coords, tile_coords, solid_coords = layout

    color_buf = np.zeros((h, w, 4), dtype=np.float32)
    color_buf[:, :, 3] = 1.0
    rm_buf = np.zeros((h, w, 4), dtype=np.float32) if include_rm else None
    if rm_buf is not None:
        rm_buf[:, :, 1] = 0.5
        rm_buf[:, :, 3] = 1.0

    # Paint gradient strips with edge-clamped mipmap padding
    strip_uv_rects: List[Tuple[float, float, float]] = []  # (u_center, v_min, v_max)
    for idx, strip in enumerate(palette.strips):
        x0, y0 = strip_coords[idx]
        res_strip = _resample_strip(strip, eff_len)

        cx0 = x0 + eff_pad
        cx1 = cx0 + eff_w
        cy0 = y0 + eff_pad
        cy1 = cy0 + eff_len

        # Build padded vertical column (strip_bh, 4)
        padded_col = np.empty((strip_bh, 4), dtype=np.float32)
        if eff_pad > 0:
            padded_col[:eff_pad] = res_strip[0]
            padded_col[eff_pad + eff_len:] = res_strip[-1]
        padded_col[eff_pad:eff_pad + eff_len] = res_strip

        # Broadcast across strip_bw columns (replicates left/right edges into padding)
        color_buf[y0:y0 + strip_bh, x0:x0 + strip_bw] = padded_col[:, None, :]

        if rm_buf is not None:
            rm_st = _resample_strip(palette.rm_strips[idx], eff_len)
            padded_rm = np.empty((strip_bh, 4), dtype=np.float32)
            padded_rm[:, 2] = 0.0
            padded_rm[:, 3] = 1.0
            if eff_pad > 0:
                padded_rm[:eff_pad, :2] = rm_st[0]
                padded_rm[eff_pad + eff_len:, :2] = rm_st[-1]
            padded_rm[eff_pad:eff_pad + eff_len, :2] = rm_st
            rm_buf[y0:y0 + strip_bh, x0:x0 + strip_bw] = padded_rm[:, None, :]

        u_center = (cx0 + eff_w * 0.5) / w
        v_min = (cy0 + 0.5) / h
        v_max = (cy1 - 0.5) / h
        strip_uv_rects.append((u_center, v_min, v_max))

    # Paint 2x2 bilinear patches with edge-clamped mipmap padding
    patch_uv_rects: List[Tuple[float, float, float, float]] = []  # (u0, u1, v0, v1)
    for idx, patch in enumerate(palette.patches):
        x0, y0 = patch_coords[idx]
        # patch shape: (2, 2, 4) -> [x, y, c], transpose to [y, x, c]
        p_yx = np.transpose(patch, (1, 0, 2))
        block = np.empty((patch_bs, patch_bs, 4), dtype=np.float32)
        block[eff_pad:eff_pad + 2, eff_pad:eff_pad + 2] = p_yx
        if eff_pad > 0:
            block[:eff_pad, eff_pad:eff_pad + 2] = p_yx[0:1, :, :]
            block[eff_pad + 2:, eff_pad:eff_pad + 2] = p_yx[1:2, :, :]
            block[:, :eff_pad] = block[:, eff_pad:eff_pad + 1]
            block[:, eff_pad + 2:] = block[:, eff_pad + 1:eff_pad + 2]
        color_buf[y0:y0 + patch_bs, x0:x0 + patch_bs] = block

        if rm_buf is not None:
            rm_yx = np.transpose(palette.rm_patches[idx], (1, 0, 2))
            rm_b = np.zeros((patch_bs, patch_bs, 4), dtype=np.float32)
            rm_b[:, :, 3] = 1.0
            rm_b[eff_pad:eff_pad + 2, eff_pad:eff_pad + 2, :2] = rm_yx
            if eff_pad > 0:
                rm_b[:eff_pad, eff_pad:eff_pad + 2, :2] = rm_yx[0:1, :, :]
                rm_b[eff_pad + 2:, eff_pad:eff_pad + 2, :2] = rm_yx[1:2, :, :]
                rm_b[:, :eff_pad] = rm_b[:, eff_pad:eff_pad + 1]
                rm_b[:, eff_pad + 2:] = rm_b[:, eff_pad + 1:eff_pad + 2]
            rm_buf[y0:y0 + patch_bs, x0:x0 + patch_bs] = rm_b

        u0 = (x0 + eff_pad + 0.5) / w
        u1 = (x0 + eff_pad + 1.5) / w
        v0 = (y0 + eff_pad + 0.5) / h
        v1 = (y0 + eff_pad + 1.5) / h
        patch_uv_rects.append((u0, u1, v0, v1))

    # Paint 2D detail tiles with edge-clamped mipmap padding
    tile_uv_map = {}
    if n_tiles > 0 and detail_color_tiles is not None:
        for idx, f_loc in enumerate(detail_tile_face_locs):
            x0, y0 = tile_coords[idx]
            tile_yx = detail_color_tiles[idx]  # (T, T, 4)
            block = np.empty((tile_bs, tile_bs, 4), dtype=np.float32)
            block[eff_pad:eff_pad + tile_sz, eff_pad:eff_pad + tile_sz] = tile_yx
            if eff_pad > 0:
                block[:eff_pad, eff_pad:eff_pad + tile_sz] = tile_yx[0:1, :, :]
                block[eff_pad + tile_sz:, eff_pad:eff_pad + tile_sz] = tile_yx[-1:, :, :]
                block[:, :eff_pad] = block[:, eff_pad:eff_pad + 1]
                block[:, eff_pad + tile_sz:] = block[:, eff_pad + tile_sz - 1:eff_pad + tile_sz]
            color_buf[y0:y0 + tile_bs, x0:x0 + tile_bs] = block

            if rm_buf is not None and detail_rm_tiles is not None:
                rm_yx = detail_rm_tiles[idx]
                rm_b = np.zeros((tile_bs, tile_bs, 4), dtype=np.float32)
                rm_b[:, :, 3] = 1.0
                rm_b[eff_pad:eff_pad + tile_sz, eff_pad:eff_pad + tile_sz, :2] = rm_yx
                if eff_pad > 0:
                    rm_b[:eff_pad, eff_pad:eff_pad + tile_sz, :2] = rm_yx[0:1, :, :]
                    rm_b[eff_pad + tile_sz:, eff_pad:eff_pad + tile_sz, :2] = rm_yx[-1:, :, :]
                    rm_b[:, :eff_pad] = rm_b[:, eff_pad:eff_pad + 1]
                    rm_b[:, eff_pad + tile_sz:] = rm_b[:, eff_pad + tile_sz - 1:eff_pad + tile_sz]
                rm_buf[y0:y0 + tile_bs, x0:x0 + tile_bs] = rm_b

            u0 = (x0 + eff_pad + 0.5) / w
            u1 = (x0 + eff_pad + tile_sz - 0.5) / w
            v0 = (y0 + eff_pad + 0.5) / h
            v1 = (y0 + eff_pad + tile_sz - 0.5) / h
            tile_uv_map[int(f_loc)] = (u0, u1, v0, v1)

    # Paint solid swatches with padding
    solid_uv_pts: List[Tuple[float, float]] = []
    for idx, solid in enumerate(palette.solids):
        x0, y0 = solid_coords[idx]
        color_buf[y0:y0 + solid_bs, x0:x0 + solid_bs] = solid
        if rm_buf is not None:
            rm_s = palette.rm_solids[idx]
            rm_buf[y0:y0 + solid_bs, x0:x0 + solid_bs, 0] = rm_s[0]
            rm_buf[y0:y0 + solid_bs, x0:x0 + solid_bs, 1] = rm_s[1]
            rm_buf[y0:y0 + solid_bs, x0:x0 + solid_bs, 2] = 0.0
            rm_buf[y0:y0 + solid_bs, x0:x0 + solid_bs, 3] = 1.0

        u_c = (x0 + eff_pad + eff_w * 0.5) / w
        v_c = (y0 + eff_pad + eff_w * 0.5) / h
        solid_uv_pts.append((u_c, v_c))

    # Compute per-face UVs
    face_uvs: List[np.ndarray] = []
    for i in range(len(palette.face_kind)):
        kind = int(palette.face_kind[i])
        loop_ts = palette.loop_ts[i]
        pal_idx = int(palette.face_pal_idx[i])
        n_loops = len(loop_ts)
        uvs = np.empty((n_loops, 2), dtype=np.float32)
        if i in tile_uv_map:
            u0, u1, v0, v1 = tile_uv_map[i]
            corners = np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], dtype=np.float32)
            if n_loops >= 4:
                for l_i in range(n_loops):
                    uvs[l_i] = corners[min(l_i, 3)]
            elif n_loops == 3:
                uvs[0] = (u0, v0)
                uvs[1] = (u1, v0)
                uvs[2] = (u0, v1)
            else:
                uvs[:] = (u0, v0)
        elif kind == 0:
            uc, vc = solid_uv_pts[pal_idx]
            uvs[:, 0] = uc
            uvs[:, 1] = vc
        elif kind == 1:
            uc, vmin, vmax = strip_uv_rects[pal_idx]
            uvs[:, 0] = uc
            uvs[:, 1] = vmin + loop_ts * (vmax - vmin)
        else:
            u0, u1, v0, v1 = patch_uv_rects[pal_idx]
            corners = np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], dtype=np.float32)
            if n_loops >= 4:
                for l_i in range(n_loops):
                    uvs[l_i] = corners[min(l_i, 3)]
            elif n_loops == 3:
                uvs[0] = (u0, v0)
                uvs[1] = (u1, v0)
                uvs[2] = (u0, v1)
            else:
                uvs[:] = (u0, v0)
        face_uvs.append(uvs)

    # Create Blender images
    color_img = bpy.data.images.new(name=image_name, width=w, height=h, alpha=True)
    color_img.colorspace_settings.name = "sRGB"
    color_img.pixels.foreach_set(color_buf.ravel())
    color_img.pack()

    rm_img = None
    if rm_buf is not None:
        rm_img = bpy.data.images.new(name=f"{image_name}_RM", width=w, height=h, alpha=False)
        rm_img.colorspace_settings.name = "Non-Color"
        rm_img.pixels.foreach_set(rm_buf.ravel())
        rm_img.pack()

    used_px = (
        len(palette.strips) * strip_bw * strip_bh
        + len(palette.patches) * patch_bs * patch_bs
        + n_tiles * tile_bs * tile_bs
        + len(palette.solids) * solid_bs * solid_bs
    )
    fill_pct = min(100.0, (used_px / float(w * h)) * 100.0)
    atlas_tip = ""
    if fill_pct < 55.0:
        if w >= 512 and not auto_expanded:
            atlas_tip = f"Fill {fill_pct:.0f}%: Enable 2D Detail Tiles or drop Atlas Size to {w // 2}x{h // 2} for 4x less VRAM."
        else:
            atlas_tip = f"Fill {fill_pct:.0f}%: Increase Gradient Length, Strip Width, or enable 2D Detail Tiles."
    elif auto_expanded:
        atlas_tip = f"Auto-expanded to {w}x{h} (Fill {fill_pct:.0f}%)."

    return PackedAtlasResult(
        color_image=color_img,
        rm_image=rm_img,
        face_uvs=face_uvs,
        final_width=w,
        final_height=h,
        auto_expanded=auto_expanded,
        fill_pct=fill_pct,
        atlas_tip=atlas_tip,
    )
