from typing import Optional, Tuple

import bpy
import numpy as np

from .sampler import ChannelSource, generate_barycentric_grid, sample_uvs


def find_uv_layers(mesh: bpy.types.Mesh) -> Tuple[Optional[bpy.types.MeshUVLoopLayer], Optional[bpy.types.MeshUVLoopLayer]]:
    """Finds (GradientUV, OriginalUV) on a mesh."""
    grad_uv = mesh.uv_layers.get("GradientUV")
    orig_uv = next((uv for uv in mesh.uv_layers if uv.name.endswith(" (original)")), None)
    if orig_uv is None and len(mesh.uv_layers) >= 2:
        orig_uv = mesh.uv_layers[1] if mesh.uv_layers[0] == grad_uv else mesh.uv_layers[0]
    return grad_uv, orig_uv


def remap_texture_to_gradient_uv(
    obj: bpy.types.Object,
    src_image: bpy.types.Image,
    target_width: int,
    target_height: int,
    is_non_color: bool = True,
    dilation_passes: int = 2,
) -> bpy.types.Image:
    """
    Projects/bakes an input image authored for '<UVName> (original)' onto the
    object's existing 'GradientUV' atlas layout using vectorized barycentric splatting
    and edge-clamped dilation.
    """
    mesh = obj.data
    grad_uv, orig_uv = find_uv_layers(mesh)
    if grad_uv is None or orig_uv is None:
        raise ValueError("Object must have both 'GradientUV' and an '(original)' UV map.")

    sw, sh = src_image.size[0], src_image.size[1]
    if sw == 0 or sh == 0:
        raise ValueError("Source image is empty.")

    sbuf = np.empty(sw * sh * 4, dtype=np.float32)
    src_image.pixels.foreach_get(sbuf)
    src_chan = ChannelSource(
        pixels=sbuf.reshape((sh, sw, 4)),
        constant=np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float32),
        extension="REPEAT",
    )

    n_polys = len(mesh.polygons)
    n_loops = len(mesh.loops)
    g_uvs = np.empty(n_loops * 2, dtype=np.float32)
    o_uvs = np.empty(n_loops * 2, dtype=np.float32)
    grad_uv.uv.foreach_get("vector", g_uvs)
    orig_uv.uv.foreach_get("vector", o_uvs)
    g_uvs = g_uvs.reshape((n_loops, 2))
    o_uvs = o_uvs.reshape((n_loops, 2))

    loop_starts = np.empty(n_polys, dtype=np.int32)
    loop_totals = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_starts)
    mesh.polygons.foreach_get("loop_total", loop_totals)

    w, h = int(target_width), int(target_height)
    acc_col = np.zeros((h, w, 4), dtype=np.float32)
    acc_cnt = np.zeros((h, w), dtype=np.float32)

    bary = generate_barycentric_grid(4, inset=0.0)  # (15, 3)

    for v_count in (3, 4):
        p_ids = np.flatnonzero(loop_totals == v_count)
        if len(p_ids) == 0:
            continue
        starts = loop_starts[p_ids]
        idx = starts[:, None] + np.arange(v_count, dtype=np.int32)[None, :]
        pg = g_uvs[idx]  # (G, V, 2)
        po = o_uvs[idx]  # (G, V, 2)

        if v_count == 3:
            dst_pts = np.einsum("sv,gvi->gsi", bary, pg).reshape((-1, 2))
            src_pts = np.einsum("sv,gvi->gsi", bary, po).reshape((-1, 2))
        else:
            dg0 = np.einsum("sv,gvi->gsi", bary, pg[:, [0, 1, 2], :])
            dg1 = np.einsum("sv,gvi->gsi", bary, pg[:, [0, 2, 3], :])
            so0 = np.einsum("sv,gvi->gsi", bary, po[:, [0, 1, 2], :])
            so1 = np.einsum("sv,gvi->gsi", bary, po[:, [0, 2, 3], :])
            dst_pts = np.concatenate([dg0, dg1], axis=1).reshape((-1, 2))
            src_pts = np.concatenate([so0, so1], axis=1).reshape((-1, 2))

        cols = sample_uvs(src_chan, src_pts)
        xs = np.clip((dst_pts[:, 0] * w).astype(np.int32), 0, w - 1)
        ys = np.clip((dst_pts[:, 1] * h).astype(np.int32), 0, h - 1)
        np.add.at(acc_col, (ys, xs), cols)
        np.add.at(acc_cnt, (ys, xs), 1.0)

    # N-gon fallback
    for p_id in np.flatnonzero((loop_totals != 3) & (loop_totals != 4)):
        st = int(loop_starts[p_id])
        tot = int(loop_totals[p_id])
        if tot < 3:
            continue
        pg = g_uvs[st:st + tot]
        po = o_uvs[st:st + tot]
        for k in range(1, tot - 1):
            tri_g = pg[[0, k, k + 1]]
            tri_o = po[[0, k, k + 1]]
            dst_pts = bary @ tri_g
            src_pts = bary @ tri_o
            cols = sample_uvs(src_chan, src_pts)
            xs = np.clip((dst_pts[:, 0] * w).astype(np.int32), 0, w - 1)
            ys = np.clip((dst_pts[:, 1] * h).astype(np.int32), 0, h - 1)
            np.add.at(acc_col, (ys, xs), cols)
            np.add.at(acc_cnt, (ys, xs), 1.0)

    valid = acc_cnt > 0
    out_buf = np.zeros((h, w, 4), dtype=np.float32)
    out_buf[valid] = acc_col[valid] / acc_cnt[valid, None]

    # Edge-clamped dilation into unmapped padding pixels
    filled = valid.copy()
    for _ in range(max(1, int(dilation_passes))):
        if np.all(filled):
            break
        new_buf = out_buf.copy()
        new_filled = filled.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            shifted_f = np.roll(filled, shift=(dy, dx), axis=(0, 1))
            shifted_c = np.roll(out_buf, shift=(dy, dx), axis=(0, 1))
            take = (~new_filled) & shifted_f
            new_buf[take] = shifted_c[take]
            new_filled[take] = True
        out_buf = new_buf
        filled = new_filled

    out_buf[~filled, 3] = 1.0
    out_img = bpy.data.images.new(
        name=f"{obj.name}_{src_image.name}_Remapped",
        width=w,
        height=h,
        alpha=True,
    )
    out_img.colorspace_settings.name = "Non-Color" if is_non_color else "sRGB"
    out_img.pixels.foreach_set(out_buf.astype(np.float32).ravel())
    out_img.pack()
    return out_img
