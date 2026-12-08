from typing import Optional, Tuple

import bpy
import numpy as np

from .sampler import ChannelSource, sample_uvs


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
    object's existing 'GradientUV' atlas layout using exact inverse triangle
    rasterization for 2D tiles/islands and dense line sampling for 1D strips.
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
        constant=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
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

    # Collect all triangles (fan-triangulating quads/ngons)
    tri_g_list = []
    tri_o_list = []

    for v_count in (3, 4):
        p_ids = np.flatnonzero(loop_totals == v_count)
        if len(p_ids) == 0:
            continue
        starts = loop_starts[p_ids]
        idx = starts[:, None] + np.arange(v_count, dtype=np.int32)[None, :]
        pg = g_uvs[idx]
        po = o_uvs[idx]
        if v_count == 3:
            tri_g_list.append(pg)
            tri_o_list.append(po)
        else:
            tri_g_list.append(pg[:, [0, 1, 2], :])
            tri_g_list.append(pg[:, [0, 2, 3], :])
            tri_o_list.append(po[:, [0, 1, 2], :])
            tri_o_list.append(po[:, [0, 2, 3], :])

    for p_id in np.flatnonzero((loop_totals != 3) & (loop_totals != 4)):
        st = int(loop_starts[p_id])
        tot = int(loop_totals[p_id])
        if tot < 3:
            continue
        pg = g_uvs[st:st + tot]
        po = o_uvs[st:st + tot]
        for k in range(1, tot - 1):
            tri_g_list.append(pg[None, [0, k, k + 1], :])
            tri_o_list.append(po[None, [0, k, k + 1], :])

    if tri_g_list:
        all_tg = np.concatenate(tri_g_list, axis=0)  # (T, 3, 2)
        all_to = np.concatenate(tri_o_list, axis=0)  # (T, 3, 2)

        # Convert GradientUV to pixel-center coordinates
        px = all_tg[:, :, 0] * w - 0.5
        py = all_tg[:, :, 1] * h - 0.5
        det = (px[:, 1] - px[:, 0]) * (py[:, 2] - py[:, 0]) - (px[:, 2] - px[:, 0]) * (py[:, 1] - py[:, 0])

        is_2d = np.abs(det) >= 0.25

        # 1. Exact inverse rasterization for 2D triangles (detail tiles / islands)
        for ti in np.flatnonzero(is_2d):
            x0, x1, x2 = px[ti, 0], px[ti, 1], px[ti, 2]
            y0, y1, y2 = py[ti, 0], py[ti, 1], py[ti, 2]
            d = det[ti]

            bx0 = max(0, int(np.floor(min(x0, x1, x2))))
            bx1 = min(w - 1, int(np.ceil(max(x0, x1, x2))))
            by0 = max(0, int(np.floor(min(y0, y1, y2))))
            by1 = min(h - 1, int(np.ceil(max(y0, y1, y2))))
            if bx1 < bx0 or by1 < by0:
                continue

            xs_g, ys_g = np.meshgrid(
                np.arange(bx0, bx1 + 1, dtype=np.float32),
                np.arange(by0, by1 + 1, dtype=np.float32),
                indexing="xy",
            )
            w0 = ((x1 - xs_g) * (y2 - ys_g) - (x2 - xs_g) * (y1 - ys_g)) / d
            w1 = ((x2 - xs_g) * (y0 - ys_g) - (x0 - xs_g) * (y2 - ys_g)) / d
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -0.05) & (w1 >= -0.05) & (w2 >= -0.05)
            if not np.any(inside):
                continue

            iw0 = np.clip(w0[inside], 0.0, 1.0)
            iw1 = np.clip(w1[inside], 0.0, 1.0)
            iw2 = np.clip(w2[inside], 0.0, 1.0)
            wsum = iw0 + iw1 + iw2 + 1e-8
            iw0 /= wsum
            iw1 /= wsum
            iw2 /= wsum

            o0, o1, o2 = all_to[ti, 0], all_to[ti, 1], all_to[ti, 2]
            src_pts = iw0[:, None] * o0 + iw1[:, None] * o1 + iw2[:, None] * o2
            cols = sample_uvs(src_chan, src_pts)

            px_i = xs_g[inside].astype(np.int32)
            py_i = ys_g[inside].astype(np.int32)
            acc_col[py_i, px_i] += cols
            acc_cnt[py_i, px_i] += 1.0

        # 2. Dense line/interior sampling for 1D collapsed strips and solid swatches
        idx_1d = np.flatnonzero(~is_2d)
        if len(idx_1d) > 0:
            # Estimate max pixel span across all 1D strips to choose dense step count
            span_u = np.max(np.abs(px[idx_1d] - px[idx_1d, 0:1]), axis=1)
            span_v = np.max(np.abs(py[idx_1d] - py[idx_1d, 0:1]), axis=1)
            max_span = int(np.ceil(np.max(np.maximum(span_u, span_v)))) if len(idx_1d) > 0 else 1
            steps = max(4, min(64, max_span + 2))

            pts = []
            for i in range(steps + 1):
                for j in range(steps + 1 - i):
                    k = steps - i - j
                    pts.append((i / steps, j / steps, k / steps))
            bary_1d = np.array(pts, dtype=np.float32)  # (S, 3)

            dst_pts = np.einsum("sv,tvi->tsi", bary_1d, all_tg[idx_1d]).reshape((-1, 2))
            src_pts = np.einsum("sv,tvi->tsi", bary_1d, all_to[idx_1d]).reshape((-1, 2))
            cols = sample_uvs(src_chan, src_pts)
            xs = np.clip((dst_pts[:, 0] * w).astype(np.int32), 0, w - 1)
            ys = np.clip((dst_pts[:, 1] * h).astype(np.int32), 0, h - 1)
            np.add.at(acc_col, (ys, xs), cols)
            np.add.at(acc_cnt, (ys, xs), 1.0)

    valid = acc_cnt > 0
    out_buf = np.zeros((h, w, 4), dtype=np.float32)
    out_buf[valid] = acc_col[valid] / acc_cnt[valid, None]

    # Edge-clamped dilation into unmapped mipmap padding pixels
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
    out_name = f"{obj.name}_{src_image.name}_Remapped"
    existing = bpy.data.images.get(out_name)
    if existing is not None and tuple(existing.size) == (w, h):
        out_img = existing
    else:
        out_img = bpy.data.images.new(name=out_name, width=w, height=h, alpha=True)

    out_img.colorspace_settings.name = "Non-Color" if is_non_color else "sRGB"
    out_img.pixels.foreach_set(out_buf.astype(np.float32).ravel())
    out_img.pack()
    return out_img
