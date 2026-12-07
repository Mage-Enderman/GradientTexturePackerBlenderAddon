from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import bpy
import numpy as np


@dataclass
class ChannelSource:
    """Represents a texture or constant fallback for a material channel."""
    pixels: Optional[np.ndarray]  # (H, W, 4) float32 in [0, 1], bottom-to-top
    constant: np.ndarray          # (4,) float32
    extension: str = "REPEAT"     # REPEAT | EXTEND | CLIP


def _load_image_array(
    image: bpy.types.Image,
    cache: Dict[str, np.ndarray],
    max_res: int = 0,
) -> Optional[np.ndarray]:
    if image is None:
        return None
    key = f"{image.name_full}@{max_res}"
    if key in cache:
        return cache[key]

    w, h = image.size[0], image.size[1]
    if w == 0 or h == 0:
        return None

    buf = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(buf)
    arr = buf.reshape((h, w, 4))

    if max_res > 0:
        while max(arr.shape[0], arr.shape[1]) > max_res and arr.shape[0] >= 2 and arr.shape[1] >= 2:
            nh = (arr.shape[0] // 2) * 2
            nw = (arr.shape[1] // 2) * 2
            arr = arr[:nh, :nw].reshape(nh // 2, 2, nw // 2, 2, 4).mean(axis=(1, 3))

    cache[key] = arr
    return arr


def _find_upstream_image_node(socket) -> Optional[bpy.types.ShaderNodeTexImage]:
    """Walk upstream from a shader input socket to find the primary Image Texture node."""
    if not socket or not socket.is_linked:
        return None

    visited = set()
    stack = [socket.links[0].from_node]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        if node.type == "TEX_IMAGE" and node.image is not None:
            return node
        for inp in node.inputs:
            if inp.is_linked:
                stack.append(inp.links[0].from_node)
    return None


def _extract_socket_source(
    socket,
    default_val: Tuple[float, float, float, float],
    img_cache: Dict[str, np.ndarray],
    max_res: int = 0,
) -> ChannelSource:
    tex_node = _find_upstream_image_node(socket)
    if tex_node is not None:
        arr = _load_image_array(tex_node.image, img_cache, max_res=max_res)
        if arr is not None:
            ext = getattr(tex_node, "extension", "REPEAT")
            return ChannelSource(pixels=arr, constant=np.array(default_val, dtype=np.float32), extension=ext)

    if socket is not None and hasattr(socket, "default_value"):
        val = socket.default_value
        if isinstance(val, (int, float)):
            c = np.array([float(val), float(val), float(val), 1.0], dtype=np.float32)
        else:
            c = np.array([float(val[0]), float(val[1]), float(val[2]), float(val[3]) if len(val) > 3 else 1.0], dtype=np.float32)
        return ChannelSource(pixels=None, constant=c)

    return ChannelSource(pixels=None, constant=np.array(default_val, dtype=np.float32))


class MaterialSampler:
    """Extracts and samples Base Color, Roughness, and Metallic for all material slots on an object."""

    def __init__(self, obj: bpy.types.Object, max_input_res: int = 0):
        self.img_cache: Dict[str, np.ndarray] = {}
        self.slots: List[Dict[str, ChannelSource]] = []
        self.max_source_res: Tuple[int, int] = (0, 0)
        self.max_input_res = max_input_res

        if not obj.material_slots:
            self.slots.append({
                "base_color": ChannelSource(None, np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32)),
                "roughness": ChannelSource(None, np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)),
                "metallic": ChannelSource(None, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
            })
            return

        for slot in obj.material_slots:
            mat = slot.material
            if mat is None or mat.node_tree is None:
                self.slots.append({
                    "base_color": ChannelSource(None, np.array([0.8, 0.8, 0.8, 1.0], dtype=np.float32)),
                    "roughness": ChannelSource(None, np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)),
                    "metallic": ChannelSource(None, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)),
                })
                continue

            nodes = mat.node_tree.nodes
            principled = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
            emission = next((n for n in nodes if n.type == "EMISSION"), None)

            if principled is not None:
                bc = _extract_socket_source(principled.inputs.get("Base Color"), (0.8, 0.8, 0.8, 1.0), self.img_cache, self.max_input_res)
                rg = _extract_socket_source(principled.inputs.get("Roughness"), (0.5, 0.5, 0.5, 1.0), self.img_cache, self.max_input_res)
                mt = _extract_socket_source(principled.inputs.get("Metallic"), (0.0, 0.0, 0.0, 1.0), self.img_cache, self.max_input_res)
            elif emission is not None:
                bc = _extract_socket_source(emission.inputs.get("Color"), (0.8, 0.8, 0.8, 1.0), self.img_cache, self.max_input_res)
                rg = ChannelSource(None, np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32))
                mt = ChannelSource(None, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
            else:
                out = next((n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
                surf = out.inputs.get("Surface") if out else None
                bc = _extract_socket_source(surf, (0.8, 0.8, 0.8, 1.0), self.img_cache, self.max_input_res)
                rg = ChannelSource(None, np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32))
                mt = ChannelSource(None, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))

            if bc.pixels is not None:
                h, w = bc.pixels.shape[:2]
                if w * h > self.max_source_res[0] * self.max_source_res[1]:
                    self.max_source_res = (w, h)

            self.slots.append({"base_color": bc, "roughness": rg, "metallic": mt})

    def get_source(self, material_index: int, channel: str = "base_color") -> ChannelSource:
        if 0 <= material_index < len(self.slots):
            return self.slots[material_index][channel]
        return self.slots[0][channel]


def sample_uvs(source: ChannelSource, uvs: np.ndarray) -> np.ndarray:
    """Vectorized bilinear UV sampling. uvs: (N, 2) -> (N, 4) float32."""
    n = len(uvs)
    if source.pixels is None:
        return np.broadcast_to(source.constant, (n, 4)).copy()

    arr = source.pixels
    h, w = arr.shape[:2]
    u = uvs[:, 0].astype(np.float32)
    v = uvs[:, 1].astype(np.float32)

    if source.extension == "REPEAT":
        u = np.mod(u, 1.0)
        v = np.mod(v, 1.0)
    else:
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0)

    px = u * w - 0.5
    py = v * h - 0.5

    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    fx = (px - x0)[:, None]
    fy = (py - y0)[:, None]

    if source.extension == "REPEAT":
        x1 = (x0 + 1) % w
        y1 = (y0 + 1) % h
        x0 = x0 % w
        y0 = y0 % h
    else:
        x0 = np.clip(x0, 0, w - 1)
        y0 = np.clip(y0, 0, h - 1)
        x1 = np.clip(x0 + 1, 0, w - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)

    c00 = arr[y0, x0]
    c10 = arr[y0, x1]
    c01 = arr[y1, x0]
    c11 = arr[y1, x1]

    c0 = c00 * (1.0 - fx) + c10 * fx
    c1 = c01 * (1.0 - fx) + c11 * fx
    return c0 * (1.0 - fy) + c1 * fy


def generate_barycentric_grid(steps: int = 4, inset: float = 0.02) -> np.ndarray:
    """Returns (M, 3) barycentric coordinates covering a triangle, slightly inset from UV seams."""
    pts = []
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            k = steps - i - j
            pts.append((i / steps, j / steps, k / steps))
    arr = np.array(pts, dtype=np.float32)
    if inset > 0.0:
        arr = arr * (1.0 - inset) + (inset / 3.0)
    return arr


_DEFAULT_BARY = generate_barycentric_grid(4)


def sample_polygon_uvs(
    source: ChannelSource,
    loop_uvs: np.ndarray,
    bary_grid: np.ndarray = _DEFAULT_BARY,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Samples interior points of a polygon (fan-triangulated from vertex 0) in UV space.
    Returns (sample_uvs: (K, 2), sample_colors: (K, 4)).
    """
    n_verts = len(loop_uvs)
    if n_verts < 3:
        cols = sample_uvs(source, loop_uvs)
        return loop_uvs, cols

    all_uvs = []
    uv0 = loop_uvs[0]
    for idx in range(1, n_verts - 1):
        uv1 = loop_uvs[idx]
        uv2 = loop_uvs[idx + 1]
        tri_uvs = (
            bary_grid[:, 0:1] * uv0
            + bary_grid[:, 1:2] * uv1
            + bary_grid[:, 2:3] * uv2
        )
        all_uvs.append(tri_uvs)

    pts_uv = np.vstack(all_uvs)
    colors = sample_uvs(source, pts_uv)
    return pts_uv, colors


def evaluate_mesh_faces(
    mesh: bpy.types.Mesh,
    sampler: MaterialSampler,
    uv_layer_name: str,
    strip_length: int,
    solid_threshold: float,
    include_rm: bool = False,
    target_material_index: int = -1,
):
    """
    Fast batched evaluation of all faces (or faces matching target_material_index >= 0)
    on a Blender mesh using foreach_get + vectorized NumPy sampling and fitting.
    Returns dict with arrays:
      face_mask: (F,) bool (which faces were processed)
      is_solid: (P,) bool (for processed faces)
      solid_colors: (P, 4)
      strip_colors: (P, L, 4)
      fit_errors: (P,)
      rm_solids: (P, 2)
      rm_strips: (P, L, 2)
      loop_ts_list: list of length P, each (N_loops,) float32
    """
    from .gradient_solver import fit_triangles_batch

    n_polys = len(mesh.polygons)
    n_loops = len(mesh.loops)
    uv_layer = mesh.uv_layers.get(uv_layer_name) or mesh.uv_layers.active

    loop_uvs_all = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.uv.foreach_get("vector", loop_uvs_all)
    loop_uvs_all = loop_uvs_all.reshape((n_loops, 2))

    loop_starts = np.empty(n_polys, dtype=np.int32)
    loop_totals = np.empty(n_polys, dtype=np.int32)
    mat_indices = np.empty(n_polys, dtype=np.int32)
    loop_verts = np.empty(n_loops, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_starts)
    mesh.polygons.foreach_get("loop_total", loop_totals)
    mesh.polygons.foreach_get("material_index", mat_indices)
    mesh.loops.foreach_get("vertex_index", loop_verts)

    if target_material_index >= 0:
        face_mask = mat_indices == target_material_index
    else:
        face_mask = np.ones(n_polys, dtype=bool)

    proc_indices = np.flatnonzero(face_mask)
    p_count = len(proc_indices)

    is_solid = np.ones(p_count, dtype=bool)
    solid_colors = np.zeros((p_count, 4), dtype=np.float32)
    strip_colors = np.zeros((p_count, strip_length, 4), dtype=np.float32)
    fit_errors = np.zeros(p_count, dtype=np.float32)
    rm_solids = np.zeros((p_count, 2), dtype=np.float32)
    rm_strips = np.zeros((p_count, strip_length, 2), dtype=np.float32)
    loop_ts_list = [None] * p_count
    loop_colors_list = [None] * p_count

    if p_count == 0:
        return {
            "face_mask": face_mask,
            "proc_indices": proc_indices,
            "is_solid": is_solid,
            "solid_colors": solid_colors,
            "strip_colors": strip_colors,
            "fit_errors": fit_errors,
            "rm_solids": rm_solids,
            "rm_strips": rm_strips,
            "loop_ts_list": loop_ts_list,
            "loop_colors_list": loop_colors_list,
        }

    # Use a 10-point barycentric grid so small features (e.g. belly button, lip corners) are captured
    bary_tri = generate_barycentric_grid(3, inset=0.02)  # (10, 3)

    # Group processed faces by (material_index, loop_total) for pure-NumPy batching
    proc_mats = mat_indices[proc_indices]
    proc_tots = loop_totals[proc_indices]

    unique_mats = np.unique(proc_mats)
    for m_idx in unique_mats:
        m_mask = proc_mats == m_idx
        bc_src = sampler.get_source(int(m_idx), "base_color")
        mt_src = sampler.get_source(int(m_idx), "metallic") if include_rm else None
        rg_src = sampler.get_source(int(m_idx), "roughness") if include_rm else None

        # Triangles (loop_total == 3) and Quads (loop_total == 4)
        for v_count in (3, 4):
            grp_local = np.flatnonzero(m_mask & (proc_tots == v_count))
            if len(grp_local) == 0:
                continue

            poly_ids = proc_indices[grp_local]
            starts = loop_starts[poly_ids]  # (G,)
            offsets = np.arange(v_count, dtype=np.int32)[None, :]
            l_idx = starts[:, None] + offsets  # (G, V)
            g_loop_uvs = loop_uvs_all[l_idx]   # (G, V, 2)

            if v_count == 3:
                # (G, 6, 2)
                pts_uv = np.einsum("sv,gvi->gsi", bary_tri, g_loop_uvs)
            else:
                # Fan quad into 2 triangles: (0,1,2) and (0,2,3) -> (G, 12, 2)
                t0 = np.einsum("sv,gvi->gsi", bary_tri, g_loop_uvs[:, [0, 1, 2], :])
                t1 = np.einsum("sv,gvi->gsi", bary_tri, g_loop_uvs[:, [0, 2, 3], :])
                pts_uv = np.concatenate([t0, t1], axis=1)

            g_count, s_count, _ = pts_uv.shape
            flat_pts = pts_uv.reshape((-1, 2))
            cols = sample_uvs(bc_src, flat_pts).reshape((g_count, s_count, 4))
            v_cols = sample_uvs(bc_src, g_loop_uvs.reshape((-1, 2))).reshape((g_count, v_count, 4))

            rm_cols = None
            if include_rm:
                mt_v = sample_uvs(mt_src, flat_pts)[:, 0]
                rg_v = sample_uvs(rg_src, flat_pts)[:, 0]
                rm_cols = np.stack([mt_v, rg_v], axis=1).reshape((g_count, s_count, 2))

            b_solid, b_scol, b_strip, b_lts, b_err, b_rms, b_rmst = fit_triangles_batch(
                g_loop_uvs, pts_uv, cols, strip_length, solid_threshold, rm_cols
            )

            is_solid[grp_local] = b_solid
            solid_colors[grp_local] = b_scol
            strip_colors[grp_local] = b_strip
            fit_errors[grp_local] = b_err
            rm_solids[grp_local] = b_rms
            rm_strips[grp_local] = b_rmst
            for k, p_loc in enumerate(grp_local):
                loop_ts_list[p_loc] = b_lts[k]
                loop_colors_list[p_loc] = v_cols[k]

        # Fallback for N-gons (loop_total >= 5 or < 3)
        ngon_local = np.flatnonzero(m_mask & (proc_tots != 3) & (proc_tots != 4))
        for p_loc in ngon_local:
            p_id = proc_indices[p_loc]
            st = loop_starts[p_id]
            tot = loop_totals[p_id]
            l_uvs = loop_uvs_all[st:st + tot]
            pts_uv, cols = sample_polygon_uvs(bc_src, l_uvs, bary_tri)
            v_cols_ng = sample_uvs(bc_src, l_uvs)
            rm_cols = None
            if include_rm:
                mt_v = sample_uvs(mt_src, pts_uv)[:, 0]
                rg_v = sample_uvs(rg_src, pts_uv)[:, 0]
                rm_cols = np.stack([mt_v, rg_v], axis=1)
            b_solid, b_scol, b_strip, b_lts, b_err, b_rms, b_rmst = fit_triangles_batch(
                l_uvs[None, :, :], pts_uv[None, :, :], cols[None, :, :], strip_length, solid_threshold,
                rm_cols[None, :, :] if rm_cols is not None else None
            )
            is_solid[p_loc] = b_solid[0]
            solid_colors[p_loc] = b_scol[0]
            strip_colors[p_loc] = b_strip[0]
            fit_errors[p_loc] = b_err[0]
            rm_solids[p_loc] = b_rms[0]
            rm_strips[p_loc] = b_rmst[0]
            loop_ts_list[p_loc] = b_lts[0]
            loop_colors_list[p_loc] = v_cols_ng

    return {
        "face_mask": face_mask,
        "proc_indices": proc_indices,
        "mat_indices": proc_mats,
        "loop_uvs_all": loop_uvs_all,
        "loop_starts": loop_starts,
        "loop_totals": loop_totals,
        "is_solid": is_solid,
        "solid_colors": solid_colors,
        "strip_colors": strip_colors,
        "fit_errors": fit_errors,
        "rm_solids": rm_solids,
        "rm_strips": rm_strips,
        "loop_ts_list": loop_ts_list,
        "loop_colors_list": loop_colors_list,
    }


def sample_2d_detail_tiles(
    sampler: MaterialSampler,
    eval_data: dict,
    tile_face_locs: np.ndarray,
    tile_size: int,
    include_rm: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Samples a (T, T, 4) 2D texture tile from the original source texture(s)
    for each face in tile_face_locs.
    Returns (color_tiles: (N, T, T, 4), rm_tiles: (N, T, T, 2) or None).
    """
    n = len(tile_face_locs)
    t = max(4, int(tile_size))
    color_tiles = np.zeros((n, t, t, 4), dtype=np.float32)
    rm_tiles = np.zeros((n, t, t, 2), dtype=np.float32) if include_rm else None

    if n == 0:
        return color_tiles, rm_tiles

    proc_indices = eval_data["proc_indices"]
    mat_indices = eval_data["mat_indices"]
    loop_uvs_all = eval_data["loop_uvs_all"]
    loop_starts = eval_data["loop_starts"]
    loop_totals = eval_data["loop_totals"]

    # Grid coordinates (T, T) in [0, 1]
    gs = np.linspace(0.0, 1.0, t, dtype=np.float32)
    ss, tt = np.meshgrid(gs, gs, indexing="xy")  # (T, T): ss=x(u), tt=y(v)
    ss_f = ss.ravel()[:, None]  # (T*T, 1)
    tt_f = tt.ravel()[:, None]

    for i, f_loc in enumerate(tile_face_locs):
        p_id = int(proc_indices[f_loc])
        st = int(loop_starts[p_id])
        tot = int(loop_totals[p_id])
        uvs = loop_uvs_all[st:st + tot]
        m_idx = int(mat_indices[f_loc])

        if tot >= 4:
            # Bilinear quad UV mapping: v0=(0,0), v1=(1,0), v2=(1,1), v3=(0,1)
            pts = (
                (1.0 - ss_f) * (1.0 - tt_f) * uvs[0]
                + ss_f * (1.0 - tt_f) * uvs[1]
                + ss_f * tt_f * uvs[2]
                + (1.0 - ss_f) * tt_f * uvs[3]
            )
        elif tot == 3:
            # Triangle affine mapping: clamp ss+tt <= 1 so upper-right half doesn't sample outside triangle
            s_sum = ss_f + tt_f
            over = s_sum > 1.0
            s_c = np.where(over, ss_f / np.maximum(s_sum, 1e-6), ss_f)
            t_c = np.where(over, tt_f / np.maximum(s_sum, 1e-6), tt_f)
            pts = (
                (1.0 - s_c - t_c) * uvs[0]
                + s_c * uvs[1]
                + t_c * uvs[2]
            )
        else:
            pts = np.broadcast_to(uvs[0], (t * t, 2)).copy()

        bc_src = sampler.get_source(m_idx, "base_color")
        color_tiles[i] = sample_uvs(bc_src, pts).reshape((t, t, 4))

        if include_rm and rm_tiles is not None:
            mt_src = sampler.get_source(m_idx, "metallic")
            rg_src = sampler.get_source(m_idx, "roughness")
            mt_v = sample_uvs(mt_src, pts)[:, 0].reshape((t, t))
            rg_v = sample_uvs(rg_src, pts)[:, 0].reshape((t, t))
            rm_tiles[i, :, :, 0] = mt_v
            rm_tiles[i, :, :, 1] = rg_v

    return color_tiles, rm_tiles
