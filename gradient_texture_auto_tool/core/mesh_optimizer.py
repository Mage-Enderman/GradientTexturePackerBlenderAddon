from typing import Optional

import bmesh
import bpy
import numpy as np

from .gradient_solver import perceptual_distance
from .sampler import MaterialSampler, evaluate_mesh_faces


def _weights_match(v1, v2, deform_layer, tol: float = 0.02) -> bool:
    if deform_layer is None:
        return True
    d1 = v1[deform_layer]
    d2 = v2[deform_layer]
    keys = set(d1.keys()) | set(d2.keys())
    for k in keys:
        if abs(d1.get(k, 0.0) - d2.get(k, 0.0)) > tol:
            return False
    return True


def _shapes_match(v1, v2, shape_layers, tol: float = 1e-4) -> bool:
    for sl in shape_layers:
        delta1 = v1[sl] - v1.co
        delta2 = v2[sl] - v2.co
        if (delta1 - delta2).length > tol:
            return False
    return True


def optimize_mesh_for_gradients(
    mesh: bpy.types.Mesh,
    sampler: MaterialSampler,
    uv_layer_name: str,
    enable_subdiv: bool,
    subdiv_error_threshold: float,
    max_subdiv_depth: int,
    poly_budget: int,
    enable_flat_decimate: bool,
    preserve_rigging: bool,
    solid_threshold: float,
    strip_length: int,
    target_material_index: int = -1,
) -> dict:
    """
    Optionally subdivides high-error faces and/or decimates coplanar uniform-color faces,
    preserving UV coordinates, vertex groups (bone weights), and shape keys (blendshapes).
    """
    stats = {"subdiv_passes": 0, "edges_split": 0, "edges_dissolved": 0}

    # 1. Adaptive Subdivision (batched error evaluation)
    if enable_subdiv:
        for _pass in range(max_subdiv_depth):
            if poly_budget > 0 and len(mesh.polygons) >= poly_budget:
                break

            eval_data = evaluate_mesh_faces(
                mesh=mesh,
                sampler=sampler,
                uv_layer_name=uv_layer_name,
                strip_length=strip_length,
                solid_threshold=solid_threshold,
                include_rm=False,
                target_material_index=target_material_index,
            )
            high_err_local = np.flatnonzero(eval_data["fit_errors"] > subdiv_error_threshold)
            if len(high_err_local) == 0:
                break

            high_err_faces = set(int(eval_data["proc_indices"][i]) for i in high_err_local)

            bm = bmesh.new()
            bm.from_mesh(mesh)
            bm.faces.ensure_lookup_table()
            edges_to_split = {e for f in bm.faces if f.index in high_err_faces for e in f.edges}
            if not edges_to_split:
                bm.free()
                break

            if poly_budget > 0 and len(bm.faces) + len(edges_to_split) > poly_budget:
                max_edges = max(1, poly_budget - len(bm.faces))
                edges_list = list(edges_to_split)[:max_edges]
            else:
                edges_list = list(edges_to_split)

            bmesh.ops.subdivide_edges(
                bm,
                edges=edges_list,
                cuts=1,
                use_grid_fill=True,
                smooth=0.0,
            )
            stats["subdiv_passes"] += 1
            stats["edges_split"] += len(edges_list)
            bm.normal_update()
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()

    # 2. Optional Flat-Region Decimation
    if enable_flat_decimate:
        eval_data = evaluate_mesh_faces(
            mesh=mesh,
            sampler=sampler,
            uv_layer_name=uv_layer_name,
            strip_length=strip_length,
            solid_threshold=solid_threshold,
            include_rm=False,
            target_material_index=target_material_index,
        )
        solid_local = np.flatnonzero(eval_data["is_solid"])
        face_solids = {
            int(eval_data["proc_indices"][i]): eval_data["solid_colors"][i]
            for i in solid_local
        }

        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()

        deform_layer = bm.verts.layers.deform.active if preserve_rigging else None
        shape_layers = list(bm.verts.layers.shape) if preserve_rigging else []

        edges_to_dissolve = []
        for edge in bm.edges:
            if len(edge.link_faces) != 2:
                continue
            f1, f2 = edge.link_faces[0], edge.link_faces[1]
            if f1.material_index != f2.material_index:
                continue
            if f1.index not in face_solids or f2.index not in face_solids:
                continue
            if f1.normal.angle(f2.normal, 1.0) > 0.087:
                continue
            if float(perceptual_distance(face_solids[f1.index], face_solids[f2.index])) > solid_threshold:
                continue
            if preserve_rigging:
                v1, v2 = edge.verts[0], edge.verts[1]
                if not _weights_match(v1, v2, deform_layer):
                    continue
                if not _shapes_match(v1, v2, shape_layers):
                    continue
            edges_to_dissolve.append(edge)

        if edges_to_dissolve:
            bmesh.ops.dissolve_edges(
                bm,
                edges=edges_to_dissolve,
                use_verts=True,
                use_face_split=False,
            )
            stats["edges_dissolved"] = len(edges_to_dissolve)
            bm.normal_update()
            bm.to_mesh(mesh)
        bm.free()
        mesh.update()

    return stats
