from typing import List, Optional

import bpy
import numpy as np


def create_comparison_object(
    src_obj: bpy.types.Object,
    comparison_offset: float,
) -> bpy.types.Object:
    """Duplicates src_obj and its mesh data non-destructively for side-by-side comparison."""
    dst_obj = src_obj.copy()
    dst_obj.data = src_obj.data.copy()
    dst_obj.name = f"{src_obj.name}_Gradient"
    dst_obj.data.name = f"{src_obj.data.name}_Gradient"
    dst_obj["gradtex_source_obj"] = src_obj.name

    for col in src_obj.users_collection:
        col.objects.link(dst_obj)
    if not src_obj.users_collection:
        bpy.context.scene.collection.objects.link(dst_obj)

    dst_obj.location.x += comparison_offset
    return dst_obj


def apply_uvs_and_backup(
    mesh: bpy.types.Mesh,
    src_uv_name: str,
    face_uvs: List[np.ndarray],
    proc_indices: Optional[np.ndarray] = None,
) -> None:
    """
    Renames the original UV layer to '<name> (original)' and creates/activates 'GradientUV'
    using fast vectorized foreach_get / foreach_set.
    If proc_indices is provided, only those polygons' UVs are overwritten (preserving others).
    """
    orig_layer = mesh.uv_layers.get(src_uv_name)
    if orig_layer is not None and not orig_layer.name.endswith(" (original)"):
        orig_layer.name = f"{orig_layer.name} (original)"

    n_loops = len(mesh.loops)
    flat_uvs = np.zeros(n_loops * 2, dtype=np.float32)
    if orig_layer is not None:
        orig_layer.uv.foreach_get("vector", flat_uvs)
    flat_uvs = flat_uvs.reshape((n_loops, 2))

    grad_layer = mesh.uv_layers.get("GradientUV")
    if grad_layer is None:
        grad_layer = mesh.uv_layers.new(name="GradientUV")

    mesh.uv_layers.active = grad_layer
    grad_layer.active_render = True

    n_polys = len(mesh.polygons)
    loop_starts = np.empty(n_polys, dtype=np.int32)
    loop_totals = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_starts)
    mesh.polygons.foreach_get("loop_total", loop_totals)

    if proc_indices is None:
        all_uvs = np.vstack(face_uvs).astype(np.float32)
        if len(all_uvs) == n_loops:
            flat_uvs = all_uvs
        else:
            for p_idx in range(n_polys):
                st = loop_starts[p_idx]
                tot = loop_totals[p_idx]
                flat_uvs[st:st + tot] = face_uvs[p_idx]
    else:
        for k, p_idx in enumerate(proc_indices):
            st = loop_starts[p_idx]
            tot = loop_totals[p_idx]
            flat_uvs[st:st + tot] = face_uvs[k]

    grad_layer.uv.foreach_set("vector", flat_uvs.ravel())
    mesh.update()


def build_gradient_material(
    mat_name: str,
    color_image: bpy.types.Image,
    rm_image: Optional[bpy.types.Image],
    shader_type: str,
    interpolation: str,
    detail_image: Optional[bpy.types.Image] = None,
    detail_mask_image: Optional[bpy.types.Image] = None,
    detail_uv_name: str = "",
    decals: Optional[list] = None,
) -> bpy.types.Material:
    """Creates a clean Blender 5.2 material wired to the gradient atlas (with optional Poiyomi preview)."""
    mat = bpy.data.materials.new(name=mat_name)
    if mat.node_tree is None:
        mat.use_nodes = True

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (900, 0)

    tex_color = nodes.new("ShaderNodeTexImage")
    tex_color.location = (-350, 120)
    tex_color.image = color_image
    tex_color.interpolation = interpolation
    tex_color.extension = "EXTEND"

    color_out_socket = tex_color.outputs["Color"]

    uv1_node = None
    if detail_uv_name and (detail_image is not None or (decals and len(decals) > 0)):
        uv1_node = nodes.new("ShaderNodeUVMap")
        uv1_node.location = (-850, -180)
        uv1_node.uv_map = detail_uv_name

    if detail_image is not None:
        tex_detail = nodes.new("ShaderNodeTexImage")
        tex_detail.location = (-350, -120)
        tex_detail.image = detail_image
        tex_detail.interpolation = "Linear"
        tex_detail.extension = "EXTEND"
        if uv1_node is not None:
            links.new(uv1_node.outputs["UV"], tex_detail.inputs["Vector"])

        mix_node = nodes.new("ShaderNodeMix")
        mix_node.data_type = "RGBA"
        mix_node.blend_type = "MULTIPLY"
        mix_node.location = (-50, 120)

        if detail_mask_image is not None:
            tex_mask = nodes.new("ShaderNodeTexImage")
            tex_mask.location = (-350, -380)
            tex_mask.image = detail_mask_image
            tex_mask.interpolation = "Linear"
            tex_mask.extension = "EXTEND"
            if uv1_node is not None:
                links.new(uv1_node.outputs["UV"], tex_mask.inputs["Vector"])
            links.new(tex_mask.outputs["Color"], mix_node.inputs["Factor"])
        else:
            mix_node.inputs["Factor"].default_value = 1.0

        links.new(color_out_socket, mix_node.inputs[6])
        links.new(tex_detail.outputs["Color"], mix_node.inputs[7])
        color_out_socket = mix_node.outputs[2]

    if decals:
        for idx, dec in enumerate(decals):
            px, py = dec["pos"]
            sx, sy = max(dec["scale"][0], 1e-4), max(dec["scale"][1], 1e-4)

            mapping = nodes.new("ShaderNodeMapping")
            mapping.vector_type = "POINT"
            mapping.location = (-600, -560 - idx * 260)
            mapping.inputs["Location"].default_value = (0.5 - px / sx, 0.5 - py / sy, 0.0)
            mapping.inputs["Scale"].default_value = (1.0 / sx, 1.0 / sy, 1.0)
            if uv1_node is not None:
                links.new(uv1_node.outputs["UV"], mapping.inputs["Vector"])

            tex_dec = nodes.new("ShaderNodeTexImage")
            tex_dec.location = (-350, -560 - idx * 260)
            tex_dec.image = dec["image"]
            tex_dec.interpolation = "Linear"
            tex_dec.extension = "CLIP"
            links.new(mapping.outputs["Vector"], tex_dec.inputs["Vector"])

            mix_dec = nodes.new("ShaderNodeMix")
            mix_dec.data_type = "RGBA"
            mix_dec.blend_type = "MIX"
            mix_dec.location = (180 + idx * 200, 120)
            links.new(tex_dec.outputs["Alpha"], mix_dec.inputs["Factor"])
            links.new(color_out_socket, mix_dec.inputs[6])
            links.new(tex_dec.outputs["Color"], mix_dec.inputs[7])
            color_out_socket = mix_dec.outputs[2]

    if shader_type == "UNLIT":
        em = nodes.new("ShaderNodeEmission")
        em.location = (650, 120)
        links.new(color_out_socket, em.inputs["Color"])
        links.new(em.outputs["Emission"], out_node.inputs["Surface"])
    else:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (650, 120)
        links.new(color_out_socket, bsdf.inputs["Base Color"])
        links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

        if rm_image is not None:
            tex_rm = nodes.new("ShaderNodeTexImage")
            tex_rm.location = (250, -220)
            tex_rm.image = rm_image
            tex_rm.interpolation = interpolation
            tex_rm.extension = "EXTEND"

            sep = nodes.new("ShaderNodeSeparateColor")
            sep.location = (480, -220)
            links.new(tex_rm.outputs["Color"], sep.inputs["Color"])
            links.new(sep.outputs["Red"], bsdf.inputs["Metallic"])
            links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])

    return mat


def assign_material_scope(
    obj: bpy.types.Object,
    mat: bpy.types.Material,
    target_material_index: int = -1,
) -> None:
    if target_material_index >= 0 and target_material_index < len(obj.data.materials):
        obj.data.materials[target_material_index] = mat
    else:
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        n_polys = len(obj.data.polygons)
        if n_polys > 0:
            obj.data.polygons.foreach_set("material_index", np.zeros(n_polys, dtype=np.int32))


def apply_preview_to_original(preview_obj: bpy.types.Object) -> bpy.types.Object:
    """
    Replaces the original object's mesh data with the preview object's optimized mesh
    (preserving object-level modifiers/constraints/parenting and '<UV> (original)' backup),
    then removes the temporary preview object.
    """
    src_name = preview_obj.get("gradtex_source_obj", "")
    src_obj = bpy.data.objects.get(src_name) if src_name else None
    if src_obj is None or src_obj == preview_obj:
        raise ValueError("Could not find the original source object for this preview.")

    old_mesh = src_obj.data
    new_mesh = preview_obj.data
    orig_mesh_name = old_mesh.name

    src_obj.data = new_mesh
    bpy.data.objects.remove(preview_obj, do_unlink=True)

    if old_mesh.users == 0:
        bpy.data.meshes.remove(old_mesh)
    new_mesh.name = orig_mesh_name
    return src_obj
