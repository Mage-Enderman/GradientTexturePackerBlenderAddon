import os
import time

import bpy
import numpy as np

from .core.atlas_packer import (
    can_fit_in_atlas,
    compute_max_detail_tiles,
    compute_optimal_strip_length,
    pack_gradient_atlas,
)
from .core.gradient_solver import cluster_gradients_fast, fit_palette_to_capacity, smooth_shared_strip_ts
from .core.material_builder import (
    apply_preview_to_original,
    apply_uvs_and_backup,
    assign_material_scope,
    build_gradient_material,
    create_comparison_object,
)
from .core.mesh_optimizer import optimize_mesh_for_gradients
from .core.palette_matcher import match_existing_palette
from .core.poiyomi_helper import (
    bake_poiyomi_decals,
    bake_poiyomi_detail_textures,
    bake_poiyomi_rgba_texture,
    bake_poiyomi_rgba_vertex_colors,
    reorder_uvs_for_poiyomi,
)
from .core.sampler import MaterialSampler, evaluate_mesh_faces, sample_2d_detail_tiles
from .core.uv_remapper import find_uv_layers, remap_texture_to_gradient_uv


def _format_atlas_name(prefix: str, base_size: int, scale: int) -> str:
    scaled = base_size * max(1, int(scale))
    if base_size == scaled:
        return f"{prefix}_GradAtlas_B{base_size}"
    return f"{prefix}_GradAtlas_B{base_size}xS{scaled}"


def _resolve_interpolation(props) -> str:
    if props.texture_filtering != "AUTO":
        return props.texture_filtering
    if props.mode == "MATCH_PALETTE":
        return "Closest"
    if props.mipmap_padding >= 1 or props.strip_width >= 2:
        return "Linear"
    return "Closest"


def _get_target_objects(context, props):
    if props.object_scope == "SELECTED":
        objs = [
            o for o in context.selected_objects
            if o.type == "MESH" and o.data.uv_layers.active is not None
        ]
        if objs:
            return objs
    obj = context.active_object
    if obj is not None and obj.type == "MESH" and obj.data.uv_layers.active is not None:
        return [obj]
    return []


class GRADTEX_OT_generate(bpy.types.Operator):
    bl_idname = "gradtex.generate"
    bl_label = "Generate Gradient Texture"
    bl_description = "Create non-destructive gradient-textured copies with remapped UVs"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        props = context.scene.gradient_tex_props
        return len(_get_target_objects(context, props)) > 0

    def execute(self, context):
        t0 = time.perf_counter()
        props = context.scene.gradient_tex_props
        targets = _get_target_objects(context, props)

        if not targets:
            self.report({"ERROR"}, "No valid mesh objects with active UVs selected.")
            return {"CANCELLED"}

        if props.mode == "MATCH_PALETTE" and props.existing_palette_image is None:
            self.report({"ERROR"}, "Select an Existing Palette image first.")
            return {"CANCELLED"}

        interp = _resolve_interpolation(props)
        shared_mode = (props.object_scope == "SELECTED" and props.share_atlas and len(targets) > 1 and props.mode == "AUTO_ATLAS")

        per_obj_data = []
        total_orig_polys = 0
        total_new_polys = 0
        max_src_res = (0, 0)

        max_in_res = int(props.input_max_resolution)
        for src_obj in targets:
            sampler = MaterialSampler(src_obj, max_input_res=max_in_res)
            if sampler.max_source_res[0] * sampler.max_source_res[1] > max_src_res[0] * max_src_res[1]:
                max_src_res = sampler.max_source_res

            orig_uv_name = src_obj.data.uv_layers.active.name
            total_orig_polys += len(src_obj.data.polygons)

            target_mat_idx = src_obj.active_material_index if props.material_scope == "ACTIVE" else -1
            if target_mat_idx >= len(src_obj.material_slots):
                target_mat_idx = -1

            dst_obj = create_comparison_object(src_obj, props.comparison_offset)
            mesh = dst_obj.data

            if props.enable_adaptive_subdiv or props.enable_flat_decimate:
                optimize_mesh_for_gradients(
                    mesh=mesh,
                    sampler=sampler,
                    uv_layer_name=orig_uv_name,
                    enable_subdiv=props.enable_adaptive_subdiv,
                    subdiv_error_threshold=props.subdiv_error_threshold,
                    max_subdiv_depth=props.max_subdiv_depth,
                    poly_budget=props.poly_budget,
                    enable_flat_decimate=props.enable_flat_decimate,
                    preserve_rigging=props.preserve_rigging,
                    solid_threshold=props.solid_threshold,
                    strip_length=props.strip_length,
                    target_material_index=target_mat_idx,
                )

            total_new_polys += len(mesh.polygons)
            eval_data = evaluate_mesh_faces(
                mesh=mesh,
                sampler=sampler,
                uv_layer_name=orig_uv_name,
                strip_length=props.strip_length,
                solid_threshold=props.solid_threshold,
                include_rm=(props.include_roughness_metallic and props.mode == "AUTO_ATLAS"),
                target_material_index=target_mat_idx,
            )

            per_obj_data.append({
                "src_obj": src_obj,
                "dst_obj": dst_obj,
                "sampler": sampler,
                "orig_uv_name": orig_uv_name,
                "target_mat_idx": target_mat_idx,
                "eval_data": eval_data,
            })

        new_w, new_h = 0, 0
        palette_info = ""
        atlas_tip = ""
        poiyomi_notes = []
        created_previews = []

        if shared_mode:
            # Combine all objects' evaluated faces into one shared atlas
            all_is_solid = np.concatenate([d["eval_data"]["is_solid"] for d in per_obj_data])
            all_solid_cols = np.concatenate([d["eval_data"]["solid_colors"] for d in per_obj_data])
            all_strip_cols = np.concatenate([d["eval_data"]["strip_colors"] for d in per_obj_data])
            all_rm_solids = np.concatenate([d["eval_data"]["rm_solids"] for d in per_obj_data])
            all_rm_strips = np.concatenate([d["eval_data"]["rm_strips"] for d in per_obj_data])
            all_fit_errs = np.concatenate([d["eval_data"]["fit_errors"] for d in per_obj_data])
            all_loop_ts = []
            all_loop_cols = []
            for d in per_obj_data:
                all_loop_ts.extend(d["eval_data"]["loop_ts_list"])
                all_loop_cols.extend(d["eval_data"]["loop_colors_list"])

            def _fits_target(n_st, n_so, n_pa=0):
                return can_fit_in_atlas(
                    n_st, n_so,
                    int(props.atlas_size), int(props.resolution_scale),
                    props.strip_width, props.strip_length, props.mipmap_padding,
                    n_patches=n_pa,
                )

            if props.auto_fit_atlas:
                clustered, used_tol = fit_palette_to_capacity(
                    is_solid=all_is_solid,
                    solid_colors=all_solid_cols,
                    strip_colors=all_strip_cols,
                    rm_solids=all_rm_solids,
                    rm_strips=all_rm_strips,
                    loop_ts_list=all_loop_ts,
                    base_tolerance=props.color_tolerance,
                    fits_fn=_fits_target,
                    fit_errors=all_fit_errs,
                    loop_colors_list=all_loop_cols,
                )
            else:
                used_tol = props.color_tolerance
                clustered = cluster_gradients_fast(
                    is_solid=all_is_solid,
                    solid_colors=all_solid_cols,
                    strip_colors=all_strip_cols,
                    rm_solids=all_rm_solids,
                    rm_strips=all_rm_strips,
                    loop_ts_list=all_loop_ts,
                    color_tolerance=used_tol,
                    fit_errors=all_fit_errs,
                    loop_colors_list=all_loop_cols,
                )
                if not _fits_target(len(clustered.strips), len(clustered.solids), len(clustered.patches)):
                    for d in per_obj_data:
                        bpy.data.objects.remove(d["dst_obj"], do_unlink=True)
                    context.scene["gradtex_overflow_msg"] = (
                        f"Found {len(clustered.strips)} gradients, {len(clustered.patches)} patches & {len(clustered.solids)} solids "
                        f"(exceeds {int(props.atlas_size) * int(props.resolution_scale)}px atlas)."
                    )
                    bpy.ops.gradtex.overflow_resolve("INVOKE_DEFAULT")
                    return {"CANCELLED"}

            try:
                eff_strip_len = props.strip_length
                if props.auto_stretch_strips:
                    eff_strip_len = compute_optimal_strip_length(
                        len(clustered.strips), len(clustered.solids),
                        int(props.atlas_size), int(props.resolution_scale),
                        props.strip_width, props.strip_length, props.mipmap_padding,
                        len(clustered.patches),
                    )
                packed = pack_gradient_atlas(
                    palette=clustered,
                    base_size=int(props.atlas_size),
                    resolution_scale=int(props.resolution_scale),
                    strip_width=props.strip_width,
                    strip_length=eff_strip_len,
                    mipmap_padding=props.mipmap_padding,
                    include_rm=props.include_roughness_metallic,
                    image_name=_format_atlas_name("Shared", int(props.atlas_size), int(props.resolution_scale)),
                )
                atlas_tip = packed.atlas_tip
            except RuntimeError:
                for d in per_obj_data:
                    bpy.data.objects.remove(d["dst_obj"], do_unlink=True)
                context.scene["gradtex_overflow_msg"] = (
                    f"Found {len(clustered.strips)} gradients & {len(clustered.solids)} solids "
                    f"(exceeds max 2048px atlas at current padding/scale)."
                )
                bpy.ops.gradtex.overflow_resolve("INVOKE_DEFAULT")
                return {"CANCELLED"}
            shared_mat = build_gradient_material(
                mat_name="Shared_GradientMat",
                color_image=packed.color_image,
                rm_image=packed.rm_image,
                shader_type=props.shader_type,
                interpolation=interp,
            )

            offset = 0
            for d in per_obj_data:
                cnt = len(d["eval_data"]["proc_indices"])
                obj_uvs = packed.face_uvs[offset:offset + cnt]
                offset += cnt
                proc_idx = d["eval_data"]["proc_indices"] if d["target_mat_idx"] >= 0 else None
                apply_uvs_and_backup(d["dst_obj"].data, d["orig_uv_name"], obj_uvs, proc_idx)
                assign_material_scope(d["dst_obj"], shared_mat, d["target_mat_idx"])
                created_previews.append(d["dst_obj"])

            new_w, new_h = packed.final_width, packed.final_height
            palette_info = f"{len(clustered.strips)} gradients, {len(clustered.solids)} solids (Shared)"
        else:
            for d in per_obj_data:
                ed = d["eval_data"]
                src_obj = d["src_obj"]
                dst_obj = d["dst_obj"]
                proc_idx = ed["proc_indices"] if d["target_mat_idx"] >= 0 else None

                if props.mode == "AUTO_ATLAS":
                    def _fits_target(n_st, n_so, n_pa=0):
                        return can_fit_in_atlas(
                            n_st, n_so,
                            int(props.atlas_size), int(props.resolution_scale),
                            props.strip_width, props.strip_length, props.mipmap_padding,
                            n_patches=n_pa,
                        )

                    if props.auto_fit_atlas:
                        clustered, used_tol = fit_palette_to_capacity(
                            is_solid=ed["is_solid"],
                            solid_colors=ed["solid_colors"],
                            strip_colors=ed["strip_colors"],
                            rm_solids=ed["rm_solids"],
                            rm_strips=ed["rm_strips"],
                            loop_ts_list=ed["loop_ts_list"],
                            base_tolerance=props.color_tolerance,
                            fits_fn=_fits_target,
                            fit_errors=ed["fit_errors"],
                            loop_colors_list=ed["loop_colors_list"],
                        )
                    else:
                        used_tol = props.color_tolerance
                        clustered = cluster_gradients_fast(
                            is_solid=ed["is_solid"],
                            solid_colors=ed["solid_colors"],
                            strip_colors=ed["strip_colors"],
                            rm_solids=ed["rm_solids"],
                            rm_strips=ed["rm_strips"],
                            loop_ts_list=ed["loop_ts_list"],
                            color_tolerance=used_tol,
                            fit_errors=ed["fit_errors"],
                            loop_colors_list=ed["loop_colors_list"],
                        )
                        if not _fits_target(len(clustered.strips), len(clustered.solids), len(clustered.patches)):
                            for d_rem in per_obj_data:
                                if d_rem["dst_obj"].name in bpy.data.objects:
                                    bpy.data.objects.remove(d_rem["dst_obj"], do_unlink=True)
                            context.scene["gradtex_overflow_msg"] = (
                                f"Found {len(clustered.strips)} gradients, {len(clustered.patches)} patches & {len(clustered.solids)} solids "
                                f"(exceeds {int(props.atlas_size) * int(props.resolution_scale)}px atlas)."
                            )
                            bpy.ops.gradtex.overflow_resolve("INVOKE_DEFAULT")
                            return {"CANCELLED"}

                    try:
                        smooth_shared_strip_ts(dst_obj.data, clustered, proc_idx)
                        eff_strip_len = props.strip_length
                        if props.auto_stretch_strips:
                            eff_strip_len = compute_optimal_strip_length(
                                len(clustered.strips), len(clustered.solids),
                                int(props.atlas_size), int(props.resolution_scale),
                                props.strip_width, props.strip_length, props.mipmap_padding,
                                len(clustered.patches),
                                max_cap=24 if props.pack_detail_tiles else 64,
                            )

                        tile_locs = None
                        color_tiles = None
                        rm_tiles = None
                        if props.pack_detail_tiles:
                            max_tiles = compute_max_detail_tiles(
                                len(clustered.strips), len(clustered.solids),
                                int(props.atlas_size), int(props.resolution_scale),
                                props.strip_width, eff_strip_len, props.mipmap_padding,
                                props.detail_tile_size, len(clustered.patches),
                            )
                            if max_tiles > 0:
                                # Combine pre-cluster fit_error with post-cluster corner & mean color error
                                err_arr = ed["fit_errors"].copy()
                                s_cols = ed["solid_colors"]
                                l_cols = ed["loop_colors_list"]
                                l_len_c = clustered.strips.shape[1] if len(clustered.strips) > 0 else 1
                                for f_i in range(len(err_arr)):
                                    if clustered.face_kind[f_i] == 0:
                                        pal_c = clustered.solids[clustered.face_pal_idx[f_i], :3]
                                        err_arr[f_i] = max(err_arr[f_i], float(np.linalg.norm(s_cols[f_i, :3] - pal_c)))
                                    elif clustered.face_kind[f_i] == 1:
                                        ts = clustered.loop_ts[f_i]
                                        strip = clustered.strips[clustered.face_pal_idx[f_i], :, :3]
                                        idx_v = np.clip(np.round(ts * (l_len_c - 1)).astype(np.int32), 0, l_len_c - 1)
                                        vc = l_cols[f_i]
                                        if vc is not None and len(vc) == len(idx_v):
                                            c_err = float(np.max(np.linalg.norm(vc[:, :3] - strip[idx_v], axis=1)))
                                            err_arr[f_i] = max(err_arr[f_i], c_err)
                                        else:
                                            t_m = float(np.mean(ts))
                                            idx_s = min(l_len_c - 1, max(0, int(round(t_m * (l_len_c - 1)))))
                                            err_arr[f_i] = max(err_arr[f_i], float(np.linalg.norm(s_cols[f_i, :3] - strip[idx_s])))

                                cand_locs = np.flatnonzero(err_arr >= props.detail_tile_threshold)
                                if len(cand_locs) > 0:
                                    order = np.argsort(-err_arr[cand_locs])
                                    tile_locs = cand_locs[order[:max_tiles]]
                                    color_tiles, rm_tiles = sample_2d_detail_tiles(
                                        d["sampler"], ed, tile_locs, props.detail_tile_size,
                                        include_rm=props.include_roughness_metallic,
                                    )

                        packed = pack_gradient_atlas(
                            palette=clustered,
                            base_size=int(props.atlas_size),
                            resolution_scale=int(props.resolution_scale),
                            strip_width=props.strip_width,
                            strip_length=eff_strip_len,
                            mipmap_padding=props.mipmap_padding,
                            include_rm=props.include_roughness_metallic,
                            image_name=_format_atlas_name(src_obj.name, int(props.atlas_size), int(props.resolution_scale)),
                            detail_tile_face_locs=tile_locs,
                            detail_color_tiles=color_tiles,
                            detail_rm_tiles=rm_tiles,
                            detail_tile_size=props.detail_tile_size,
                        )
                        atlas_tip = packed.atlas_tip
                    except RuntimeError:
                        for d_rem in per_obj_data:
                            if d_rem["dst_obj"].name in bpy.data.objects:
                                bpy.data.objects.remove(d_rem["dst_obj"], do_unlink=True)
                        context.scene["gradtex_overflow_msg"] = (
                            f"Found {len(clustered.strips)} gradients, {len(clustered.patches)} patches & {len(clustered.solids)} solids "
                            f"(exceeds max 2048px atlas at current padding/scale)."
                        )
                        bpy.ops.gradtex.overflow_resolve("INVOKE_DEFAULT")
                        return {"CANCELLED"}
                    color_image = packed.color_image
                    rm_image = packed.rm_image
                    face_uvs = packed.face_uvs
                    new_w, new_h = packed.final_width, packed.final_height
                    tol_note = f" (tol={used_tol:.2f})" if used_tol > props.color_tolerance + 1e-4 else ""
                    t_cnt = len(tile_locs) if tile_locs is not None else 0
                    palette_info = f"{len(clustered.strips)}g, {t_cnt}t, {len(clustered.solids)}s{tol_note} | Fill {packed.fill_pct:.0f}%"
                else:
                    color_image = props.existing_palette_image
                    rm_image = None
                    face_uvs = match_existing_palette(ed, color_image)
                    new_w, new_h = color_image.size[0], color_image.size[1]
                    palette_info = f"Matched to {color_image.name}"

                apply_uvs_and_backup(dst_obj.data, d["orig_uv_name"], face_uvs, proc_idx)

                if props.gradient_uv_first or props.enable_poiyomi:
                    reorder_uvs_for_poiyomi(dst_obj.data, d["orig_uv_name"])

                detail_img = None
                detail_mask_img = None
                detail_uv_name = ""
                decals = []
                if props.enable_poiyomi:
                    orig_uv_final = next(
                        (uv.name for uv in dst_obj.data.uv_layers if uv.name.endswith(" (original)")),
                        dst_obj.data.uv_layers[1].name if len(dst_obj.data.uv_layers) > 1 else "",
                    )
                    if props.mode == "AUTO_ATLAS":
                        if props.poiyomi_rgba_mask == "VERTEX":
                            bake_poiyomi_rgba_vertex_colors(dst_obj.data, clustered, proc_idx)
                            poiyomi_notes.append("RGBA: VertexColor 'Poiyomi_RGBA'")
                        elif props.poiyomi_rgba_mask == "TEXTURE":
                            bake_poiyomi_rgba_texture(dst_obj.data, clustered, new_w, new_h, proc_idx, f"{src_obj.name}_PoiyomiRGBA")
                            poiyomi_notes.append(f"RGBA: {src_obj.name}_PoiyomiRGBA")

                    if props.poiyomi_detail and orig_uv_final:
                        detail_img, detail_mask_img = bake_poiyomi_detail_textures(
                            d["sampler"], color_image, dst_obj.data, orig_uv_final,
                            detail_res=int(props.poiyomi_detail_res),
                            image_prefix=src_obj.name,
                        )
                        detail_uv_name = orig_uv_final
                        poiyomi_notes.append(f"Detail (UV1): {detail_img.name} + {detail_mask_img.name}")

                    if props.poiyomi_decals > 0 and orig_uv_final:
                        detail_uv_name = orig_uv_final
                        decals = bake_poiyomi_decals(
                            d["sampler"], ed, n_decals=props.poiyomi_decals,
                            image_prefix=f"{src_obj.name}_Decal",
                        )
                        for dec in decals:
                            poiyomi_notes.append(
                                f"Decal{dec['slot']}: Pos({dec['pos'][0]:.2f},{dec['pos'][1]:.2f}) Scale({dec['scale'][0]:.2f},{dec['scale'][1]:.2f})"
                            )

                mat = build_gradient_material(
                    mat_name=f"{src_obj.name}_GradientMat",
                    color_image=color_image,
                    rm_image=rm_image,
                    shader_type=props.shader_type,
                    interpolation=interp,
                    detail_image=detail_img,
                    detail_mask_image=detail_mask_img,
                    detail_uv_name=detail_uv_name,
                    decals=decals,
                )
                assign_material_scope(dst_obj, mat, d["target_mat_idx"])
                created_previews.append(dst_obj)

        bpy.ops.object.select_all(action="DESELECT")
        for p in created_previews:
            p.select_set(True)
        if created_previews:
            context.view_layer.objects.active = created_previews[0]

        elapsed = time.perf_counter() - t0
        src_str = f"{max_src_res[0]}x{max_src_res[1]}" if max_src_res[0] > 0 else "Constant"
        props.last_stats_summary = (
            f"{elapsed:.2f}s | {src_str} -> {new_w}x{new_h} | {palette_info} | "
            f"Polys: {total_orig_polys} -> {total_new_polys}"
        )
        props.last_atlas_tip = atlas_tip
        props.last_poiyomi_info = " | ".join(poiyomi_notes)
        self.report({"INFO"}, f"Generated {len(created_previews)} object(s): {props.last_stats_summary}")
        return {"FINISHED"}


class GRADTEX_OT_generate_atlas_only(bpy.types.Operator):
    bl_idname = "gradtex.generate_atlas_only"
    bl_label = "Generate Atlas Only (Keep UVs)"
    bl_description = "Generate a shared gradient atlas from selected object(s) without modifying any meshes, UVs, or materials"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        props = context.scene.gradient_tex_props
        return len(_get_target_objects(context, props)) > 0

    def execute(self, context):
        t0 = time.perf_counter()
        props = context.scene.gradient_tex_props
        targets = _get_target_objects(context, props)
        if not targets:
            self.report({"ERROR"}, "No valid mesh objects with active UVs selected.")
            return {"CANCELLED"}

        max_in_res = int(props.input_max_resolution)
        eval_list = []
        total_polys = 0
        max_src_res = (0, 0)

        for src_obj in targets:
            sampler = MaterialSampler(src_obj, max_input_res=max_in_res)
            if sampler.max_source_res[0] * sampler.max_source_res[1] > max_src_res[0] * max_src_res[1]:
                max_src_res = sampler.max_source_res
            orig_uv_name = src_obj.data.uv_layers.active.name
            total_polys += len(src_obj.data.polygons)
            target_mat_idx = src_obj.active_material_index if props.material_scope == "ACTIVE" else -1
            if target_mat_idx >= len(src_obj.material_slots):
                target_mat_idx = -1

            ed = evaluate_mesh_faces(
                mesh=src_obj.data,
                sampler=sampler,
                uv_layer_name=orig_uv_name,
                strip_length=props.strip_length,
                solid_threshold=props.solid_threshold,
                include_rm=(props.include_roughness_metallic),
                target_material_index=target_mat_idx,
            )
            eval_list.append(ed)

        all_is_solid = np.concatenate([ed["is_solid"] for ed in eval_list])
        all_solid_cols = np.concatenate([ed["solid_colors"] for ed in eval_list])
        all_strip_cols = np.concatenate([ed["strip_colors"] for ed in eval_list])
        all_rm_solids = np.concatenate([ed["rm_solids"] for ed in eval_list])
        all_rm_strips = np.concatenate([ed["rm_strips"] for ed in eval_list])
        all_fit_errs = np.concatenate([ed["fit_errors"] for ed in eval_list])
        all_loop_ts = []
        all_loop_cols = []
        for ed in eval_list:
            all_loop_ts.extend(ed["loop_ts_list"])
            all_loop_cols.extend(ed["loop_colors_list"])

        def _fits_target(n_st, n_so, n_pa=0):
            return can_fit_in_atlas(
                n_st, n_so,
                int(props.atlas_size), int(props.resolution_scale),
                props.strip_width, props.strip_length, props.mipmap_padding,
                n_patches=n_pa,
            )

        if props.auto_fit_atlas:
            clustered, used_tol = fit_palette_to_capacity(
                is_solid=all_is_solid,
                solid_colors=all_solid_cols,
                strip_colors=all_strip_cols,
                rm_solids=all_rm_solids,
                rm_strips=all_rm_strips,
                loop_ts_list=all_loop_ts,
                base_tolerance=props.color_tolerance,
                fits_fn=_fits_target,
                fit_errors=all_fit_errs,
                loop_colors_list=all_loop_cols,
            )
        else:
            used_tol = props.color_tolerance
            clustered = cluster_gradients_fast(
                is_solid=all_is_solid,
                solid_colors=all_solid_cols,
                strip_colors=all_strip_cols,
                rm_solids=all_rm_solids,
                rm_strips=all_rm_strips,
                loop_ts_list=all_loop_ts,
                color_tolerance=used_tol,
                fit_errors=all_fit_errs,
                loop_colors_list=all_loop_cols,
            )

        eff_strip_len = props.strip_length
        if props.auto_stretch_strips:
            eff_strip_len = compute_optimal_strip_length(
                len(clustered.strips), len(clustered.solids),
                int(props.atlas_size), int(props.resolution_scale),
                props.strip_width, props.strip_length, props.mipmap_padding,
                len(clustered.patches),
            )

        atlas_prefix = "Shared" if len(targets) > 1 else targets[0].name
        atlas_name = _format_atlas_name(atlas_prefix, int(props.atlas_size), int(props.resolution_scale))
        packed = pack_gradient_atlas(
            palette=clustered,
            base_size=int(props.atlas_size),
            resolution_scale=int(props.resolution_scale),
            strip_width=props.strip_width,
            strip_length=eff_strip_len,
            mipmap_padding=props.mipmap_padding,
            include_rm=props.include_roughness_metallic,
            image_name=atlas_name,
        )

        # Pre-populate Existing Palette so user can immediately match objects 1-by-1 later
        props.existing_palette_image = packed.color_image

        elapsed = time.perf_counter() - t0
        src_str = f"{max_src_res[0]}x{max_src_res[1]}" if max_src_res[0] > 0 else "Constant"
        tol_note = f" (tol={used_tol:.2f})" if used_tol > props.color_tolerance + 1e-4 else ""
        props.last_stats_summary = (
            f"Atlas Only: {elapsed:.2f}s | {src_str} -> {packed.final_width}x{packed.final_height} | "
            f"{len(clustered.strips)}g, {len(clustered.solids)}s{tol_note} | Fill {packed.fill_pct:.0f}%"
        )
        props.last_atlas_tip = packed.atlas_tip
        self.report({"INFO"}, f"Created '{packed.color_image.name}' without modifying UVs. Ready for 'Match Existing Palette'.")
        return {"FINISHED"}


class GRADTEX_OT_overflow_resolve(bpy.types.Operator):
    bl_idname = "gradtex.overflow_resolve"
    bl_label = "Atlas Capacity Exceeded — Reduce Settings?"
    bl_description = "Choose which settings to relax so the gradients fit into the target atlas"
    bl_options = {"REGISTER", "INTERNAL"}

    enable_auto_fit: bpy.props.BoolProperty(
        name="Auto-Fit Tolerance (merge more similar gradients)",
        default=True,
    )
    reduce_padding: bpy.props.BoolProperty(
        name="Reduce Mipmap Padding to 1px & Strip Width to 1px",
        default=False,
    )
    downscale_input: bpy.props.BoolProperty(
        name="Downscale Input Texture to Max 1024px",
        default=True,
    )
    expand_atlas: bpy.props.BoolProperty(
        name="Increase Base Atlas Size to 256x256",
        default=False,
    )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        layout = self.layout
        msg = context.scene.get("gradtex_overflow_msg", "Too many gradients for the current atlas size.")
        layout.label(text=msg, icon="ERROR")
        layout.label(text="Select adjustments to fit within the atlas:")
        layout.prop(self, "enable_auto_fit")
        layout.prop(self, "downscale_input")
        layout.prop(self, "reduce_padding")
        layout.prop(self, "expand_atlas")

    def execute(self, context):
        props = context.scene.gradient_tex_props
        if self.enable_auto_fit:
            props.auto_fit_atlas = True
        if self.downscale_input:
            props.input_max_resolution = "1024"
        if self.reduce_padding:
            props.mipmap_padding = min(props.mipmap_padding, 1)
            props.strip_width = 1
        if self.expand_atlas and int(props.atlas_size) < 256:
            props.atlas_size = "256"
        return bpy.ops.gradtex.generate()


class GRADTEX_OT_apply_replace(bpy.types.Operator):
    bl_idname = "gradtex.apply_replace"
    bl_label = "Apply / Replace Original"
    bl_description = "Apply the gradient mesh, UVs (keeping '(original)'), and material back onto the source object(s)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return any(
            o.type == "MESH" and "gradtex_source_obj" in o
            for o in context.selected_objects
        ) or (
            context.active_object is not None
            and context.active_object.type == "MESH"
            and "gradtex_source_obj" in context.active_object
        )

    def execute(self, context):
        previews = [
            o for o in context.selected_objects
            if o.type == "MESH" and "gradtex_source_obj" in o
        ]
        if not previews and context.active_object and "gradtex_source_obj" in context.active_object:
            previews = [context.active_object]

        restored = []
        for p in previews:
            try:
                src_obj = apply_preview_to_original(p)
                restored.append(src_obj)
            except ValueError as exc:
                self.report({"WARNING"}, str(exc))

        if not restored:
            return {"CANCELLED"}

        bpy.ops.object.select_all(action="DESELECT")
        for s in restored:
            s.select_set(True)
        context.view_layer.objects.active = restored[0]
        self.report({"INFO"}, f"Applied gradient texture to {len(restored)} object(s) (original UV preserved).")
        return {"FINISHED"}


class GRADTEX_OT_export_atlas(bpy.types.Operator):
    bl_idname = "gradtex.export_atlas"
    bl_label = "Export Atlas PNG"
    bl_description = "Save the active object's generated gradient atlas as an uncompressed PNG"
    bl_options = {"REGISTER"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", default="GradientAtlas.png")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is None or obj.type != "MESH" or not obj.material_slots:
            return False
        mat = obj.material_slots[0].material
        return mat is not None and mat.node_tree is not None

    def invoke(self, context, event):
        mat = context.active_object.material_slots[0].material
        tex_nodes = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None]
        if tex_nodes:
            self.filepath = f"{tex_nodes[0].image.name}.png"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        mat = context.active_object.material_slots[0].material
        tex_nodes = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None]
        if not tex_nodes:
            self.report({"ERROR"}, "No Image Texture found on active material.")
            return {"CANCELLED"}

        img = tex_nodes[0].image
        img.filepath_raw = self.filepath
        img.file_format = "PNG"
        img.save()
        self.report({"INFO"}, f"Saved atlas to {os.path.abspath(self.filepath)}")
        return {"FINISHED"}


class GRADTEX_OT_export_poiyomi(bpy.types.Operator):
    bl_idname = "gradtex.export_poiyomi"
    bl_label = "Export Poiyomi Package"
    bl_description = "Export all generated Poiyomi textures and a Unity Inspector cheat-sheet to a folder"
    bl_options = {"REGISTER"}

    directory: bpy.props.StringProperty(subtype="DIR_PATH")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and len(obj.material_slots) > 0

    def invoke(self, context, event):
        mat = context.active_object.material_slots[0].material
        tex_nodes = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None]
        if tex_nodes:
            self.filepath = f"{tex_nodes[0].image.name}.png"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        obj = context.active_object
        mat = obj.material_slots[0].material
        if mat is None or mat.node_tree is None:
            self.report({"ERROR"}, "No node material on active object.")
            return {"CANCELLED"}

        out_dir = bpy.path.abspath(self.directory)
        os.makedirs(out_dir, exist_ok=True)
        saved = []
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                im = node.image
                fname = f"{im.name}.png".replace(":", "_")
                im.filepath_raw = os.path.join(out_dir, fname)
                im.file_format = "PNG"
                im.save()
                saved.append(fname)

        props = context.scene.gradient_tex_props
        guide_path = os.path.join(out_dir, "poiyomi_settings.txt")
        with open(guide_path, "w", encoding="utf-8") as f:
            f.write(f"Object: {obj.name}\n")
            f.write("UV0: GradientUV (Main Texture)\n")
            f.write("UV1: Original UV (Detail Texture, Detail Mask, Decals)\n\n")
            f.write(f"Stats: {props.last_stats_summary}\n")
            f.write(f"Poiyomi Info: {props.last_poiyomi_info}\n")
            f.write("\nExported Textures:\n")
            for s in saved:
                f.write(f"  - {s}\n")

        self.report({"INFO"}, f"Exported {len(saved)} Poiyomi texture(s) to {out_dir}")
        return {"FINISHED"}


class GRADTEX_OT_remap_texture(bpy.types.Operator):
    bl_idname = "gradtex.remap_texture"
    bl_label = "Remap Original-UV Texture"
    bl_description = "Project an image authored for '(original)' UVs onto the existing GradientUV layout"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        props = context.scene.gradient_tex_props
        if obj is None or obj.type != "MESH" or props.remap_source_image is None:
            return False
        grad_uv, orig_uv = find_uv_layers(obj.data)
        return grad_uv is not None and orig_uv is not None

    def execute(self, context):
        obj = context.active_object
        props = context.scene.gradient_tex_props
        target_w = int(props.atlas_size) * int(props.resolution_scale)

        # Match existing gradient atlas dimensions if present on material
        if obj.material_slots and obj.material_slots[0].material and obj.material_slots[0].material.node_tree:
            for n in obj.material_slots[0].material.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image is not None and "GradAtlas" in n.image.name:
                    target_w = max(64, n.image.size[0])
                    break

        is_nc = props.remap_colorspace == "Non-Color"
        try:
            out_img = remap_texture_to_gradient_uv(
                obj=obj,
                src_image=props.remap_source_image,
                target_width=target_w,
                target_height=target_w,
                is_non_color=is_nc,
                dilation_passes=max(1, props.mipmap_padding),
            )
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        self.report({"INFO"}, f"Remapped '{props.remap_source_image.name}' -> '{out_img.name}' ({target_w}x{target_w}, {props.remap_colorspace})")
        props.last_remapped_image_name = out_img.name

        # Optionally wire into active material for immediate viewport preview
        if props.remap_target_slot != "NONE" and obj.material_slots and obj.material_slots[0].material:
            mat = obj.material_slots[0].material
            if mat.node_tree is None:
                mat.use_nodes = True
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is not None:
                tex_node = nt.nodes.get("GradTex_RemappedPreview")
                if tex_node is None:
                    tex_node = nt.nodes.new("ShaderNodeTexImage")
                    tex_node.name = "GradTex_RemappedPreview"
                    tex_node.location = (-350, -420)
                tex_node.image = out_img
                tex_node.interpolation = _resolve_interpolation(props)
                tex_node.extension = "EXTEND"

                uv_node = nt.nodes.get("GradTex_RemappedUV")
                if uv_node is None:
                    uv_node = nt.nodes.new("ShaderNodeUVMap")
                    uv_node.name = "GradTex_RemappedUV"
                    uv_node.location = (-580, -420)
                uv_node.uv_map = "GradientUV"
                nt.links.new(uv_node.outputs["UV"], tex_node.inputs["Vector"])

                if props.remap_target_slot == "EMISSION":
                    em_col = bsdf.inputs.get("Emission Color")
                    em_str = bsdf.inputs.get("Emission Strength")
                    if em_col is not None:
                        nt.links.new(tex_node.outputs["Color"], em_col)
                    if em_str is not None and em_str.default_value == 0.0:
                        em_str.default_value = 1.0
                elif props.remap_target_slot == "ROUGHNESS" and "Roughness" in bsdf.inputs:
                    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Roughness"])
                elif props.remap_target_slot == "METALLIC" and "Metallic" in bsdf.inputs:
                    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Metallic"])
                elif props.remap_target_slot == "ALPHA" and "Alpha" in bsdf.inputs:
                    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Alpha"])

        return {"FINISHED"}


class GRADTEX_OT_export_remapped(bpy.types.Operator):
    bl_idname = "gradtex.export_remapped"
    bl_label = "Export Remapped PNG"
    bl_description = "Save the last remapped texture as an uncompressed PNG"
    bl_options = {"REGISTER"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", default="Remapped.png")

    @classmethod
    def poll(cls, context):
        name = context.scene.gradient_tex_props.last_remapped_image_name
        return bool(name and bpy.data.images.get(name) is not None)

    def invoke(self, context, event):
        name = context.scene.gradient_tex_props.last_remapped_image_name
        self.filepath = f"{name}.png"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        name = context.scene.gradient_tex_props.last_remapped_image_name
        img = bpy.data.images.get(name)
        if img is None:
            self.report({"ERROR"}, "Remapped image not found.")
            return {"CANCELLED"}
        img.filepath_raw = self.filepath
        img.file_format = "PNG"
        img.save()
        self.report({"INFO"}, f"Saved remapped image to {os.path.abspath(self.filepath)}")
        return {"FINISHED"}
