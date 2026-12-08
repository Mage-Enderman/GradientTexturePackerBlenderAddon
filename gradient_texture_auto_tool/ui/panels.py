import bpy


class GRADTEX_PT_main(bpy.types.Panel):
    bl_label = "Gradient Texture Auto Tool"
    bl_idname = "GRADTEX_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Gradient Tex"

    def draw(self, context):
        layout = self.layout
        props = context.scene.gradient_tex_props

        layout.prop(props, "mode", expand=True)

        # Target Object & Material Scope
        scope_box = layout.box()
        scope_box.label(text="Target Scope", icon="OBJECT_DATA")
        scope_box.prop(props, "object_scope", expand=True)

        if props.object_scope == "ACTIVE":
            obj = context.active_object
            if obj and obj.type == "MESH":
                scope_box.label(
                    text=f"Object: {obj.name} ({len(obj.data.polygons):,} polys)",
                    icon="MESH_DATA",
                )
            else:
                scope_box.label(text="No active Mesh object", icon="ERROR")
        else:
            sel_meshes = [o for o in context.selected_objects if o.type == "MESH"]
            scope_box.label(text=f"Selected Meshes: {len(sel_meshes)}", icon="MESH_DATA")
            if len(sel_meshes) > 1 and props.mode == "AUTO_ATLAS":
                scope_box.prop(props, "share_atlas")

        scope_box.prop(props, "material_scope", expand=True)
        if props.material_scope == "ACTIVE":
            obj = context.active_object
            if obj and obj.active_material:
                scope_box.label(text=f"Material: {obj.active_material.name}", icon="MATERIAL")
            else:
                scope_box.label(text="No active material (falls back to All)", icon="INFO")

        if props.mode == "MATCH_PALETTE":
            box = layout.box()
            box.label(text="Existing Gradient Palette", icon="IMAGE_DATA")
            box.template_ID(props, "existing_palette_image", open="image.open")

        col = layout.column(align=True)
        col.scale_y = 1.4
        if props.mode == "AUTO_ATLAS":
            col.operator("gradtex.generate", text="Generate Gradient Texture & UVs", icon="TEXTURE")
            row = layout.row(align=True)
            row.operator("gradtex.generate_atlas_only", icon="IMAGE")
        else:
            col.operator("gradtex.generate", text="Remap UVs to Existing Palette", icon="UV")

        if props.last_stats_summary:
            box = layout.box()
            box.label(text=props.last_stats_summary, icon="INFO")


class GRADTEX_PT_atlas(bpy.types.Panel):
    bl_label = "Atlas & Mipmap Padding"
    bl_idname = "GRADTEX_PT_atlas"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Gradient Tex"
    bl_parent_id = "GRADTEX_PT_main"

    def draw(self, context):
        layout = self.layout
        props = context.scene.gradient_tex_props

        if props.mode == "AUTO_ATLAS":
            layout.prop(props, "input_max_resolution")
            row = layout.row(align=True)
            row.prop(props, "atlas_size")
            row.prop(props, "resolution_scale")

            scale = int(props.resolution_scale)
            eff_res = int(props.atlas_size) * scale
            eff_bw = props.strip_width + 2 * props.mipmap_padding
            eff_bh = props.strip_length + 2 * props.mipmap_padding
            layout.label(text=f"Atlas: {eff_res}x{eff_res} | Strip Block: {eff_bw}x{eff_bh} px", icon="GRID")

            col = layout.column(align=True)
            col.prop(props, "strip_width")
            col.prop(props, "strip_length")
            col.prop(props, "mipmap_padding")

            layout.separator()
            col = layout.column(align=True)
            col.prop(props, "solid_threshold")
            col.prop(props, "color_tolerance")
            layout.prop(props, "auto_fit_atlas")
            layout.prop(props, "auto_stretch_strips")

            layout.separator()
            layout.prop(props, "pack_detail_tiles")
            if props.pack_detail_tiles:
                sub = layout.box()
                rec_tile = max(4, min(32, eff_res // 64))
                sub.prop(props, "detail_tile_size")
                if props.detail_tile_size != rec_tile:
                    sub.label(text=f"Tip: Recommended for {eff_res}x{eff_res}: {rec_tile} px", icon="INFO")
                sub.prop(props, "detail_tile_threshold")

            if props.last_atlas_tip:
                tip_box = layout.box()
                tip_box.label(text=props.last_atlas_tip, icon="LIGHT")

        layout.prop(props, "texture_filtering")


class GRADTEX_PT_mesh(bpy.types.Panel):
    bl_label = "Adaptive Mesh Optimization"
    bl_idname = "GRADTEX_PT_mesh"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Gradient Tex"
    bl_parent_id = "GRADTEX_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.gradient_tex_props

        layout.prop(props, "preserve_rigging")
        layout.separator()

        layout.prop(props, "enable_adaptive_subdiv")
        if props.enable_adaptive_subdiv:
            sub = layout.box()
            sub.prop(props, "subdiv_error_threshold")
            sub.prop(props, "max_subdiv_depth")
            sub.prop(props, "poly_budget")

        layout.prop(props, "enable_flat_decimate")


class GRADTEX_PT_poiyomi(bpy.types.Panel):
    bl_label = "VRChat / Poiyomi (Optional)"
    bl_idname = "GRADTEX_PT_poiyomi"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Gradient Tex"
    bl_parent_id = "GRADTEX_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.gradient_tex_props

        layout.prop(props, "enable_poiyomi")
        if props.enable_poiyomi:
            box = layout.box()
            box.prop(props, "poiyomi_detail")
            if props.poiyomi_detail:
                box.prop(props, "poiyomi_detail_res")
            box.prop(props, "poiyomi_rgba_mask")
            box.prop(props, "poiyomi_decals")

            if props.last_poiyomi_info:
                info_box = layout.box()
                for part in props.last_poiyomi_info.split(" | "):
                    info_box.label(text=part, icon="SHADING_TEXTURE")
                info_box.operator("gradtex.export_poiyomi", icon="EXPORT")


class GRADTEX_PT_remap(bpy.types.Panel):
    bl_label = "Remap Original-UV Texture"
    bl_idname = "GRADTEX_PT_remap"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Gradient Tex"
    bl_parent_id = "GRADTEX_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.gradient_tex_props

        warn = layout.box()
        warn.label(text="Shares existing GradientUV strips;", icon="INFO")
        warn.label(text="less clean than baking upfront.")

        layout.template_ID(props, "remap_source_image", open="image.open")
        layout.prop(props, "remap_colorspace")
        layout.prop(props, "remap_target_slot")
        row = layout.row(align=True)
        row.operator("gradtex.remap_texture", icon="UV_SYNC_SELECT")
        if props.last_remapped_image_name and bpy.data.images.get(props.last_remapped_image_name):
            row.operator("gradtex.export_remapped", text="", icon="EXPORT")


class GRADTEX_PT_output(bpy.types.Panel):
    bl_label = "Channels & Comparison"
    bl_idname = "GRADTEX_PT_output"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Gradient Tex"
    bl_parent_id = "GRADTEX_PT_main"

    def draw(self, context):
        layout = self.layout
        props = context.scene.gradient_tex_props

        layout.prop(props, "shader_type")
        if props.mode == "AUTO_ATLAS":
            layout.prop(props, "include_roughness_metallic")
        layout.prop(props, "gradient_uv_first")
        layout.prop(props, "comparison_offset")

        layout.separator()
        row = layout.row(align=True)
        row.operator("gradtex.apply_replace", icon="CHECKMARK")
        row.operator("gradtex.export_atlas", icon="EXPORT")
