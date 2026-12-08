bl_info = {
    "name": "Gradient Texture Auto Tool",
    "author": "GradientTextureAutoTool",
    "version": (1, 6, 0),
    "blender": (5, 2, 0),
    "location": "View3D > Sidebar > Gradient Tex",
    "description": "Convert textured models to compact gradient & solid-color atlases with remapped UVs",
    "category": "UV",
}

import bpy

from . import properties, operators
from .ui import panels


_CLASSES = (
    properties.GradientTexProperties,
    operators.GRADTEX_OT_generate,
    operators.GRADTEX_OT_generate_atlas_only,
    operators.GRADTEX_OT_overflow_resolve,
    operators.GRADTEX_OT_apply_replace,
    operators.GRADTEX_OT_export_atlas,
    operators.GRADTEX_OT_export_poiyomi,
    operators.GRADTEX_OT_remap_texture,
    operators.GRADTEX_OT_export_remapped,
    panels.GRADTEX_PT_main,
    panels.GRADTEX_PT_atlas,
    panels.GRADTEX_PT_mesh,
    panels.GRADTEX_PT_poiyomi,
    panels.GRADTEX_PT_remap,
    panels.GRADTEX_PT_output,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gradient_tex_props = bpy.props.PointerProperty(
        type=properties.GradientTexProperties
    )


def unregister():
    if hasattr(bpy.types.Scene, "gradient_tex_props"):
        del bpy.types.Scene.gradient_tex_props
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
