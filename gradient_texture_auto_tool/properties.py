import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


class GradientTexProperties(bpy.types.PropertyGroup):
    mode: EnumProperty(
        name="Mode",
        description="Choose between generating a new gradient atlas or matching an existing palette",
        items=[
            ("AUTO_ATLAS", "Auto-Generate Atlas", "Automatically extract solids & gradients into a new compact atlas"),
            ("MATCH_PALETTE", "Match Existing Palette", "Match model colors/gradients to an existing gradient palette image"),
        ],
        default="AUTO_ATLAS",
    )

    object_scope: EnumProperty(
        name="Target Objects",
        description="Which mesh object(s) to process",
        items=[
            ("ACTIVE", "Active Object", "Process only the active mesh object"),
            ("SELECTED", "All Selected", "Process all selected mesh objects"),
        ],
        default="ACTIVE",
    )

    material_scope: EnumProperty(
        name="Materials",
        description="Which material slots on each target object to convert",
        items=[
            ("ALL", "All Materials", "Convert all materials on the target object(s) into the gradient atlas"),
            ("ACTIVE", "Active Material Only", "Convert only the active material slot, leaving other materials untouched"),
        ],
        default="ALL",
    )

    share_atlas: BoolProperty(
        name="Share Single Atlas",
        description="Pack all selected objects into one shared gradient atlas (reduces draw calls and VRAM)",
        default=True,
    )

    atlas_size: EnumProperty(
        name="Base Atlas Size",
        description="Base power-of-two resolution for the generated atlas before scaling",
        items=[
            ("32", "32 x 32", "Ultra-compact 32x32 atlas"),
            ("64", "64 x 64", "Compact 64x64 atlas"),
            ("128", "128 x 128", "Balanced 128x128 atlas"),
            ("256", "256 x 256", "High-capacity 256x256 atlas"),
            ("512", "512 x 512", "Large 512x512 atlas"),
            ("1024", "1024 x 1024", "Extra-large 1024x1024 atlas"),
        ],
        default="64",
    )

    input_max_resolution: EnumProperty(
        name="Input Tex Max Res",
        description="Optionally downscale high-res (e.g. 4K) input textures before sampling to smooth pixel noise",
        items=[
            ("0", "Native (4K+)", "Use original texture resolution without downscaling"),
            ("2048", "Max 2048", "Downscale inputs larger than 2048px"),
            ("1024", "Max 1024", "Downscale inputs larger than 1024px (faster & cleaner for 4K)"),
            ("512", "Max 512", "Downscale inputs larger than 512px"),
        ],
        default="0",
    )

    auto_fit_atlas: BoolProperty(
        name="Auto-Fit to Atlas",
        description="Automatically relax Cluster Tolerance if needed to fit within the target atlas size",
        default=True,
    )

    auto_stretch_strips: BoolProperty(
        name="Auto-Stretch Gradient Length",
        description="Increase Gradient Length (up to 64px) to use spare atlas space for smoother ramps",
        default=True,
    )

    pack_detail_tiles: BoolProperty(
        name="Pack High-Detail Faces as 2D Tiles",
        description="Use spare atlas space to pack high-detail faces (eyes, emblems, rips) as mini 2D texture tiles from the original texture",
        default=True,
    )

    detail_tile_size: IntProperty(
        name="Detail Tile Size (px)",
        description="Resolution of each 2D detail tile packed for high-error faces",
        default=8,
        min=4,
        max=32,
    )

    detail_tile_threshold: FloatProperty(
        name="Detail Tile Threshold",
        description="Minimum 1D gradient error to qualify a face for a 2D texture tile",
        default=0.03,
        min=0.005,
        max=0.3,
        precision=3,
    )

    # Optional VRChat / Poiyomi Pipeline
    enable_poiyomi: BoolProperty(
        name="Enable Poiyomi / VRChat Export",
        description="Configure UV0=GradientUV, UV1=Original and generate optional Poiyomi maps",
        default=False,
    )

    poiyomi_detail: BoolProperty(
        name="Poiyomi Detail Texture + Mask",
        description="Bake a compact multiplicative Detail Texture & Detail Mask on UV1 (Original) for crisp micro-details",
        default=True,
    )

    poiyomi_detail_res: EnumProperty(
        name="Detail Tex Res",
        items=[("256", "256 x 256", ""), ("512", "512 x 512", ""), ("1024", "1024 x 1024", "")],
        default="512",
    )

    poiyomi_rgba_mask: EnumProperty(
        name="Poiyomi RGBA Mask",
        description="Encode top 4 color/material regions for Poiyomi RGBA Color Masking",
        items=[
            ("NONE", "Off", "Do not generate RGBA Mask"),
            ("VERTEX", "Linear Vertex Color", "Zero-VRAM Linear Color Attribute (Poiyomi_RGBA) on mesh vertices"),
            ("TEXTURE", "RGBA Mask Texture", "Compact Non-Color RGBA Mask texture on UV0"),
        ],
        default="VERTEX",
    )

    poiyomi_decals: IntProperty(
        name="Auto-Decal Slots",
        description="Number of high-detail UV regions to crop into Poiyomi Decal textures (0 = off)",
        default=0,
        min=0,
        max=4,
    )

    last_atlas_tip: StringProperty(
        name="Atlas Tip",
        default="",
    )

    last_poiyomi_info: StringProperty(
        name="Poiyomi Info",
        default="",
    )

    # Future-proof UV Remap (Original UV -> GradientUV)
    remap_source_image: PointerProperty(
        name="Original-UV Texture",
        description="Any texture authored for the original UV map (Normals, Metallic, Roughness, AO, etc.)",
        type=bpy.types.Image,
    )

    remap_colorspace: EnumProperty(
        name="Color Space",
        description="Color space for the remapped output image",
        items=[
            ("Non-Color", "Non-Color (Data/Normal/RM)", "Use for Normal, Metallic, Roughness, AO, or Mask maps"),
            ("sRGB", "sRGB (Color/Emission)", "Use for Albedo or Emission maps"),
        ],
        default="Non-Color",
    )

    remap_target_slot: EnumProperty(
        name="Preview / Wire To",
        description="Optionally wire the remapped texture directly into the active material for preview",
        items=[
            ("NONE", "Image Only", "Create remapped image datablock without modifying the material"),
            ("EMISSION", "Emission (Mask/Glow)", "Wire to Principled BSDF Emission Color & Strength"),
            ("ROUGHNESS", "Roughness", "Wire to Principled BSDF Roughness"),
            ("METALLIC", "Metallic", "Wire to Principled BSDF Metallic"),
            ("ALPHA", "Alpha", "Wire to Principled BSDF Alpha"),
        ],
        default="NONE",
    )

    last_remapped_image_name: StringProperty(
        name="Last Remapped Image",
        default="",
    )

    resolution_scale: EnumProperty(
        name="Resolution Scale",
        description="Multiply atlas dimensions (and strip/padding) by 1x, 2x, or 4x for mipmap headroom",
        items=[
            ("1", "1x", "Native base resolution"),
            ("2", "2x", "2x scaled resolution for cleaner mipmaps"),
            ("4", "4x", "4x scaled resolution for high mipmap safety"),
        ],
        default="1",
    )

    strip_width: IntProperty(
        name="Strip Width (px)",
        description="Core width of each gradient column / solid swatch before padding and scaling",
        default=1,
        min=1,
        max=16,
    )

    strip_length: IntProperty(
        name="Gradient Length (px)",
        description="Number of vertical samples per 1D gradient strip before scaling",
        default=16,
        min=4,
        max=64,
    )

    mipmap_padding: IntProperty(
        name="Mipmap Padding (px)",
        description="Edge-clamped padding pixels around each swatch/strip to prevent mipmap bleeding in game engines",
        default=1,
        min=0,
        max=16,
    )

    texture_filtering: EnumProperty(
        name="Texture Filtering",
        description="Interpolation mode on the generated Image Texture node",
        items=[
            ("AUTO", "Auto", "Closest for 1px unpadded strips, Linear when padded or >= 2px wide"),
            ("Closest", "Closest (Point)", "Nearest-neighbor filtering; zero bleed for 1px strips"),
            ("Linear", "Linear (Bilinear)", "Smooth bilinear filtering along gradients (use with padding >= 1)"),
        ],
        default="AUTO",
    )

    solid_threshold: FloatProperty(
        name="Solid Color Threshold",
        description="Max perceptual color difference within a face to classify it as a solid color",
        default=0.025,
        min=0.001,
        max=0.3,
        precision=3,
    )

    color_tolerance: FloatProperty(
        name="Cluster Tolerance",
        description="Color distance threshold for merging similar solid colors and gradient strips",
        default=0.04,
        min=0.001,
        max=0.4,
        precision=3,
    )

    # Mesh Optimization
    enable_adaptive_subdiv: BoolProperty(
        name="Adaptive Subdivision",
        description="Subdivide faces whose texture detail exceeds a single linear gradient",
        default=False,
    )

    subdiv_error_threshold: FloatProperty(
        name="Subdiv Error Threshold",
        description="Perceptual color error above which a triangle is subdivided",
        default=0.08,
        min=0.01,
        max=0.5,
        precision=3,
    )

    max_subdiv_depth: IntProperty(
        name="Max Subdiv Depth",
        description="Maximum recursive subdivision passes",
        default=2,
        min=1,
        max=4,
    )

    poly_budget: IntProperty(
        name="Max Poly Budget",
        description="Maximum total triangle count allowed during adaptive subdivision (0 = unlimited)",
        default=50000,
        min=0,
        max=500000,
    )

    enable_flat_decimate: BoolProperty(
        name="Decimate Flat Regions",
        description="Merge coplanar adjacent faces that share the same solid color",
        default=False,
    )

    preserve_rigging: BoolProperty(
        name="Preserve Bones & Shape Keys",
        description="Interpolate vertex groups and shape keys on split edges and protect deformation boundaries during decimation",
        default=True,
    )

    # Channels & Shading
    include_roughness_metallic: BoolProperty(
        name="Include Roughness & Metallic",
        description="Generate a companion Non-Color atlas (R=Metallic, G=Roughness)",
        default=False,
    )

    shader_type: EnumProperty(
        name="Shader Type",
        description="Material node setup for the generated object",
        items=[
            ("PRINCIPLED", "Principled BSDF", "Standard PBR Principled BSDF"),
            ("UNLIT", "Unlit (Emission)", "Unlit Emission shader (ideal for baked-lighting gradient texturing)"),
        ],
        default="PRINCIPLED",
    )

    # Secondary Mode: Existing Palette
    existing_palette_image: PointerProperty(
        name="Existing Palette",
        description="User-provided gradient palette image (e.g. vertical gradient columns arranged in bands)",
        type=bpy.types.Image,
    )

    # Side-by-side comparison & stats
    comparison_offset: FloatProperty(
        name="Comparison X Offset",
        description="Horizontal offset (in Blender units) for the generated preview copy (0 = in-place)",
        default=2.0,
        min=-100.0,
        max=100.0,
    )

    gradient_uv_first: BoolProperty(
        name="GradientUV as UV0 (Top)",
        description="Place GradientUV first (UV0 / default) and keep '(original)' as UV1 for game engines",
        default=True,
    )

    last_stats_summary: StringProperty(
        name="Last Run Stats",
        default="",
    )
