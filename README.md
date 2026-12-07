# Gradient Texture Auto Tool (Blender 5.2.0 LTS+)

A Blender **5.2.0 LTS** addon that automatically converts traditionally textured 3D models into **Gradient & Solid-Color Textured** models with remapped UVs—dramatically reducing texture storage size and VRAM usage for mobile games, VRChat, and stylized 3D pipelines while preserving visual fidelity.

Inspired by Vicente Moscardo Ribes' [*Optimization of 3D Texturing for Mobile Games: Gradient Texturing*](https://itch.io/blog/797457/optimization-of-3d-texturing-for-mobile-games-definition-of-the-gradient-texturing-process-and-analysis-of-its-efficiency-and-performance-in-engine).

---

## Features

- **Auto-Generate Gradient Atlas**:
  - Vectorized NumPy solver analyzes each face's sampled interior & vertex colors, grouping consistent hue families into smooth dark-to-light **1D gradient ramps** while preserving spatial directional gradients for interior highlights and creases.
  - Supports **2D Detail Tiles** (`pack_detail_tiles`) to pack high-detail faces (eyes, lips, emblems, decals, rips) as mini `T×T` texture cutouts into spare atlas space.
  - **Auto-Fit to Atlas** & **Auto-Stretch Gradient Length** automatically optimize tolerance and ramp resolution to fill the target atlas without wasting space (plus an interactive overflow dialog when Auto-Fit is off).
- **Mipmap-Safe Padding & Resolution Scaling**:
  - Configurable `Base Atlas Size` (`32` to `1024`), `Resolution Scale` (`1x`, `2x`, `4x`), `Strip Width`, `Gradient Length`, and edge-clamped `Mipmap Padding` to prevent texture bleeding in game engines.
  - Optional **Input Texture Downscaling** (`Native 4K+`, `2048`, `1024`, `512`) to smooth 4K micro-noise before fitting.
- **Target Scope Control**:
  - Process **Active Object** or **All Selected** meshes (with optional **Share Single Atlas** to combine multiple props into one material/draw call).
  - Convert **All Materials** or **Active Material Only**.
- **Adaptive Mesh Optimization (Rigging & Blendshape Safe)**:
  - Optional adaptive subdivision for high-error faces and flat-region decimation, preserving and interpolating **vertex groups (bone weights)** and **shape keys (blendshapes)**.
- **Non-Destructive Side-by-Side Workflow**:
  - Generates a preview duplicate (`<Name>_Gradient`), preserves the original UV map renamed with ` (original)`, and provides **Apply / Replace Original** and **Export Atlas PNG**.
- **Match Existing Palette (Secondary Mode)**:
  - Match your model's colors and gradients onto a user-provided gradient palette image (e.g. a shared `64×64` mobile palette).
- **Optional VRChat / Poiyomi Export**:
  - Reorders UVs to `UV0 = GradientUV` and `UV1 = Original`, bakes multiplicative **Detail Texture + Detail Mask** on `UV1`, encodes top regions into **Linear Vertex Colors (`Poiyomi_RGBA`)** or an **RGBA Mask Texture**, and crops up to 4 **Auto-Decals** with exact Poiyomi UV `Pos` and `Scale` readouts.

---

## Installation (Blender 5.2.0 LTS+)

1. Download `gradient_texture_auto_tool.zip` from the [Releases](https://github.com/Mage-Enderman/GradientTexturePackerBlenderAddon/releases) page.
2. In Blender: `Edit → Preferences → Add-ons → Install from Disk...` and select the `.zip` file (or drag-and-drop into Blender).
3. Open the 3D Viewport Sidebar (`N`) → **Gradient Tex** tab.

---

## Quick Start

1. Select a textured mesh object with an active UV map.
2. In **3D Viewport → Sidebar (`N`) → Gradient Tex**:
   - Choose **Target Objects** (`Active Object` / `All Selected`) and **Materials** (`All Materials` / `Active Material Only`).
   - Set **Base Atlas Size** and **Resolution Scale** (e.g. `64×64` at `4x` = `256×256`, or `128×128` at `4x` = `512×512`).
   - Adjust **Strip Width**, **Gradient Length**, and **Mipmap Padding** (e.g. `2 / 16 / 2` for mipmap-safe game assets).
3. Click **Generate Gradient Texture** to create a side-by-side preview.
4. Click **Apply / Replace Original** once satisfied (your original UV map is kept as `<UVName> (original)`).

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
