"""Render cohesive 3D matte ceramic & frosted teal glass assets via headless Blender 5.3."""
from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

OUT_DIR = Path(__file__).resolve().parents[1] / "web" / "static" / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def srgb_to_linear(hex_color: str) -> tuple[float, float, float, float]:
    hex_color = hex_color.lstrip("#")
    vals = [int(hex_color[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in vals]
    return (lin[0], lin[1], lin[2], 1.0)


def _set_input(node, names: tuple[str, ...], val) -> None:
    for name in names:
        if name in node.inputs:
            node.inputs[name].default_value = val
            return


def make_material(
    name: str,
    hex_color: str,
    *,
    roughness: float = 0.35,
    metallic: float = 0.0,
    transmission: float = 0.0,
    subsurface: float = 0.0,
    emission_hex: str | None = None,
    emission_strength: float = 0.0,
    alpha: float = 1.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    col = srgb_to_linear(hex_color)
    _set_input(bsdf, ("Base Color",), col)
    _set_input(bsdf, ("Roughness",), roughness)
    _set_input(bsdf, ("Metallic",), metallic)
    _set_input(bsdf, ("IOR",), 1.46)
    _set_input(bsdf, ("Transmission Weight", "Transmission"), transmission)
    _set_input(bsdf, ("Subsurface Weight", "Subsurface"), subsurface)
    _set_input(bsdf, ("Subsurface Scale",), 0.04)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.25)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.18)
    _set_input(bsdf, ("Alpha",), alpha)
    if emission_hex and emission_strength > 0:
        _set_input(bsdf, ("Emission Color", "Emission"), srgb_to_linear(emission_hex))
        _set_input(bsdf, ("Emission Strength",), emission_strength)
    return mat


def reset_scene(
    width: int,
    height: int,
    bg_hex: str,
    *,
    transparent: bool = False,
    samples: int = 28,
    add_floor: bool = True,
) -> bpy.types.Object:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 6

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = transparent
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = srgb_to_linear(bg_hex)
        bg.inputs[1].default_value = 1.0

    # 3-point softbox lighting
    def add_area(name: str, loc: tuple[float, float, float], rot_deg: tuple[float, float, float], energy: float, size: float, hex_tint: str = "#FFFFFF"):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = srgb_to_linear(hex_tint)[:3]
        obj = bpy.data.objects.new(name=name, object_data=ld)
        obj.location = loc
        obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(obj)
        return obj

    add_area("KeyLight", (3.6, -3.4, 3.8), (58, 0, 48), 210.0, 3.2, "#FFFDF9")
    add_area("FillLight", (-4.2, -2.5, 2.2), (68, 0, -56), 85.0, 4.5, "#E8F7FA")
    add_area("RimLight", (-1.8, 4.2, 3.8), (118, 0, 158), 220.0, 3.0, "#DFF7FF")

    if add_floor and not transparent:
        bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, 0.0))
        floor = bpy.context.active_object
        floor.name = "ShadowCatcher"
        floor.is_shadow_catcher = True

    cam_data = bpy.data.cameras.new("StudioCamera")
    cam_data.lens = 52.0
    cam_obj = bpy.data.objects.new("StudioCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def point_camera(cam: bpy.types.Object, loc: tuple[float, float, float], target: tuple[float, float, float]) -> None:
    cam.location = Vector(loc)
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def smooth_shade(obj: bpy.types.Object) -> None:
    if obj.type == "MESH":
        for poly in obj.data.polygons:
            poly.use_smooth = True


def add_bevel_subsurf(obj: bpy.types.Object, bevel_width: float = 0.018, levels: int = 2) -> None:
    bev = obj.modifiers.new(name="Bevel", type="BEVEL")
    bev.width = bevel_width
    bev.segments = 3
    sub = obj.modifiers.new(name="Subsurf", type="SUBSURF")
    sub.levels = levels
    sub.render_levels = levels
    smooth_shade(obj)


def add_capsule(name: str, loc: tuple[float, float, float], radius: float, height: float, mat, rot=(0.0, 0.0, 0.0)) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0, location=(0, 0, 0))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (radius, radius, height * 0.5)
    bpy.ops.object.transform_apply(scale=True)
    obj.location = loc
    obj.rotation_euler = rot
    smooth_shade(obj)
    obj.data.materials.append(mat)
    return obj


def add_limb(name: str, p1: tuple[float, float, float], p2: tuple[float, float, float], radius: float, mat) -> bpy.types.Object:
    v1, v2 = Vector(p1), Vector(p2)
    mid = (v1 + v2) * 0.5
    vec = v2 - v1
    length = max(0.01, vec.length)
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=radius, depth=length, location=mid)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()
    add_bevel_subsurf(obj, bevel_width=radius * 0.35, levels=1)
    obj.data.materials.append(mat)
    return obj


def add_curve_tube(
    name: str,
    points: list[tuple[float, float, float, float]],
    mat,
    *,
    bevel_depth: float = 0.06,
    resolution: int = 24,
) -> bpy.types.Object:
    curve_data = bpy.data.curves.new(name=name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = resolution
    curve_data.bevel_depth = bevel_depth
    curve_data.bevel_resolution = 8
    curve_data.use_fill_caps = True
    spline = curve_data.splines.new("NURBS")
    spline.points.add(len(points) - 1)
    for i, (x, y, z, r) in enumerate(points):
        spline.points[i].co = (x, y, z, 1.0)
        spline.points[i].radius = r
    spline.use_endpoint_u = True
    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def add_ring(name: str, loc: tuple[float, float, float], major_r: float, minor_r: float, mat, rot_deg=(0.0, 0.0, 0.0)) -> bpy.types.Object:
    bpy.ops.mesh.primitive_torus_add(
        major_segments=64,
        minor_segments=24,
        major_radius=major_r,
        minor_radius=minor_r,
        location=loc,
        rotation=tuple(math.radians(a) for a in rot_deg),
    )
    obj = bpy.context.active_object
    obj.name = name
    smooth_shade(obj)
    obj.data.materials.append(mat)
    return obj


def build_logo() -> None:
    cam = reset_scene(512, 512, "#FFFFFF", transparent=True, samples=32, add_floor=False)
    point_camera(cam, (0.0, -4.6, 0.0), (0.0, 0.0, 0.0))
    cam.data.lens = 58.0

    navy = make_material("LogoNavy", "#0F2942", roughness=0.28, subsurface=0.05)
    teal = make_material("LogoTeal", "#0891B2", roughness=0.16, transmission=0.45, emission_hex="#0891B2", emission_strength=0.15)
    ice = make_material("LogoIce", "#22D3EE", roughness=0.14, transmission=0.55, emission_hex="#38BDF8", emission_strength=0.35)

    # 5 central vertebral equilibrium capsules aligned with gentle posture flow
    z_positions = [-0.72, -0.36, 0.0, 0.36, 0.72]
    radii = [0.16, 0.19, 0.23, 0.19, 0.16]
    for i, (z, r) in enumerate(zip(z_positions, radii)):
        mat = ice if i == 2 else teal
        bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=r, depth=0.22, location=(0, 0, z))
        seg = bpy.context.active_object
        add_bevel_subsurf(seg, bevel_width=0.045, levels=2)
        seg.data.materials.append(mat)

    # Flanking deep-navy balanced ceramic cradle wings forming an iconic vertical spine crest
    left_wing = [
        (-0.32, 0.0, -0.78, 0.75),
        (-0.78, 0.06, -0.45, 1.05),
        (-0.96, 0.08, 0.0, 1.25),
        (-0.76, 0.06, 0.48, 1.05),
        (-0.34, 0.0, 0.80, 0.72),
    ]
    right_wing = [(-x, -y, z, r) for (x, y, z, r) in left_wing]
    add_curve_tube("LeftWing", left_wing, navy, bevel_depth=0.115)
    add_curve_tube("RightWing", right_wing, navy, bevel_depth=0.115)

    # Halo ring framing center vertebra
    add_ring("CoreHalo", (0.0, 0.0, 0.0), 0.56, 0.038, ice, rot_deg=(72, 18, 0))

    bpy.context.scene.render.filepath = str(OUT_DIR / "posebalance-logo-raw.png")
    bpy.ops.render.render(write_still=True)


def build_hero() -> None:
    cam = reset_scene(960, 640, "#FAF9F6", transparent=False, samples=28, add_floor=True)
    point_camera(cam, (2.45, -5.2, 2.05), (0.0, 0.0, 1.15))
    cam.data.lens = 50.0

    porcelain = make_material("PorcelainIvory", "#D5CCC0", roughness=0.42, subsurface=0.06)
    navy = make_material("NavyMatte", "#0F2942", roughness=0.32)
    teal = make_material("TealGlass", "#0891B2", roughness=0.15, transmission=0.62, emission_hex="#0891B2", emission_strength=0.14)
    ring_glass = make_material("RingGlass", "#22D3EE", roughness=0.12, transmission=0.72, emission_hex="#38BDF8", emission_strength=0.18)

    # Minimalist sculptural torso pedestal
    add_capsule("PelvisBase", (0.0, 0.0, 0.34), 0.52, 0.62, porcelain)
    add_capsule("RibCage", (0.0, -0.02, 1.12), 0.58, 1.06, porcelain)
    add_capsule("Shoulders", (0.0, -0.02, 1.54), 0.72, 0.32, porcelain, rot=(0.0, math.radians(2.0), 0.0))
    add_capsule("NeckHead", (0.0, -0.02, 2.02), 0.24, 0.54, porcelain)

    # 9 aligned frosted-teal vertebral capsules along rear/front sculpted axis
    for i in range(9):
        t = i / 8.0
        z = 0.42 + t * 1.32
        add_capsule(f"HeroVert_{i}", (0.0, -0.52, z), 0.11, 0.11, teal)

    # Two harmonious equilibrium orbital rings
    add_ring("EqRingOuter", (0.0, 0.0, 1.15), 1.16, 0.032, ring_glass, rot_deg=(76, 14, 12))
    add_ring("EqRingInner", (0.0, 0.0, 1.18), 0.96, 0.024, navy, rot_deg=(104, -12, -18))

    bpy.context.scene.render.filepath = str(OUT_DIR / "visual_hero.png")
    bpy.ops.render.render(write_still=True)


def build_posture() -> None:
    cam = reset_scene(960, 600, "#FFFFFF", transparent=False, samples=28, add_floor=True)
    point_camera(cam, (2.35, -5.5, 2.05), (0.0, 0.0, 1.15))
    cam.data.lens = 48.0

    clay = make_material("ClayWhite", "#D6CEC2", roughness=0.42, subsurface=0.06)
    teal = make_material("TealAlign", "#0891B2", roughness=0.14, transmission=0.60, emission_hex="#0891B2", emission_strength=0.18)
    navy = make_material("NavyAxis", "#0F2942", roughness=0.30)

    # Minimal plinth
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.72, depth=0.06, location=(0, 0, 0.03))
    plinth = bpy.context.active_object
    add_bevel_subsurf(plinth, 0.015, 1)
    plinth.data.materials.append(navy)

    # Upright poised human figure (stylized matte ceramic)
    add_limb("LegL", (-0.18, 0.0, 0.06), (-0.17, 0.0, 0.95), 0.10, clay)
    add_limb("LegR", (0.18, 0.0, 0.06), (0.17, 0.0, 0.95), 0.10, clay)
    add_capsule("Pelvis", (0.0, 0.0, 1.02), 0.30, 0.32, clay)
    add_capsule("Torso", (0.0, 0.0, 1.48), 0.34, 0.78, clay)
    add_limb("ArmL", (-0.36, 0.0, 1.72), (-0.42, 0.0, 1.08), 0.075, clay)
    add_limb("ArmR", (0.36, 0.0, 1.72), (0.42, 0.0, 1.08), 0.075, clay)
    add_capsule("Head", (0.0, 0.0, 2.08), 0.20, 0.25, clay)

    # Symmetry horizon planes (shoulder & hip) + vertical axis rod
    add_ring("ShoulderPlane", (0.0, 0.0, 1.72), 0.72, 0.022, teal, rot_deg=(0.0, 0.0, 0.0))
    add_ring("HipPlane", (0.0, 0.0, 1.02), 0.56, 0.022, teal, rot_deg=(0.0, 0.0, 0.0))
    add_limb("CenterAxis", (0.0, -0.36, 0.08), (0.0, -0.36, 2.25), 0.014, navy)

    bpy.context.scene.render.filepath = str(OUT_DIR / "visual_posture.png")
    bpy.ops.render.render(write_still=True)


def build_xray() -> None:
    cam = reset_scene(960, 600, "#EDF4F6", transparent=False, samples=28, add_floor=True)
    point_camera(cam, (2.25, -4.35, 1.55), (0.0, 0.0, 1.15))
    cam.data.lens = 52.0

    navy = make_material("XrayNavy", "#0F2942", roughness=0.28)
    teal = make_material("XrayTeal", "#0891B2", roughness=0.14, transmission=0.58, emission_hex="#0891B2", emission_strength=0.14)
    frost = make_material("FrostShield", "#DDF4FA", roughness=0.22, transmission=0.72, alpha=0.82)

    # 12 articulated frosted-glass & navy vertebral segments in delicate geometric S-balance
    for i in range(12):
        t = i / 11.0
        z = 0.22 + t * 1.92
        x = 0.16 * math.sin(math.pi * 2.0 * t)
        tilt = 0.14 * math.cos(math.pi * 2.0 * t)
        mat = teal if i in (3, 4, 8, 9) else navy
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, 0.0, z))
        v = bpy.context.active_object
        v.scale = (0.34, 0.24, 0.11)
        bpy.ops.object.transform_apply(scale=True)
        v.rotation_euler = (0.0, tilt, 0.0)
        add_bevel_subsurf(v, bevel_width=0.028, levels=1)
        v.data.materials.append(mat)

    # Cobb curvature arcs & frosted privacy shield panel
    add_curve_tube("CobbArcA", [(-0.78, -0.25, 0.45, 0.9), (-0.42, -0.25, 1.15, 1.1), (-0.75, -0.25, 1.85, 0.9)], teal, bevel_depth=0.025)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.76, -0.22, 1.62))
    shield = bpy.context.active_object
    shield.scale = (0.58, 0.04, 0.44)
    bpy.ops.object.transform_apply(scale=True)
    shield.rotation_euler = (0.0, 0.0, math.radians(-12))
    add_bevel_subsurf(shield, bevel_width=0.02, levels=1)
    shield.data.materials.append(frost)

    bpy.context.scene.render.filepath = str(OUT_DIR / "visual_xray.png")
    bpy.ops.render.render(write_still=True)


def build_research() -> None:
    cam = reset_scene(840, 840, "#0F2942", transparent=False, samples=30, add_floor=False)
    point_camera(cam, (2.3, -4.0, 1.85), (0.0, 0.0, 1.15))
    cam.data.lens = 50.0

    cyan_glass = make_material("CyanResearch", "#38BDF8", roughness=0.14, transmission=0.65, emission_hex="#38BDF8", emission_strength=0.35)
    porcelain = make_material("WhitePorcelain", "#FAF9F6", roughness=0.25, subsurface=0.15)
    gold_teal = make_material("OrbitalTeal", "#0891B2", roughness=0.18, metallic=0.25, emission_hex="#22D3EE", emission_strength=0.22)

    # Precision biomechanics lattice & helical vertebrae
    for i in range(10):
        t = i / 9.0
        z = 0.28 + t * 1.74
        ang = t * math.pi * 1.4
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.13, location=(0.14 * math.sin(ang), 0.08 * math.cos(ang), z))
        s = bpy.context.active_object
        smooth_shade(s)
        s.data.materials.append(porcelain if i % 2 == 0 else cyan_glass)

    add_ring("OrbitA", (0.0, 0.0, 1.15), 1.05, 0.024, cyan_glass, rot_deg=(72, 24, 15))
    add_ring("OrbitB", (0.0, 0.0, 1.15), 0.86, 0.020, porcelain, rot_deg=(112, -20, 42))
    add_ring("OrbitC", (0.0, 0.0, 1.15), 1.24, 0.016, gold_teal, rot_deg=(88, 5, -30))

    bpy.context.scene.render.filepath = str(OUT_DIR / "visual_research.png")
    bpy.ops.render.render(write_still=True)


def build_rehab() -> None:
    cam = reset_scene(960, 600, "#F4F1EA", transparent=False, samples=28, add_floor=True)
    point_camera(cam, (2.4, -5.65, 2.05), (0.0, 0.0, 1.25))
    cam.data.lens = 48.0

    clay = make_material("RehabClay", "#D4CBC0", roughness=0.42, subsurface=0.06)
    teal = make_material("RehabTeal", "#0891B2", roughness=0.15, transmission=0.60, emission_hex="#0891B2", emission_strength=0.18)
    navy = make_material("RehabNavy", "#0F2942", roughness=0.30)

    # Plinth
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.75, depth=0.06, location=(0, 0, 0.03))
    plinth = bpy.context.active_object
    add_bevel_subsurf(plinth, 0.015, 1)
    plinth.data.materials.append(navy)

    # Balanced athletic figure with symmetrical overhead V-W arms stretch
    add_limb("LegL", (-0.20, 0.0, 0.06), (-0.18, 0.0, 0.94), 0.10, clay)
    add_limb("LegR", (0.20, 0.0, 0.06), (0.18, 0.0, 0.94), 0.10, clay)
    add_capsule("Pelvis", (0.0, 0.0, 1.00), 0.30, 0.30, clay)
    add_capsule("Torso", (0.0, 0.0, 1.46), 0.34, 0.76, clay)
    add_capsule("Head", (0.0, 0.0, 2.06), 0.19, 0.24, clay)

    # Symmetrical raised V arms
    add_limb("UpperArmL", (-0.34, 0.0, 1.72), (-0.64, 0.0, 1.98), 0.075, clay)
    add_limb("ForeArmL", (-0.64, 0.0, 1.98), (-0.82, 0.0, 2.34), 0.068, clay)
    add_limb("UpperArmR", (0.34, 0.0, 1.72), (0.64, 0.0, 1.98), 0.075, clay)
    add_limb("ForeArmR", (0.64, 0.0, 1.98), (0.82, 0.0, 2.34), 0.068, clay)

    # Symmetrical teal motion arc ribbons
    add_curve_tube(
        "MotionArcL",
        [(-0.48, -0.05, 1.05, 0.7), (-0.88, -0.05, 1.78, 1.1), (-0.82, -0.05, 2.42, 0.7)],
        teal,
        bevel_depth=0.032,
    )
    add_curve_tube(
        "MotionArcR",
        [(0.48, -0.05, 1.05, 0.7), (0.88, -0.05, 1.78, 1.1), (0.82, -0.05, 2.42, 0.7)],
        teal,
        bevel_depth=0.032,
    )

    bpy.context.scene.render.filepath = str(OUT_DIR / "visual_rehab.png")
    bpy.ops.render.render(write_still=True)


def main() -> None:
    import sys

    targets = set(sys.argv[sys.argv.index("--") + 1 :]) if "--" in sys.argv else {"logo", "hero", "posture", "xray", "research", "rehab"}
    builders = {
        "logo": ("PoseBalance 3D Logo", build_logo),
        "hero": ("visual_hero", build_hero),
        "posture": ("visual_posture", build_posture),
        "xray": ("visual_xray", build_xray),
        "research": ("visual_research", build_research),
        "rehab": ("visual_rehab", build_rehab),
    }
    for key in ("logo", "hero", "posture", "xray", "research", "rehab"):
        if key in targets:
            label, fn = builders[key]
            print(f"Rendering {label}...")
            fn()
    print("ALL_BLENDER_RENDERS_DONE")


if __name__ == "__main__":
    main()
