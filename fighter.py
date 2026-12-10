"""fighter.py - Hierarchical 3D Articulated Warriors, Verlet Cloth & Combat Engine.

Playable 5-Warrior Roster:
  1. SCORPION (Gold)    : [H] Hellfire Orb  | [E] Chained Spear Pull  | [Q] Hellfire Pillar
  2. SUB-ZERO (Cyan)    : [H] Ice Freeze    | [E] Glacial Ice Slide   | [Q] Glacial Cryo-Spire
  3. REPTILE  (Emerald) : [H] Venom Acid    | [E] Stealth Dash        | [Q] Acid Meteor Rain
  4. ERMAC    (Crimson) : [H] Soul Blast    | [E] Telekinetic Slam    | [Q] Mystic Soul Vortex
  5. RAIDEN   (Cobalt)  : [H] Electro Orb   | [E] Thunder God Fly     | [Q] Sky Thunderbolt

Implements 15-joint hierarchical 4x4 skeletal kinematics, 3D Verlet cloth simulation,
3-hit combo & counter-hit cancels, dynamic point-light projectiles, GL_BLEND alpha
stealth/ice/X-Ray anatomical skeleton rendering, and 3D joint-derived sphere hitboxes.
"""
import ctypes
import math
from dataclasses import dataclass

import glm
import numpy as np
from OpenGL import GL

from arena import PitArena
from glutils import (
    load_texture,
    make_bevel_box_mesh,
    make_cone_mesh,
    make_cranium_mesh,
    make_cube_mesh,
    make_curved_plate_mesh,
    make_cylinder_mesh,
    make_limb_mesh,
    make_ring_mesh,
    make_sphere_mesh,
    make_splatter_mesh,
    make_torso_mesh,
    merge_transformed_meshes,
    texture_path,
)

# ---------------------------------------------------------------------------
# 4-Ninja Roster Metadata (Used by Character Select Screen & Fighter Init)
# ---------------------------------------------------------------------------
NINJA_ROSTER = [
    {
        "archetype": "scorpion",
        "name": "SCORPION",
        "title": "HELLFIRE SPECTRE",
        "powers": "[H] HELLFIRE ORB   [E] HARPOON SPEAR PULL",
        "arcane_label": "[Q/L1] HELLFIRE PILLAR",
        "armor": (1.00, 0.76, 0.10),
        "suit": (0.13, 0.13, 0.16),
        "eyes": (1.00, 0.86, 0.32),
        "rim": (1.00, 0.48, 0.08),
        "proj": "fire",
    },
    {
        "archetype": "subzero",
        "name": "SUB-ZERO",
        "title": "LIN KUEI CRYOMANCER",
        "powers": "[H] ICE FREEZE ORB   [E] GLACIAL LOW SLIDE",
        "arcane_label": "[Q/L1] GLACIAL SPIRE",
        "armor": (0.14, 0.72, 1.00),
        "suit": (0.10, 0.13, 0.22),
        "eyes": (0.35, 0.94, 1.00),
        "rim": (0.20, 0.82, 1.00),
        "proj": "ice",
    },
    {
        "archetype": "reptile",
        "name": "REPTILE",
        "title": "VENOMOUS ASSASSIN",
        "powers": "[H] ACID VENOM SPIT   [E] STEALTH INVISIBILITY",
        "arcane_label": "[Q/L1] ACID METEOR RAIN",
        "armor": (0.18, 0.82, 0.24),
        "suit": (0.10, 0.16, 0.11),
        "eyes": (0.45, 1.00, 0.25),
        "rim": (0.22, 0.95, 0.30),
        "proj": "acid",
    },
    {
        "archetype": "ermac",
        "name": "ERMAC",
        "title": "LEGION OF SOULS",
        "powers": "[H] SOUL-FIRE ORB   [E] TELEKINETIC LIFT SLAM",
        "arcane_label": "[Q/L1] SOUL VORTEX STORM",
        "armor": (0.86, 0.14, 0.18),
        "suit": (0.14, 0.11, 0.13),
        "eyes": (0.35, 1.00, 0.55),
        "rim": (0.95, 0.20, 0.28),
        "proj": "soul",
    },
    {
        "archetype": "raiden",
        "name": "RAIDEN",
        "title": "GOD OF THUNDER",
        "powers": "[H] ELECTRO ORB   [E] ELECTRIC FLY",
        "arcane_label": "[Q/L1] SKY THUNDERBOLT",
        "armor": (0.18, 0.48, 0.96),
        "suit": (0.88, 0.91, 0.96),
        "eyes": (0.78, 0.98, 1.00),
        "rim": (0.38, 0.88, 1.00),
        "proj": "lightning",
    },
]

ROSTER_BY_KEY = {item["archetype"]: item for item in NINJA_ROSTER}


# ---------------------------------------------------------------------------
# Move Frame Data & Properties
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MoveSpec:
    name: str
    startup: float
    active: float
    recovery: float
    damage: float
    chip_damage: float
    knockback_x: float
    launch_y: float
    hit_stun: float
    hit_level: str          # "high", "mid", "low"
    limb: str               # "lead_fist", "rear_fist", "lead_foot", "rear_foot", "none"
    hitbox_radius: float
    meter_gain: float
    meter_cost: float = 0.0
    triggers_xray: bool = False

    @property
    def total_time(self) -> float:
        return self.startup + self.active + self.recovery


MOVES = {
    "PUNCH": MoveSpec(
        name="PUNCH", startup=0.06, active=0.12, recovery=0.14,
        damage=8.0, chip_damage=1.5, knockback_x=0.95, launch_y=0.0,
        hit_stun=0.31, hit_level="high", limb="lead_fist",
        hitbox_radius=0.44, meter_gain=9.0
    ),
    "COMBO_PUNCH": MoveSpec(
        name="COMBO_PUNCH", startup=0.06, active=0.13, recovery=0.17,
        damage=10.5, chip_damage=2.0, knockback_x=1.25, launch_y=0.0,
        hit_stun=0.38, hit_level="mid", limb="rear_fist",
        hitbox_radius=0.48, meter_gain=11.0
    ),
    "COMBO_FINISHER": MoveSpec(
        name="COMBO_FINISHER", startup=0.09, active=0.15, recovery=0.24,
        damage=15.0, chip_damage=3.0, knockback_x=5.6, launch_y=5.4,
        hit_stun=0.52, hit_level="mid", limb="rear_foot",
        hitbox_radius=0.56, meter_gain=16.0
    ),
    "KICK": MoveSpec(
        name="KICK", startup=0.11, active=0.15, recovery=0.21,
        damage=14.0, chip_damage=2.5, knockback_x=2.3, launch_y=0.0,
        hit_stun=0.42, hit_level="mid", limb="rear_foot",
        hitbox_radius=0.54, meter_gain=14.0
    ),
    "UPPERCUT": MoveSpec(
        name="UPPERCUT", startup=0.10, active=0.16, recovery=0.27,
        damage=19.0, chip_damage=3.5, knockback_x=3.5, launch_y=9.6,
        hit_stun=0.56, hit_level="mid", limb="rear_fist",
        hitbox_radius=0.54, meter_gain=18.0
    ),
    "SWEEP": MoveSpec(
        name="SWEEP", startup=0.11, active=0.15, recovery=0.24,
        damage=12.0, chip_damage=2.0, knockback_x=1.8, launch_y=4.4,
        hit_stun=0.52, hit_level="low", limb="rear_foot",
        hitbox_radius=0.52, meter_gain=12.0
    ),
    "SPECIAL": MoveSpec(
        name="SPECIAL", startup=0.18, active=0.10, recovery=0.28,
        damage=0.0, chip_damage=0.0, knockback_x=0.0, launch_y=0.0,
        hit_stun=0.0, hit_level="mid", limb="none",
        hitbox_radius=0.0, meter_gain=0.0, meter_cost=30.0
    ),
    "SIGNATURE": MoveSpec(
        name="SIGNATURE", startup=0.12, active=0.26, recovery=0.22,
        damage=13.0, chip_damage=2.5, knockback_x=2.6, launch_y=5.8,
        hit_stun=0.48, hit_level="low", limb="lead_foot",
        hitbox_radius=0.48, meter_gain=0.0, meter_cost=30.0
    ),
    "ARCANE": MoveSpec(
        name="ARCANE", startup=0.16, active=0.22, recovery=0.24,
        damage=0.0, chip_damage=0.0, knockback_x=0.0, launch_y=0.0,
        hit_stun=0.0, hit_level="mid", limb="none",
        hitbox_radius=0.0, meter_gain=0.0, meter_cost=35.0
    ),
    "XRAY": MoveSpec(
        name="XRAY", startup=0.14, active=0.18, recovery=0.30,
        damage=28.0, chip_damage=6.0, knockback_x=5.8, launch_y=7.2,
        hit_stun=0.75, hit_level="mid", limb="rear_fist",
        hitbox_radius=0.56, meter_gain=0.0, meter_cost=75.0, triggers_xray=True
    ),
}

# Per-ability cooldowns (seconds) so specials, signatures, arcane arts & X-Rays stay tactical!
ABILITY_COOLDOWNS = {
    "SPECIAL":   3.5,
    "SIGNATURE": 5.0,
    "ARCANE":    7.5,
    "XRAY":     12.0,
}


# ---------------------------------------------------------------------------
# Shared GPU Resources for Fighters, Projectiles, Spear Chain & Particles
# ---------------------------------------------------------------------------
class FighterAssets:
    def __init__(self):
        self.cube = make_cube_mesh()
        self.bevel_box = make_bevel_box_mesh(bevel=0.15, subdiv=5)
        self.cylinder = make_cylinder_mesh(segments=22)
        self.sphere = make_sphere_mesh(rings=16, sectors=24)
        self.cone = make_cone_mesh(segments=18)

        # Sculpted anatomical & curved armor primitives
        self.torso_mesh = make_torso_mesh(sectors=28)
        self.cranium_mesh = make_cranium_mesh(sectors=28)
        self.bicep_mesh = make_limb_mesh("bicep", sectors=24)
        self.forearm_mesh = make_limb_mesh("forearm", sectors=24)
        self.thigh_mesh = make_limb_mesh("thigh", sectors=24)
        self.calf_mesh = make_limb_mesh("calf", sectors=24)
        self.mask_plate = make_curved_plate_mesh(
            arc_deg=148.0, thickness=0.09, top_taper=0.92, bot_taper=0.72, crown=0.08
        )
        self.armor_plate = make_curved_plate_mesh(
            arc_deg=132.0, thickness=0.08, top_taper=0.94, bot_taper=0.80, crown=0.05
        )
        self.shock_ring = make_ring_mesh(inner_r=0.34, outer_r=0.50, segments=32)
        self.decal_disc = make_splatter_mesh(segments=28)

        # Dynamic VAO/VBO for smooth 3D martial-arts swing motion-trail ribbons
        self.trail_vao = GL.glGenVertexArrays(1)
        self.trail_vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.trail_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.trail_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, 64 * 8 * 4, None, GL.GL_STREAM_DRAW)
        stride = 8 * 4
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(3 * 4))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(2, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(6 * 4))
        GL.glEnableVertexAttribArray(2)
        GL.glBindVertexArray(0)

        # 512px procedural material textures (diffuse + specular + tangent-space normal maps!)
        self.armor_diff = load_texture(texture_path("ninja_armor_diffuse.png"))
        self.armor_spec = load_texture(texture_path("ninja_armor_specular.png"))
        self.armor_norm = load_texture(texture_path("ninja_armor_normal.png"))
        self.cloth_diff = load_texture(texture_path("ninja_cloth_diffuse.png"))
        self.cloth_spec = load_texture(texture_path("ninja_cloth_specular.png"))
        self.cloth_norm = load_texture(texture_path("ninja_cloth_normal.png"))
        self.skin_diff = load_texture(texture_path("ninja_skin_diffuse.png"))
        self.skin_spec = load_texture(texture_path("ninja_skin_specular.png"))
        self.reptile_diff = load_texture(texture_path("reptile_skin_diffuse.png"))
        self.reptile_spec = load_texture(texture_path("reptile_skin_specular.png"))
        self.reptile_norm = load_texture(texture_path("reptile_skin_normal.png"))
        self.metal_diff = load_texture(texture_path("dark_metal_diffuse.png"))
        self.metal_spec = load_texture(texture_path("dark_metal_specular.png"))

        # Cached merged GPU VAOs per (archetype, hand_open) for ultra-fast 60+ FPS rendering
        self._rig_cache: dict[tuple, list[dict]] = {}
        self._xray_batches: list[tuple[str, object]] | None = None

    @staticmethod
    def _local_mat(offset, scale, rot_x=0.0, rot_y=0.0, rot_z=0.0):
        m = glm.translate(glm.mat4(1.0), glm.vec3(*offset))
        if rot_y != 0.0:
            m = glm.rotate(m, math.radians(rot_y), glm.vec3(0.0, 1.0, 0.0))
        if rot_x != 0.0:
            m = glm.rotate(m, math.radians(rot_x), glm.vec3(1.0, 0.0, 0.0))
        if rot_z != 0.0:
            m = glm.rotate(m, math.radians(rot_z), glm.vec3(0.0, 0.0, 1.0))
        return glm.scale(m, glm.vec3(*scale))

    def get_xray_batches(self):
        if self._xray_batches is not None:
            return self._xray_batches
        groups: dict[str, list] = {}

        def add_bone(jname, mesh, offset, scale, rot_x=0.0, rot_y=0.0, rot_z=0.0):
            groups.setdefault(jname, []).append((mesh, self._local_mat(offset, scale, rot_x, rot_y, rot_z)))

        add_bone("head", self.cranium_mesh, (0.015, 0.145, 0.0), (0.195, 0.215, 0.178))
        add_bone("head", self.bevel_box, (0.082, 0.115, 0.0), (0.075, 0.048, 0.135))
        add_bone("head", self.bevel_box, (0.072, 0.048, 0.0), (0.098, 0.062, 0.108))
        add_bone("torso", self.cylinder, (-0.03, 0.28, 0.0), (0.052, 0.58, 0.052))
        add_bone("torso", self.bevel_box, (0.085, 0.34, 0.0), (0.028, 0.22, 0.048))
        for side in (1.0, -1.0):
            add_bone("torso", self.cylinder, (0.03, 0.465, side * 0.12), (0.028, 0.22, 0.028), rot_x=90.0, rot_z=-10.0)
        for ry, rw in ((0.20, 0.25), (0.27, 0.29), (0.34, 0.31), (0.41, 0.28)):
            add_bone("torso", self.armor_plate, (0.01, ry, 0.0), (0.21, 0.028, rw))
        add_bone("pelvis", self.bevel_box, (0.0, 0.01, 0.0), (0.15, 0.11, 0.27))
        for pfx in ("l_", "r_"):
            add_bone(f"{pfx}ua", self.cylinder, (0.14, 0.0, 0.0), (0.046, 0.26, 0.046), rot_z=90.0)
            add_bone(f"{pfx}fa", self.cylinder, (0.13, 0.014, 0.0), (0.030, 0.24, 0.030), rot_z=90.0)
            add_bone(f"{pfx}fa", self.cylinder, (0.13, -0.014, 0.0), (0.028, 0.24, 0.028), rot_z=90.0)
            add_bone(f"{pfx}fi", self.bevel_box, (0.045, 0.0, 0.0), (0.065, 0.024, 0.065))
            add_bone(f"{pfx}th", self.cylinder, (0.0, -0.20, 0.0), (0.056, 0.38, 0.056))
            add_bone(f"{pfx}shn", self.sphere, (0.045, 0.01, 0.0), (0.048, 0.052, 0.048))
            add_bone(f"{pfx}shn", self.cylinder, (0.008, -0.20, 0.0), (0.042, 0.37, 0.042))
            add_bone(f"{pfx}shn", self.cylinder, (-0.015, -0.20, 0.018), (0.026, 0.36, 0.026))
            add_bone(f"{pfx}bt", self.bevel_box, (0.045, 0.0, 0.0), (0.18, 0.032, 0.075))

        self._xray_batches = [(jn, merge_transformed_meshes(items)) for jn, items in groups.items()]
        return self._xray_batches

    def get_compiled_rig(self, fighter, hand_open_flag: int):
        key = (fighter.archetype, fighter.armor_color, fighter.suit_color, hand_open_flag)
        cached = self._rig_cache.get(key)
        if cached is not None:
            return cached

        arch = fighter.archetype
        is_reptile = arch == "reptile"
        is_scorpion = arch == "scorpion"
        is_subzero = arch == "subzero"
        is_ermac = arch == "ermac"
        is_raiden = arch == "raiden"

        suit = fighter.suit_color
        armor = fighter.armor_color
        leather = (0.12, 0.12, 0.15) if is_raiden else (0.16, 0.12, 0.10)
        dark_steel = (0.36, 0.39, 0.44)
        bright_steel = (0.76, 0.80, 0.86)
        gold_trim = (0.94, 0.76, 0.24) if (is_scorpion or is_ermac or is_raiden) else (0.70, 0.82, 0.94)
        if is_reptile:
            skin, skin_spec, skin_shiny = (0.48, 0.78, 0.42), 1.35, 48.0
        elif is_ermac:
            skin, skin_spec, skin_shiny = (0.74, 0.62, 0.55), 0.42, 18.0
        elif is_subzero:
            skin, skin_spec, skin_shiny = (0.88, 0.71, 0.59), 0.48, 22.0
        else:
            skin, skin_spec, skin_shiny = (0.85, 0.65, 0.51), 0.52, 24.0

        groups: dict[tuple, list] = {}

        def add(
            jname, mesh, offset, scale, color,
            mat="flat", spec=0.55, shiny=28.0,
            emissive=(0.0, 0.0, 0.0), status_tint=False,
            rot_x=0.0, rot_y=0.0, rot_z=0.0,
        ):
            gkey = (
                mat, jname,
                round(color[0], 3), round(color[1], 3), round(color[2], 3),
                round(spec, 2), round(shiny, 1),
                round(emissive[0], 3), round(emissive[1], 3), round(emissive[2], 3),
                status_tint,
            )
            groups.setdefault(gkey, []).append((mesh, self._local_mat(offset, scale, rot_x, rot_y, rot_z)))

        # --- 1. Pelvis, Obi Belt, Clan Buckle & Hip Tassets ---
        add("pelvis", self.bevel_box, (0.0, -0.01, 0.0), (0.27, 0.21, 0.36), suit, mat="cloth", spec=0.35, shiny=16.0, status_tint=True)
        add("pelvis", self.bevel_box, (0.0, 0.045, 0.0), (0.305, 0.095, 0.395), armor, mat="armor", spec=1.35, shiny=52.0, status_tint=True)
        add("pelvis", self.bevel_box, (0.0, 0.045, 0.0), (0.318, 0.046, 0.408), leather, mat="cloth", spec=0.65, shiny=28.0)
        add("pelvis", self.bevel_box, (0.162, 0.045, 0.0), (0.036, 0.082, 0.105), gold_trim, mat="metal", spec=1.9, shiny=84.0)
        add("pelvis", self.cylinder, (0.174, 0.045, 0.0), (0.062, 0.022, 0.062), armor, mat="armor", spec=1.7, shiny=72.0, rot_z=90.0)
        for side in (1.0, -1.0):
            add("pelvis", self.armor_plate, (0.0, -0.065, side * 0.195), (0.11, 0.19, 0.24), armor, mat="armor", spec=1.35, shiny=52.0, rot_y=-90.0 * side, rot_z=-12.0, status_tint=True)
            add("pelvis", self.bevel_box, (0.08, 0.045, side * 0.165), (0.065, 0.062, 0.075), leather, mat="cloth", spec=0.55)

        if is_scorpion:
            add("pelvis", self.cylinder, (0.04, -0.02, -0.225), (0.048, 0.014, 0.048), gold_trim, mat="metal", spec=1.9, shiny=82.0, rot_x=90.0)
            add("pelvis", self.cone, (0.07, -0.11, -0.228), (0.042, 0.15, 0.024), bright_steel, mat="metal", spec=2.0, shiny=92.0, rot_z=162.0)
        elif is_reptile:
            for vz in (0.13, -0.13):
                add("pelvis", self.cylinder, (0.135, 0.045, vz), (0.034, 0.082, 0.034), (0.30, 1.0, 0.32), spec=1.8, shiny=88.0, emissive=(0.12, 0.55, 0.12), rot_z=14.0)
        elif is_subzero:
            for vz in (0.13, -0.13):
                add("pelvis", self.cylinder, (0.135, 0.045, vz), (0.032, 0.080, 0.032), (0.35, 0.90, 1.0), spec=1.9, shiny=92.0, emissive=(0.08, 0.38, 0.55), rot_z=14.0)

        # --- 2. Sculpted Muscular Torso, V-Tabard & Back Katanas / Medallions ---
        add("torso_b", self.torso_mesh, (0.0, 0.255, 0.0), (0.34, 0.54, 0.50), suit, mat="cloth", spec=0.38, shiny=18.0, status_tint=True)
        for side in (1.0, -1.0):
            add("torso_b", self.bevel_box, (0.122, 0.375, side * 0.085), (0.085, 0.145, 0.148), suit, mat="cloth", spec=0.45, shiny=22.0, rot_y=-side * 8.0, status_tint=True)
            add("torso_b", self.bevel_box, (0.105, 0.255, side * 0.112), (0.145, 0.50, 0.132), armor, mat="armor", spec=1.45, shiny=58.0, rot_x=side * 13.5, rot_y=-side * 6.0, status_tint=True)
            add("torso_b", self.bevel_box, (-0.102, 0.255, side * 0.108), (0.125, 0.49, 0.128), armor, mat="armor", spec=1.35, shiny=54.0, rot_x=side * 13.5, status_tint=True)
            add("torso_b", self.bevel_box, (0.162, 0.265, side * 0.056), (0.032, 0.48, 0.024), dark_steel, mat="metal", spec=1.85, shiny=82.0, rot_x=side * 13.5)
            add("torso_b", self.bevel_box, (0.0, 0.495, side * 0.175), (0.22, 0.048, 0.115), armor, mat="armor", spec=1.55, shiny=64.0)

        if is_scorpion:
            add("torso_b", self.bevel_box, (-0.01, 0.28, 0.0), (0.33, 0.045, 0.46), leather, mat="cloth", rot_x=28.0)
            for sgn in (1.0, -1.0):
                ang_k = sgn * 31.0
                add("torso", self.cylinder, (-0.175, 0.25, 0.0), (0.034, 0.68, 0.024), (0.09, 0.09, 0.11), mat="metal", spec=1.6, shiny=76.0, rot_x=ang_k)
                add("torso", self.cylinder, (-0.175, 0.54, sgn * 0.175), (0.040, 0.04, 0.032), gold_trim, mat="metal", spec=2.0, shiny=90.0, rot_x=ang_k)
                add("torso", self.bevel_box, (-0.178, 0.575, sgn * 0.196), (0.020, 0.018, 0.082), gold_trim, mat="metal", spec=2.0, shiny=92.0, rot_x=ang_k)
                add("torso", self.cylinder, (-0.178, 0.67, sgn * 0.253), (0.030, 0.18, 0.024), armor, mat="armor", spec=1.3, rot_x=ang_k)
                add("torso", self.bevel_box, (-0.178, 0.755, sgn * 0.304), (0.034, 0.025, 0.034), gold_trim, mat="metal", spec=2.0, shiny=92.0, rot_x=ang_k)
        elif is_subzero:
            add("torso_b", self.cylinder, (0.172, 0.33, 0.0), (0.095, 0.024, 0.095), bright_steel, mat="metal", spec=2.0, shiny=92.0, rot_z=90.0)
            add("torso_b", self.sphere, (0.182, 0.33, 0.0), (0.022, 0.052, 0.052), (0.30, 0.92, 1.0), spec=2.0, shiny=96.0, emissive=(0.14, 0.55, 0.80))
        elif is_ermac:
            add("torso_b", self.bevel_box, (0.170, 0.33, 0.0), (0.032, 0.105, 0.105), gold_trim, mat="metal", spec=1.9, shiny=88.0, rot_x=45.0)
        elif is_raiden:
            # Raiden's Imperial Gold Thunder-God Chest Clasp & Glowing Electro-Core!
            add("torso_b", self.cylinder, (0.172, 0.34, 0.0), (0.105, 0.024, 0.105), gold_trim, mat="metal", spec=2.1, shiny=94.0, rot_z=90.0)
            add("torso_b", self.sphere, (0.183, 0.34, 0.0), (0.024, 0.056, 0.056), (0.55, 0.95, 1.0), spec=2.0, shiny=96.0, emissive=(0.35, 0.85, 1.35))

        # --- 3. Neck, Sculpted Head, Cowl / Raiden Straw Hat, Fierce Face & Menpo ---
        cowl_dark = (0.10, 0.11, 0.15) if is_raiden else suit
        add("head", self.cylinder, (0.006, -0.005, 0.0), (0.130, 0.13, 0.130), skin, mat="skin", spec=skin_spec, shiny=skin_shiny, status_tint=True)
        add("head", self.cylinder, (-0.004, -0.038, 0.0), (0.162, 0.082, 0.166), cowl_dark, mat="cloth", spec=0.4)
        if is_ermac:
            add("head", self.cylinder, (0.006, 0.005, 0.0), (0.142, 0.055, 0.142), (0.28, 0.24, 0.22), mat="cloth")

        # Inner skin head + Sleek integrated Shinobi Hood / Raiden Black Under-Cowl
        add("head", self.cranium_mesh, (0.012 if is_raiden else 0.006, 0.132, 0.0), (0.242 if is_raiden else 0.234, 0.258, 0.218 if is_raiden else 0.214), skin, mat="skin", spec=skin_spec, shiny=skin_shiny, status_tint=True)
        add("head", self.cranium_mesh, (-0.026 if is_raiden else -0.006, 0.136 if is_raiden else 0.134, 0.0), (0.244 if is_raiden else 0.256, 0.292, 0.236 if is_raiden else 0.242), cowl_dark, mat="cloth", spec=0.38, shiny=18.0, status_tint=True)
        hood_col = armor if is_ermac else cowl_dark
        hood_mat = "armor" if is_ermac else "cloth"
        add("head", self.armor_plate, (0.016, 0.194, 0.0), (0.260, 0.084, 0.240), hood_col, mat=hood_mat, spec=0.55, rot_z=-8.0)
        for side in (1.0, -1.0):
            add("head", self.bevel_box, (0.068 if is_raiden else 0.088, 0.146, side * (0.096 if is_raiden else 0.084)), (0.048, 0.085, 0.022), cowl_dark, mat="cloth", spec=0.35, rot_y=-side * 22.0)

        # Brow ridge + nose bridge + furrowed eyebrows + eye sockets + irises
        add("head", self.bevel_box, (0.118, 0.169, 0.0), (0.032, 0.020, 0.122), skin, mat="skin", spec=skin_spec, shiny=skin_shiny)
        add("head", self.bevel_box, (0.128, 0.138, 0.0), (0.028, 0.052, 0.024), skin, mat="skin", spec=skin_spec, shiny=skin_shiny, rot_z=-14.0)

        brow_col = (0.12, 0.22, 0.10) if is_reptile else (0.10, 0.08, 0.07)
        for side in (1.0, -1.0):
            add("head", self.bevel_box, (0.128, 0.168, side * 0.045), (0.018, 0.010, 0.045), brow_col, rot_x=side * 13.0, rot_y=-side * 12.0)
            add("head", self.bevel_box, (0.119, 0.150, side * 0.045), (0.018, 0.022, 0.042), (0.06, 0.05, 0.06), rot_y=-side * 10.0)
            if is_subzero:
                add("head", self.sphere, (0.124, 0.150, side * 0.045), (0.024, 0.020, 0.035), (0.92, 0.96, 1.0), spec=1.4, shiny=64.0)
                add("head", self.sphere, (0.132, 0.150, side * 0.045), (0.012, 0.015, 0.017), (0.28, 0.90, 1.0), emissive=fighter.eye_glow)
                add("head", self.sphere, (0.136, 0.150, side * 0.045), (0.007, 0.009, 0.009), (0.03, 0.06, 0.10))
            elif is_reptile:
                add("head", self.sphere, (0.125, 0.150, side * 0.045), (0.025, 0.021, 0.035), (0.75, 1.0, 0.25), emissive=(0.42, 0.85, 0.12))
                add("head", self.bevel_box, (0.135, 0.150, side * 0.045), (0.008, 0.019, 0.006), (0.02, 0.05, 0.02))
            else:
                add("head", self.sphere, (0.125, 0.150, side * 0.045), (0.025, 0.020, 0.036), (1.0, 0.98, 0.92), emissive=fighter.eye_glow)

        if is_subzero:
            add("head", self.bevel_box, (0.130, 0.151, -0.049), (0.010, 0.054, 0.007), (0.68, 0.16, 0.16), emissive=(0.18, 0.02, 0.02), rot_x=-6.0)

        if is_raiden:
            # Raiden's Iconic Wide Conical Woven Bamboo Straw Hat (Sugegasa) + Clean Exposed Stern Jawline!
            add("head", self.bevel_box, (0.084, 0.066, 0.0), (0.112, 0.084, 0.144), skin, mat="skin", spec=skin_spec, shiny=skin_shiny, status_tint=True)
            add("head", self.bevel_box, (0.139, 0.074, 0.0), (0.014, 0.008, 0.048), (0.52, 0.32, 0.26))
            for side in (1.0, -1.0):
                add("head", self.bevel_box, (0.026, 0.072, side * 0.090), (0.085, 0.115, 0.024), cowl_dark, mat="cloth", rot_y=-side * 12.0)
            # Woven straw conical crown + dark underside rim + golden storm band!
            add("head", self.cone, (0.005, 0.285, 0.0), (0.68, 0.19, 0.68), (0.78, 0.63, 0.36), mat="cloth", spec=0.55, shiny=20.0, rot_z=-4.0)
            add("head", self.cylinder, (0.005, 0.196, 0.0), (0.67, 0.016, 0.67), (0.28, 0.21, 0.12), mat="cloth", spec=0.35, rot_z=-4.0)
            add("head", self.cylinder, (0.005, 0.228, 0.0), (0.36, 0.030, 0.36), gold_trim, mat="metal", spec=2.0, shiny=90.0, rot_z=-4.0)
            add("head", self.cone, (0.005, 0.392, 0.0), (0.095, 0.055, 0.095), gold_trim, mat="metal", spec=2.1, shiny=94.0, rot_z=-4.0)
        else:
            # Curved 3D Menpo Respirator Mask
            add("head", self.mask_plate, (0.018, 0.066, 0.0), (0.264, 0.128, 0.238), armor, mat="armor", spec=1.55, shiny=64.0, rot_z=6.0)
            add("head", self.armor_plate, (0.028, 0.063, 0.0), (0.258, 0.114, 0.138), dark_steel, mat="metal", spec=1.85, shiny=82.0, rot_z=8.0)
            add("head", self.bevel_box, (0.152, 0.070, 0.0), (0.024, 0.112, 0.020), bright_steel, mat="metal", spec=2.0, shiny=90.0, rot_z=10.0)
            for side in (1.0, -1.0):
                for vy in (0.042, 0.064, 0.086):
                    vent_col = (0.20, 0.85, 0.24) if is_reptile else (0.06, 0.06, 0.08)
                    vent_em = (0.06, 0.30, 0.06) if is_reptile else (0.0, 0.0, 0.0)
                    add("head", self.bevel_box, (0.142, vy, side * 0.041), (0.018, 0.010, 0.036), vent_col, emissive=vent_em, rot_y=-side * 24.0, rot_x=side * 8.0)
                if is_reptile:
                    add("head", self.cone, (0.148, 0.046, side * 0.027), (0.016, 0.036, 0.016), (0.82, 0.80, 0.68), spec=1.4, rot_z=180.0)
            add("head", self.sphere, (-0.134, 0.146, 0.0), (0.055, 0.052, 0.065), armor, mat="armor", spec=1.2)

        # --- 4. Shoulders, Muscular Arms, Snug Gauntlets & 5-Digit Hands ---
        for side, pfx in ((1.0, "l_"), (-1.0, "r_")):
            add(f"{pfx}pauldron", self.armor_plate, (0.0, 0.015, side * 0.018), (0.18, 0.155, 0.21), gold_trim if is_raiden else armor, mat="metal" if is_raiden else "armor", spec=1.85 if is_raiden else 1.55, shiny=78.0 if is_raiden else 64.0, rot_y=-90.0 * side, rot_z=-26.0, status_tint=True)
            add(f"{pfx}pauldron", self.bevel_box, (0.0, 0.072, side * 0.055), (0.145, 0.028, 0.125), gold_trim if (is_scorpion or is_raiden) else dark_steel, mat="metal", spec=1.9, shiny=86.0, rot_x=-side * 18.0)
            if is_scorpion:
                add(f"{pfx}pauldron", self.cone, (0.0, 0.105, side * 0.068), (0.032, 0.065, 0.032), gold_trim, mat="metal", spec=2.0, shiny=92.0, rot_x=-side * 24.0)
            elif is_subzero:
                add(f"{pfx}pauldron", self.cone, (0.0, 0.108, side * 0.068), (0.035, 0.075, 0.035), (0.45, 0.94, 1.0), spec=2.0, shiny=96.0, emissive=(0.12, 0.45, 0.65), rot_x=-side * 26.0)

            add(f"{pfx}ua", self.sphere, (0.025, 0.0, 0.0), (0.148, 0.142, 0.148), skin, mat="skin", spec=skin_spec, shiny=skin_shiny, status_tint=True)
            add(f"{pfx}ua", self.bicep_mesh, (0.142, 0.0, 0.0), (0.146, 0.285, 0.142), skin, mat="skin", spec=skin_spec, shiny=skin_shiny, rot_z=90.0, status_tint=True)
            if is_ermac:
                for bx, br in ((0.09, 0.158), (0.15, 0.160), (0.21, 0.144)):
                    add(f"{pfx}ua", self.cylinder, (bx, 0.0, 0.0), (br, 0.032, br - 0.004), (0.30, 0.25, 0.24), mat="cloth", rot_z=86.0)
            else:
                add(f"{pfx}ua", self.cylinder, (0.135, 0.0, 0.0), (0.160, 0.032, 0.155), leather, mat="cloth", spec=0.7, rot_z=90.0)

            add(f"{pfx}fa", self.bevel_box, (0.0, -0.012, 0.0), (0.088, 0.082, 0.098), dark_steel, mat="metal", spec=1.85, shiny=82.0)
            add(f"{pfx}fa", self.forearm_mesh, (0.130, 0.0, 0.0), (0.126, 0.255, 0.126), suit, mat="cloth", spec=0.45, rot_z=90.0)
            add(f"{pfx}fa", self.forearm_mesh, (0.136, 0.0, 0.0), (0.136, 0.205, 0.136), armor, mat="armor", spec=1.55, shiny=64.0, rot_z=90.0, status_tint=True)
            add(f"{pfx}fa", self.bevel_box, (0.136, -0.048, 0.0), (0.195, 0.028, 0.068), dark_steel, mat="metal", spec=1.9, shiny=88.0)
            # Snug tapered proximal & distal wrist cuffs!
            add(f"{pfx}fa", self.cylinder, (0.052, 0.0, 0.0), (0.134, 0.022, 0.132), dark_steel, mat="metal", spec=1.9, shiny=86.0, rot_z=90.0)
            add(f"{pfx}fa", self.cylinder, (0.222, 0.0, 0.0), (0.096, 0.022, 0.100), dark_steel, mat="metal", spec=1.9, shiny=86.0, rot_z=90.0)

            blade_col = (0.45, 0.95, 1.0) if is_subzero else ((0.35, 0.88, 0.32) if is_reptile else bright_steel)
            blade_em = (0.14, 0.52, 0.72) if is_subzero else ((0.06, 0.28, 0.06) if is_reptile else (0.0, 0.0, 0.0))
            for fx_off, flen in ((0.075, 0.062), (0.135, 0.075), (0.192, 0.058)):
                add(f"{pfx}fa", self.cone, (fx_off, -0.068, 0.0), (0.022, flen, 0.016), blade_col, mat="metal", spec=2.0, shiny=94.0, emissive=blade_em, rot_z=148.0)

            add(f"{pfx}fi", self.bevel_box, (0.036, 0.0, 0.0), (0.078, 0.044, 0.088), suit, mat="cloth", spec=0.6)
            add(f"{pfx}fi", self.bevel_box, (0.034, 0.020, 0.0), (0.064, 0.018, 0.078), armor, mat="armor", spec=1.6, shiny=68.0)
            for fz in (-0.031, -0.010, 0.010, 0.031):
                if hand_open_flag:
                    add(f"{pfx}fi", self.bevel_box, (0.095, 0.004, fz), (0.062, 0.018, 0.018), skin, mat="skin", spec=skin_spec, shiny=skin_shiny, rot_z=8.0)
                else:
                    add(f"{pfx}fi", self.bevel_box, (0.076, 0.005, fz), (0.032, 0.024, 0.019), skin, mat="skin", spec=skin_spec, shiny=skin_shiny)
                    add(f"{pfx}fi", self.bevel_box, (0.072, -0.018, fz), (0.036, 0.022, 0.018), skin, mat="skin", spec=skin_spec, shiny=skin_shiny, rot_z=-35.0)
            thumb_z = -side * 0.048
            if hand_open_flag:
                add(f"{pfx}fi", self.bevel_box, (0.052, 0.008, thumb_z * 1.15), (0.052, 0.020, 0.022), skin, mat="skin", spec=skin_spec, shiny=skin_shiny, rot_y=side * 38.0)
            else:
                add(f"{pfx}fi", self.bevel_box, (0.056, -0.012, thumb_z * 0.82), (0.048, 0.022, 0.024), skin, mat="skin", spec=skin_spec, shiny=skin_shiny, rot_y=-side * 22.0)

        # --- 5. Muscular Legs, Knee Poleyns, Shin Greaves & Armored Tabi Boots ---
        for side, pfx in ((1.0, "l_"), (-1.0, "r_")):
            add(f"{pfx}th", self.sphere, (0.0, -0.01, 0.0), (0.168, 0.155, 0.168), suit, mat="cloth", spec=0.35)
            add(f"{pfx}th", self.thigh_mesh, (0.0, -0.20, 0.0), (0.184, 0.405, 0.178), suit, mat="cloth", spec=0.38, shiny=18.0, status_tint=True)
            add(f"{pfx}th", self.cylinder, (0.0, -0.18, 0.0), (0.192, 0.036, 0.186), leather, mat="cloth", spec=0.7)
            add(f"{pfx}th", self.bevel_box, (0.02, -0.18, side * 0.090), (0.075, 0.095, 0.028), dark_steel, mat="metal", spec=1.8, shiny=80.0)

            add(f"{pfx}shn", self.armor_plate, (0.012, 0.010, 0.0), (0.182, 0.125, 0.168), dark_steel, mat="metal", spec=1.9, shiny=86.0)
            add(f"{pfx}shn", self.bevel_box, (0.096, 0.012, 0.0), (0.030, 0.075, 0.068), armor, mat="armor", spec=1.6, shiny=68.0, rot_x=45.0)
            add(f"{pfx}shn", self.calf_mesh, (0.0, -0.20, 0.0), (0.156, 0.395, 0.152), suit, mat="cloth", spec=0.38)
            add(f"{pfx}shn", self.armor_plate, (0.015, -0.185, 0.0), (0.178, 0.305, 0.164), armor, mat="armor", spec=1.55, shiny=64.0, status_tint=True)
            add(f"{pfx}shn", self.bevel_box, (0.098, -0.185, 0.0), (0.024, 0.285, 0.024), dark_steel, mat="metal", spec=1.9, shiny=88.0)
            for sy, sr in ((-0.11, 0.164), (-0.26, 0.132)):
                add(f"{pfx}shn", self.cylinder, (0.0, sy, 0.0), (sr, 0.026, sr - 0.004), leather, mat="cloth", spec=0.65)

            add(f"{pfx}bt", self.cylinder, (-0.028, 0.052, 0.0), (0.126, 0.088, 0.124), suit, mat="cloth", spec=0.45)
            add(f"{pfx}bt", self.bevel_box, (-0.052, 0.014, 0.0), (0.108, 0.082, 0.126), leather, mat="cloth", spec=0.75)
            add(f"{pfx}bt", self.bevel_box, (0.036, 0.024, 0.0), (0.148, 0.068, 0.132), armor, mat="armor", spec=1.55, shiny=64.0, rot_z=-14.0)
            add(f"{pfx}bt", self.bevel_box, (0.102, 0.0, 0.0), (0.118, 0.058, 0.128), suit, mat="cloth", spec=0.65)
            add(f"{pfx}bt", self.bevel_box, (0.145, -0.005, 0.0), (0.052, 0.048, 0.122), dark_steel, mat="metal", spec=1.9, shiny=86.0)
            add(f"{pfx}bt", self.bevel_box, (0.036, -0.027, 0.0), (0.275, 0.026, 0.138), (0.07, 0.07, 0.08), spec=0.3, shiny=12.0)

        # Sort batches by material so each texture is bound ONLY ONCE per fighter!
        mat_order = {"armor": 0, "cloth": 1, "skin": 2, "metal": 3, "flat": 4}
        compiled = []
        for gkey, items in sorted(groups.items(), key=lambda kv: mat_order.get(kv[0][0], 9)):
            mat, jname, r, g, b, spec, shiny, er, eg, eb, status_tint = gkey
            compiled.append({
                "mat": mat,
                "joint": jname,
                "color": (r, g, b),
                "spec": spec,
                "shiny": shiny,
                "emissive": (er, eg, eb),
                "status_tint": status_tint,
                "mesh": merge_transformed_meshes(items),
            })

        self._rig_cache[key] = compiled
        return compiled


# ---------------------------------------------------------------------------
# Projectiles, Scorpion's 3D Chained Harpoon Spear & Particle System
# ---------------------------------------------------------------------------
PROJ_COLORS = {
    "fire":      ((1.0, 0.92, 0.55), (1.0, 0.36, 0.04), (1.0, 0.48, 0.08)),
    "ice":       ((0.80, 0.98, 1.0), (0.12, 0.72, 1.0), (0.18, 0.85, 1.0)),
    "acid":      ((0.82, 1.0, 0.55), (0.15, 0.92, 0.18), (0.25, 1.0, 0.25)),
    "soul":      ((0.75, 1.0, 0.82), (0.92, 0.12, 0.28), (0.95, 0.22, 0.38)),
    "lightning": ((0.92, 0.99, 1.0), (0.24, 0.78, 1.0), (0.38, 0.88, 1.0)),
}


class Projectile:
    """Glowing 3D Elemental Orb carrying a live OpenGL PointLight."""

    def __init__(self, owner_id: int, x: float, y: float, direction: int, kind: str = "fire"):
        self.owner_id = owner_id
        self.x = x
        self.y = y
        self.z = 0.0
        self.direction = direction
        self.kind = kind
        self.speed = 11.4 if kind == "lightning" else (10.4 if kind in ("fire", "soul") else 9.5)
        self.radius = 0.36
        self.alive = True
        self.age = 0.0

    def update(self, dt: float):
        self.age += dt
        self.x += self.direction * self.speed * dt
        if abs(self.x) > 11.5 or self.age > 2.5:
            self.alive = False

    def point_light(self):
        _, _, lcol = PROJ_COLORS.get(self.kind, PROJ_COLORS["fire"])
        return {
            "pos": (self.x, self.y, self.z + 0.35),
            "color": lcol,
            "intensity": 2.2,
            "linear": 0.22,
            "quadratic": 0.12,
        }


class HarpoonSpear:
    """Scorpion's iconic 'GET OVER HERE!' 3D Kunai Spear + taut steel chain!"""

    def __init__(self, owner: "Fighter", target: "Fighter"):
        self.owner = owner
        self.target = target
        self.direction = owner.facing
        self.tip_x = owner.x + self.direction * 0.75
        self.tip_y = owner.y + 1.22
        self.state = "FLYING"       # "FLYING" -> "REELING" or "RETRACT"
        self.alive = True
        self.age = 0.0

    def hand_pos(self) -> tuple[float, float]:
        p = self.owner.limb_world_pos["rear_fist"]
        return float(p.x), float(p.y)

    def update(self, dt: float, fx: "CombatFXSystem", sfx_out: list[str], callout_out: list[str]):
        self.age += dt
        hx, hy = self.hand_pos()

        if self.state == "FLYING":
            self.tip_x += self.direction * 16.5 * dt
            # Check max chain length (~7.5 units)
            if abs(self.tip_x - hx) > 7.5:
                self.state = "RETRACT"
                return

            # Check hit against opponent (passes harmlessly over knocked-down / waking-up targets)!
            x0, x1, y0, y1 = self.target.hurtbox_bounds()
            if x0 <= self.tip_x <= x1 and y0 <= self.tip_y <= y1 and not self.target.is_invulnerable:
                if self.target.blocking:
                    self.target.block_recoil_timer = 0.20
                    sfx_out.append("block")
                    fx.spawn_burst(self.tip_x, self.tip_y, 0.0, (0.8, 0.92, 1.0), count=14, speed=4.5)
                    fx.spawn_shockwave(self.tip_x, self.tip_y, 0.06, (0.55, 0.85, 1.0), max_scale=0.85, duration=0.18)
                    fx.spawn_impact_light(self.tip_x, self.tip_y, (0.65, 0.88, 1.0), intensity=2.4)
                    self.state = "RETRACT"
                else:
                    # IMPALED! "GET OVER HERE!!"
                    self.state = "REELING"
                    self.owner.combo_count = self.owner.combo_count + 1 if self.owner.combo_timer > 0.0 else 1
                    self.owner.combo_timer = 2.15
                    self.target.hp = max(1.0, self.target.hp - 9.0)
                    self.target.freeze_timer = 0.0
                    self.target.current_move = None
                    self.target.state = "REELING"
                    self.target.state_time = 0.0
                    self.target.hit_jolt_timer = 0.14
                    sfx_out.append("spear_pull")
                    callout_out.append("GET OVER HERE!")
                    fx.spawn_burst(self.tip_x, self.tip_y, 0.0, (1.0, 0.65, 0.12), count=22, speed=6.2)
                    fx.spawn_burst(self.tip_x, self.tip_y, 0.0, (0.78, 0.04, 0.06), count=14, speed=5.0, kind="blood")
                    fx.spawn_shockwave(self.tip_x, self.tip_y, 0.06, (1.0, 0.58, 0.10), max_scale=1.35, duration=0.24)
                    fx.spawn_impact_light(self.tip_x, self.tip_y, (1.0, 0.55, 0.10), intensity=3.5, duration=0.22)

        elif self.state == "REELING":
            stop_x = self.owner.x + self.direction * 1.12
            diff = stop_x - self.target.x
            step = 15.5 * dt
            if abs(diff) <= step or self.age > 1.1:
                self.target.x = max(PitArena.STAGE_LEFT, min(PitArena.STAGE_RIGHT, stop_x))
                self.target.vx = 0.0
                self.target.state = "HIT_STUN"
                self.target.state_time = 0.0
                self.target._stun_duration = 0.95    # Groggy stun for free Uppercut!
                self.alive = False
            else:
                self.target.x += math.copysign(step, diff)
                self.target.y = PitArena.GROUND_Y
                self.tip_x = self.target.x
                self.tip_y = self.target.y + 1.18

        elif self.state == "RETRACT":
            diff = hx - self.tip_x
            if abs(diff) < 0.6 or self.age > 0.8:
                self.alive = False
            else:
                self.tip_x += math.copysign(18.0 * dt, diff)


class ArcaneAnomaly:
    """Graphical L1 / [Q] Elemental Arcane Art: 3D Sky Thunderbolt, Hellfire Pillar, Glacial Spire, Acid Rain & Soul Vortex!"""

    def __init__(self, owner: "Fighter", target: "Fighter"):
        self.owner = owner
        self.target = target
        self.kind = owner.archetype
        self.x = max(PitArena.STAGE_LEFT + 0.5, min(PitArena.STAGE_RIGHT - 0.5, target.x))
        self.y = PitArena.GROUND_Y
        self.z = 0.0
        self.age = 0.0
        self.duration = 0.76
        self.strike_time = 0.14
        self.has_struck = False
        self.alive = True
        self.just_detonated = False

    def light_color(self) -> tuple[float, float, float]:
        return {
            "raiden":   (0.42, 0.88, 1.00),
            "scorpion": (1.00, 0.46, 0.08),
            "subzero":  (0.24, 0.88, 1.00),
            "reptile":  (0.25, 1.00, 0.28),
            "ermac":    (0.95, 0.20, 0.42),
        }.get(self.kind, (0.5, 0.85, 1.0))

    def update(self, dt: float, fx: "CombatFXSystem", sfx_out: list[str], callout_out: list[str]):
        self.age += dt
        self.just_detonated = False
        if self.age >= self.duration:
            self.alive = False
            return

        if (not self.has_struck) and self.age >= self.strike_time:
            self.has_struck = True
            self.just_detonated = True
            lcol = self.light_color()

            snd_callout = {
                "raiden":   ("thunderbolt", "THUNDER TAKE YOU!"),
                "scorpion": ("fireball",    "HELLFIRE PILLAR!"),
                "subzero":  ("iceball",     "GLACIAL SPIRE!"),
                "reptile":  ("acid",        "VENOM TEMPEST!"),
                "ermac":    ("telekinesis", "SOUL VORTEX!"),
            }
            snd, call_txt = snd_callout.get(self.kind, ("thunderbolt", "ARCANE STRIKE!"))
            sfx_out.append(snd)
            callout_out.append(call_txt)

            fx.spawn_impact_light(self.x, 1.65, lcol, intensity=5.2, duration=0.42)
            fx.spawn_shockwave(self.x, 0.03, 0.0, lcol, max_scale=2.25, duration=0.38, ground=True)
            fx.spawn_burst(self.x, 0.85, 0.0, lcol, count=32, speed=7.6, gravity=11.0, size=0.088)

            decal_cfg = {
                "raiden":   ((0.05, 0.06, 0.09), (0.20, 0.48, 0.78)),
                "scorpion": ((0.06, 0.03, 0.02), (0.52, 0.16, 0.02)),
                "subzero":  ((0.35, 0.88, 1.00), (0.12, 0.44, 0.62)),
                "reptile":  ((0.16, 0.72, 0.16), (0.10, 0.48, 0.10)),
                "ermac":    ((0.18, 0.04, 0.08), (0.42, 0.08, 0.22)),
            }
            dc, dem = decal_cfg.get(self.kind, ((0.06, 0.06, 0.08), (0.2, 0.4, 0.6)))
            fx.spawn_decal(self.x, 0.0, dc, emissive=dem, radius=0.68, alpha=0.80)

            # Hit detection against opponent within arcane eruption cylinder (never locks downed targets)!
            if not self.target.is_invulnerable and abs(self.target.x - self.x) <= 1.25 and self.target.y <= 2.45:
                if self.target.blocking:
                    self.target.hp = max(1.0, self.target.hp - 3.5)
                    self.target.block_recoil_timer = 0.24
                    self.target.vx = (1.0 if self.target.x >= self.owner.x else -1.0) * 2.8
                    sfx_out.append("block")
                    fx.spawn_burst(self.target.x, 1.15, 0.0, (0.82, 0.94, 1.0), count=16, speed=5.2)
                else:
                    dmg = {"raiden": 17.0, "scorpion": 16.0, "subzero": 12.0, "reptile": 12.0, "ermac": 16.0}.get(self.kind, 15.0)
                    self.target.hp = max(1.0 if self.target.hp > dmg else 0.0, self.target.hp - dmg)
                    self.target.stealth_timer = 0.0
                    self.target.current_move = None
                    self.target.hit_jolt_timer = 0.16
                    self.owner.combo_count = self.owner.combo_count + 1 if self.owner.combo_timer > 0.0 else 1
                    self.owner.combo_timer = 1.45

                    push_dir = 1.0 if self.target.x >= self.owner.x else -1.0
                    if self.kind == "subzero" and self.target.hp > 0.0:
                        self.target.freeze_timer = 1.20
                        self.target.state = "IDLE"
                    elif self.kind == "reptile" and self.target.hp > 0.0:
                        self.target.poison_timer = 3.0
                        self.target.vx = push_dir * 3.2
                        self.target.vy = 4.5
                        self.target.y += 0.03
                        self.target.state = "HIT_STUN"
                        self.target.state_time = 0.0
                        self.target._stun_duration = 0.38
                    else:
                        if self.kind == "scorpion":
                            self.target.burn_timer = 1.8
                        elif self.kind == "raiden":
                            self.target.shock_timer = 1.8
                        self.target.vx = push_dir * 3.6
                        self.target.vy = 7.4 if self.kind in ("raiden", "scorpion", "ermac") else 4.8
                        self.target.y += 0.03
                        self.target.state = "KNOCKDOWN" if self.target.hp > 0.0 else "KO"
                        self.target.state_time = 0.0
                        self.target.knockdown_ground_time = 0.0
                        self.target.has_hit_floor = False
                        self.target.juggle_count = min(2, self.target.juggle_count + 1)


class VerletRibbon:
    """Lightweight 3D Verlet Spring-Chain Cloth Simulator for Ninja Headbands & Raiden Thunder Sashes!"""

    def __init__(self, num_nodes: int = 5, seg_len: float = 0.095):
        self.num_nodes = num_nodes
        self.seg_len = seg_len
        self.pos = [glm.vec3(0.0, 1.5, 0.0) for _ in range(num_nodes)]
        self.prev = [glm.vec3(0.0, 1.5, 0.0) for _ in range(num_nodes)]
        self.initialized = False

    def reset(self, anchor: glm.vec3, trail_dir: glm.vec3):
        for i in range(self.num_nodes):
            p = anchor + trail_dir * (i * self.seg_len)
            self.pos[i] = glm.vec3(p)
            self.prev[i] = glm.vec3(p)
        self.initialized = True

    def step(self, anchor: glm.vec3, dt: float, wind: glm.vec3, body_center: glm.vec3, trail_dir: glm.vec3):
        if not self.initialized or glm.distance(self.pos[0], anchor) > 1.6:
            self.reset(anchor, trail_dir)
            return

        dt_c = min(max(dt, 0.001), 0.033)
        self.pos[0] = glm.vec3(anchor)
        self.prev[0] = glm.vec3(anchor)

        accel = glm.vec3(0.0, -13.5, 0.0) + wind
        for i in range(1, self.num_nodes):
            cur = self.pos[i]
            vel = (cur - self.prev[i]) * 0.89
            self.prev[i] = glm.vec3(cur)
            self.pos[i] = cur + vel + accel * (dt_c * dt_c)

        # Iterative distance & body-collision constraints keep cloth taut & non-clipping
        for _ in range(3):
            self.pos[0] = glm.vec3(anchor)
            for i in range(self.num_nodes - 1):
                p1, p2 = self.pos[i], self.pos[i + 1]
                delta = p2 - p1
                d = float(glm.length(delta))
                if d > 1e-5:
                    corr = delta * ((d - self.seg_len) / d)
                    if i == 0:
                        self.pos[i + 1] = p2 - corr
                    else:
                        self.pos[i] = p1 + corr * 0.45
                        self.pos[i + 1] = p2 - corr * 0.55

            for i in range(1, self.num_nodes):
                rel = self.pos[i] - body_center
                rd = float(glm.length(rel))
                if 1e-4 < rd < 0.21:
                    self.pos[i] = body_center + (rel / rd) * 0.21
                if self.pos[i].y < 0.03:
                    self.pos[i].y = 0.03


class CombatFXSystem:
    """Manages 3D projectiles, spears, L1 Arcane anomalies, HDR sparks, shockwaves, swing ribbons, lights & decals."""

    def __init__(self):
        self.projectiles: list[Projectile] = []
        self.spears: list[HarpoonSpear] = []
        self.arcane_zones: list[ArcaneAnomaly] = []
        self.particles: list[dict] = []
        self.shock_rings: list[dict] = []
        self.impact_lights: list[dict] = []
        self.decals: list[dict] = []
        self.trails: dict[int, list[dict]] = {1: [], 2: []}
        self.rng = np.random.default_rng(7)

    def clear(self):
        self.projectiles.clear()
        self.spears.clear()
        self.arcane_zones.clear()
        self.particles.clear()
        self.shock_rings.clear()
        self.impact_lights.clear()
        self.decals.clear()
        self.trails[1].clear()
        self.trails[2].clear()

    def spawn_impact_light(self, x: float, y: float, color: tuple, intensity=3.2, duration=0.18):
        self.impact_lights.append({
            "pos": (x, y, 0.52),
            "color": color,
            "max_int": intensity,
            "life": duration,
            "max_life": duration,
        })

    def spawn_shockwave(self, x: float, y: float, z: float, color: tuple, max_scale=1.65, duration=0.26, ground=False):
        self.shock_rings.append({
            "x": x, "y": y, "z": z,
            "color": color,
            "max_scale": max_scale,
            "life": duration,
            "max_life": duration,
            "ground": ground,
        })

    def spawn_decal(self, x: float, z: float, color: tuple, emissive=(0.0, 0.0, 0.0), radius=0.38, alpha=0.72):
        if abs(x) > PitArena.STAGE_RIGHT + 1.2:
            return
        self.decals.append({
            "x": x,
            "z": max(-1.35, min(1.35, z)),
            "color": color,
            "emissive": emissive,
            "rx": radius * float(self.rng.uniform(0.85, 1.35)),
            "rz": radius * float(self.rng.uniform(0.65, 1.10)),
            "rot": float(self.rng.uniform(0.0, 6.28)),
            "alpha": alpha,
            "life": 18.0,
        })
        if len(self.decals) > 36:
            self.decals.pop(0)

    def record_trail_sample(self, player_id: int, base_pos: glm.vec3, tip_pos: glm.vec3, color: tuple):
        lst = self.trails.setdefault(player_id, [])
        lst.append({
            "b": (float(base_pos.x), float(base_pos.y), float(base_pos.z)),
            "t": (float(tip_pos.x), float(tip_pos.y), float(tip_pos.z)),
            "color": color,
            "life": 0.13,
            "max_life": 0.13,
        })
        if len(lst) > 12:
            lst.pop(0)

    def spawn_burst(self, x, y, z, color, count=18, speed=5.5, gravity=14.0, size=0.08, kind="spark", dir_bias=0.0):
        for _ in range(count):
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            elev = float(self.rng.uniform(-0.25, 1.05))
            spd = float(self.rng.uniform(0.40, 1.08)) * speed
            life = float(self.rng.uniform(0.22, 0.54))
            self.particles.append({
                "x": x, "y": y, "z": z,
                "vx": math.cos(ang) * spd + dir_bias * float(self.rng.uniform(0.4, 1.1)),
                "vy": elev * spd + 1.9,
                "vz": math.sin(ang) * spd * 0.65,
                "color": color,
                "life": life,
                "max_life": life,
                "gravity": gravity,
                "size": size,
                "kind": kind,
            })

    def update(self, dt: float, sfx_out: list[str] | None = None, callout_out: list[str] | None = None):
        sfx_out = sfx_out if sfx_out is not None else []
        callout_out = callout_out if callout_out is not None else []

        for p in self.projectiles:
            p.update(dt)
            if p.alive and self.rng.random() < 0.78:
                core_c, outer_col, _ = PROJ_COLORS.get(p.kind, PROJ_COLORS["fire"])
                hdr_col = (outer_col[0] * 1.6, outer_col[1] * 1.6, outer_col[2] * 1.6)
                self.particles.append({
                    "x": p.x - p.direction * 0.18,
                    "y": p.y + float(self.rng.uniform(-0.13, 0.13)),
                    "z": float(self.rng.uniform(-0.13, 0.13)),
                    "vx": -p.direction * float(self.rng.uniform(1.2, 2.8)),
                    "vy": float(self.rng.uniform(-0.5, 0.9)),
                    "vz": float(self.rng.uniform(-0.4, 0.4)),
                    "color": hdr_col,
                    "life": 0.20, "max_life": 0.20, "gravity": 0.0, "size": 0.078,
                    "kind": "spark",
                })
        self.projectiles = [p for p in self.projectiles if p.alive]

        for sp in self.spears:
            sp.update(dt, self, sfx_out, callout_out)
        self.spears = [sp for sp in self.spears if sp.alive]

        for az in self.arcane_zones:
            az.update(dt, self, sfx_out, callout_out)
        self.arcane_zones = [az for az in self.arcane_zones if az.alive]

        alive_parts = []
        for pt in self.particles:
            pt["life"] -= dt
            if pt["life"] > 0.0:
                pt["vy"] -= pt["gravity"] * dt
                pt["x"] += pt["vx"] * dt
                pt["y"] += pt["vy"] * dt
                pt["z"] += pt["vz"] * dt
                if 0.025 > pt["y"] > -0.5:
                    if pt.get("kind") == "blood":
                        if self.rng.random() < 0.38:
                            self.spawn_decal(pt["x"], pt["z"], (0.20, 0.008, 0.012), radius=0.22, alpha=0.82)
                        continue
                    pt["y"] = 0.025
                    pt["vy"] *= -0.35
                    pt["vx"] *= 0.72
                alive_parts.append(pt)
        self.particles = alive_parts

        self.shock_rings = [r for r in self.shock_rings if (r.update({"life": r["life"] - dt}) or r["life"] > 0.0)]
        self.impact_lights = [l for l in self.impact_lights if (l.update({"life": l["life"] - dt}) or l["life"] > 0.0)]
        self.decals = [d for d in self.decals if (d.update({"life": d["life"] - dt}) or d["life"] > 0.0)]
        for pid in (1, 2):
            self.trails[pid] = [s for s in self.trails[pid] if (s.update({"life": s["life"] - dt}) or s["life"] > 0.0)]

    def active_point_lights(self):
        out = []
        for l in self.impact_lights:
            t = max(0.0, l["life"] / max(l["max_life"], 1e-4))
            out.append({
                "pos": l["pos"],
                "color": l["color"],
                "intensity": l["max_int"] * (t * t),
                "linear": 0.18,
                "quadratic": 0.09,
            })
        for p in self.projectiles:
            if p.alive:
                out.append(p.point_light())
        return out[:2]

    def draw_decals(self, shader, assets: FighterAssets):
        """Renders persistent blood splatters, scorch craters, frost rime & acid pools on the bridge."""
        if not self.decals:
            return
        shader.use()
        shader.set_bool("useTexture", False)
        shader.set_bool("useSpecularMap", False)
        shader.set_bool("useNormalMap", False)
        shader.set_float("wrapLighting", 0.0)
        shader.set_float("rimStrength", 0.0)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)

        for d in self.decals:
            fade = min(1.0, d["life"] / 3.0)
            shader.set_vec3("baseColor", *d["color"])
            shader.set_vec3("emissiveColor", *d["emissive"])
            shader.set_float("specStrength", 0.08)
            shader.set_float("shininess", 24.0)
            shader.set_float("alpha", d["alpha"] * fade)
            m = glm.translate(glm.mat4(1.0), glm.vec3(d["x"], PitArena.GROUND_Y + 0.005, d["z"]))
            m = glm.rotate(m, d["rot"], glm.vec3(0.0, 1.0, 0.0))
            m = glm.scale(m, glm.vec3(d["rx"] * 2.0, 1.0, d["rz"] * 2.0))
            shader.set_mat4("model", m)
            assets.decal_disc.draw()

        shader.set_vec3("emissiveColor", 0.0, 0.0, 0.0)
        shader.set_float("alpha", 1.0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)

    def draw(self, shader, assets: FighterAssets):
        shader.use()
        shader.set_bool("useTexture", False)
        shader.set_bool("useSpecularMap", False)
        shader.set_bool("useNormalMap", False)
        shader.set_float("wrapLighting", 0.0)
        shader.set_float("specStrength", 0.0)
        shader.set_float("rimStrength", 0.0)
        shader.set_vec3("baseColor", 0.04, 0.04, 0.04)

        # 1. Draw HDR Glowing 3D Elemental Projectiles + Spinning Energy Rings
        for p in self.projectiles:
            core_col, outer_col, _ = PROJ_COLORS.get(p.kind, PROJ_COLORS["fire"])
            shader.set_float("alpha", 1.0)
            shader.set_vec3("emissiveColor", core_col[0] * 1.85, core_col[1] * 1.85, core_col[2] * 1.85)
            m = glm.translate(glm.mat4(1.0), glm.vec3(p.x, p.y, p.z))
            m = glm.scale(m, glm.vec3(0.34, 0.34, 0.34))
            shader.set_mat4("model", m)
            assets.sphere.draw()

            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            shader.set_float("alpha", 0.52)
            shader.set_vec3("emissiveColor", outer_col[0] * 1.55, outer_col[1] * 1.55, outer_col[2] * 1.55)
            pulse = 1.0 + 0.16 * math.sin(p.age * 26.0)
            m2 = glm.translate(glm.mat4(1.0), glm.vec3(p.x - p.direction * 0.09, p.y, p.z))
            m2 = glm.scale(m2, glm.vec3(0.68 * pulse, 0.48 * pulse, 0.48 * pulse))
            shader.set_mat4("model", m2)
            assets.sphere.draw()

            # Orbiting elemental vortex ring around projectile
            mr = glm.translate(glm.mat4(1.0), glm.vec3(p.x, p.y, p.z))
            mr = glm.rotate(mr, p.age * 14.0, glm.vec3(1.0, 0.4, 0.2))
            mr = glm.scale(mr, glm.vec3(0.88 * pulse, 1.0, 0.88 * pulse))
            shader.set_float("alpha", 0.65)
            shader.set_mat4("model", mr)
            assets.shock_ring.draw()
            GL.glDisable(GL.GL_BLEND)

        # 2. Draw Scorpion's 3D Harpoon Chain + Blazing Kunai Spearhead
        for sp in self.spears:
            hx, hy = sp.hand_pos()
            dx, dy = sp.tip_x - hx, sp.tip_y - hy
            length = max(0.05, math.hypot(dx, dy))
            ang = math.atan2(dy, dx)
            mid_x, mid_y = 0.5 * (hx + sp.tip_x), 0.5 * (hy + sp.tip_y)

            shader.set_float("alpha", 1.0)
            shader.set_vec3("baseColor", 0.58, 0.54, 0.50)
            shader.set_vec3("emissiveColor", 0.95, 0.52, 0.08)
            mc = glm.translate(glm.mat4(1.0), glm.vec3(mid_x, mid_y, 0.0))
            mc = glm.rotate(mc, ang - math.pi * 0.5, glm.vec3(0.0, 0.0, 1.0))
            mc = glm.scale(mc, glm.vec3(0.055, length, 0.055))
            shader.set_mat4("model", mc)
            assets.cylinder.draw()

            shader.set_vec3("emissiveColor", 1.75, 1.15, 0.28)
            mt = glm.translate(glm.mat4(1.0), glm.vec3(sp.tip_x, sp.tip_y, 0.0))
            mt = glm.rotate(mt, -math.pi * 0.5 if sp.direction > 0 else math.pi * 0.5, glm.vec3(0.0, 0.0, 1.0))
            mt = glm.scale(mt, glm.vec3(0.20, 0.46, 0.20))
            shader.set_mat4("model", mt)
            assets.cone.draw()

        # 2b. Draw 3D Graphical L1 / [Q] Arcane Anomalies (Sky Thunderbolt, Hellfire Pillar, Glacial Spire, etc.)!
        ident = glm.mat4(1.0)
        for az in self.arcane_zones:
            prog = min(1.0, az.age / max(az.duration, 1e-4))
            fade = max(0.0, 1.0 - max(0.0, (prog - 0.55) / 0.45))
            lcol = az.light_color()

            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            # Glowing arcane ground summoning sigil ring
            shader.set_vec3("baseColor", 0.04, 0.04, 0.06)
            shader.set_vec3("emissiveColor", lcol[0] * 1.9, lcol[1] * 1.9, lcol[2] * 1.9)
            shader.set_float("alpha", 0.78 * fade)
            msig = glm.translate(ident, glm.vec3(az.x, 0.022, 0.0))
            msig = glm.rotate(msig, az.age * 7.5, glm.vec3(0.0, 1.0, 0.0))
            msig = glm.scale(msig, glm.vec3(1.85, 1.0, 1.85))
            shader.set_mat4("model", msig)
            assets.shock_ring.draw()

            if az.has_struck:
                erupt_t = min(1.0, (az.age - az.strike_time) / 0.14)
                if az.kind == "raiden":
                    # Towering 11-segment Jagged 3D HDR Sky Lightning Bolt + Forked Branches + Hand Chain Arc!
                    q_seed = int(az.age * 38.0)
                    shader.set_float("alpha", 0.95 * fade)
                    p_prev = glm.vec3(az.x + 0.25 * math.sin(q_seed), 6.9, 0.0)
                    for seg in range(1, 12):
                        u_b = seg / 11.0
                        jit_x = (0.42 * math.sin(q_seed * 2.9 + seg * 3.1)) if seg < 11 else 0.0
                        jit_z = (0.24 * math.cos(q_seed * 4.3 + seg * 2.2)) if seg < 11 else 0.0
                        pt_b = glm.vec3(az.x + jit_x, 6.9 * (1.0 - u_b), jit_z)
                        diff = pt_b - p_prev
                        slen = max(0.05, float(glm.length(diff)))
                        mid = (p_prev + pt_b) * 0.5
                        ang_b = math.atan2(float(diff.y), float(diff.x)) - math.pi * 0.5
                        # Bright white-cyan plasma core
                        shader.set_vec3("emissiveColor", 1.75, 2.25, 2.85)
                        mb = glm.scale(glm.rotate(glm.translate(ident, mid), ang_b, glm.vec3(0.0, 0.0, 1.0)), glm.vec3(0.11 * fade + 0.03, slen * 1.05, 0.11 * fade + 0.03))
                        shader.set_mat4("model", mb)
                        assets.cylinder.draw()
                        # Secondary forked lightning branch at mid-altitude!
                        if seg in (4, 7):
                            br_dir = 1.0 if seg == 4 else -1.0
                            b_end = pt_b + glm.vec3(br_dir * 0.95, -0.95, 0.15 * br_dir)
                            bd = b_end - pt_b
                            blen = float(glm.length(bd))
                            bang = math.atan2(float(bd.y), float(bd.x)) - math.pi * 0.5
                            shader.set_vec3("emissiveColor", 0.65, 1.65, 2.55)
                            mbr = glm.scale(glm.rotate(glm.translate(ident, (pt_b + b_end) * 0.5), bang, glm.vec3(0.0, 0.0, 1.0)), glm.vec3(0.05, blen, 0.05))
                            shader.set_mat4("model", mbr)
                            assets.cylinder.draw()
                        p_prev = pt_b
                    # Ground plasma impact dome
                    shader.set_float("alpha", 0.45 * fade)
                    shader.set_vec3("emissiveColor", 0.75, 1.75, 2.45)
                    md = glm.scale(glm.translate(ident, glm.vec3(az.x, 0.15, 0.0)), glm.vec3(1.45 * erupt_t, 1.35 * erupt_t, 1.45 * erupt_t))
                    shader.set_mat4("model", md)
                    assets.sphere.draw()

                elif az.kind == "scorpion":
                    # Swirling 3D HDR Hellfire Vortex Pillar + Magma Rings!
                    for li in range(6):
                        ly = 0.25 + li * 0.58 * erupt_t
                        rad_f = (0.72 - li * 0.07) * (0.85 + 0.15 * math.sin(az.age * 24.0 + li))
                        sw_x = 0.12 * math.sin(az.age * 19.0 + li * 1.3)
                        shader.set_float("alpha", (0.72 - li * 0.07) * fade)
                        shader.set_vec3("emissiveColor", 2.15, 0.78 - li * 0.08, 0.10)
                        mf = glm.scale(glm.translate(ident, glm.vec3(az.x + sw_x, ly, 0.0)), glm.vec3(rad_f, 0.88, rad_f))
                        shader.set_mat4("model", mf)
                        assets.cone.draw()

                elif az.kind == "subzero":
                    # 5 Giant Translucent Crystalline Ice Spires Erupting from the Floor!
                    shader.set_vec3("baseColor", 0.45, 0.92, 1.0)
                    shader.set_vec3("emissiveColor", 0.38, 1.45, 2.05)
                    shader.set_float("alpha", 0.78 * fade)
                    for ox, h_s, r_s, tilt in ((0.0, 2.55, 0.58, 0.0), (-0.42, 1.85, 0.42, 16.0), (0.42, 1.85, 0.42, -16.0), (-0.76, 1.25, 0.30, 28.0), (0.76, 1.25, 0.30, -28.0)):
                        cur_h = h_s * erupt_t
                        ms = glm.translate(ident, glm.vec3(az.x + ox, cur_h * 0.46, 0.0))
                        ms = glm.rotate(ms, math.radians(tilt), glm.vec3(0.0, 0.0, 1.0))
                        ms = glm.scale(ms, glm.vec3(r_s, cur_h, r_s))
                        shader.set_mat4("model", ms)
                        assets.cone.draw()

                elif az.kind == "reptile":
                    # Diagonal Shower of 7 Glowing 3D Venomous Acid Meteors + Rising Toxic Globules!
                    shader.set_vec3("emissiveColor", 0.45, 2.05, 0.38)
                    shader.set_float("alpha", 0.85 * fade)
                    for mi in range(7):
                        fall_u = ((az.age * 2.8 + mi * 0.27) % 1.0)
                        mx = az.x + (mi - 3) * 0.28 + (1.0 - fall_u) * (-0.55 * az.owner.facing)
                        my = 4.6 * (1.0 - fall_u) + 0.12
                        mz = 0.22 * math.sin(mi * 2.1)
                        mm = glm.scale(glm.translate(ident, glm.vec3(mx, my, mz)), glm.vec3(0.24, 0.38, 0.24))
                        shader.set_mat4("model", mm)
                        assets.sphere.draw()

                else:  # ermac
                    # Double-Helix Tornado of 8 Spectral Souls Orbiting Target!
                    for si in range(8):
                        ang_s = az.age * 12.5 + si * (math.pi * 0.25)
                        sy = 0.25 + (si / 7.0) * 2.35 * erupt_t
                        sr = (0.85 - 0.35 * prog) * (0.65 + 0.35 * (si / 7.0))
                        sx = az.x + sr * math.cos(ang_s)
                        sz = sr * math.sin(ang_s)
                        if si % 2 == 0:
                            shader.set_vec3("emissiveColor", 0.38, 2.05, 0.82)
                        else:
                            shader.set_vec3("emissiveColor", 2.05, 0.25, 0.48)
                        shader.set_float("alpha", 0.86 * fade)
                        mso = glm.scale(glm.translate(ident, glm.vec3(sx, sy, sz)), glm.vec3(0.24, 0.28, 0.24))
                        shader.set_mat4("model", mso)
                        assets.sphere.draw()

            GL.glDisable(GL.GL_BLEND)

        # 3. Draw Velocity-Stretched HDR Sparks & Blood Droplets
        shader.set_float("alpha", 1.0)
        for pt in self.particles:
            ratio = max(0.0, pt["life"] / pt["max_life"])
            s = pt["size"] * (0.35 + 0.65 * ratio)
            c = pt["color"]
            is_blood = pt.get("kind") == "blood"
            if is_blood:
                shader.set_vec3("baseColor", c[0], c[1], c[2])
                shader.set_vec3("emissiveColor", c[0] * 0.35, 0.01, 0.01)
                m = glm.translate(glm.mat4(1.0), glm.vec3(pt["x"], pt["y"], pt["z"]))
                m = glm.scale(m, glm.vec3(s * 1.1, s * 1.1, s * 1.1))
                shader.set_mat4("model", m)
                assets.sphere.draw()
            else:
                shader.set_vec3("baseColor", 0.05, 0.05, 0.05)
                shader.set_vec3("emissiveColor", c[0] * ratio * 1.75, c[1] * ratio * 1.75, c[2] * ratio * 1.75)
                spd2d = math.hypot(pt["vx"], pt["vy"])
                stretch = min(4.2, 1.0 + spd2d * 0.28)
                ang_v = math.atan2(pt["vy"], pt["vx"])
                m = glm.translate(glm.mat4(1.0), glm.vec3(pt["x"], pt["y"], pt["z"]))
                m = glm.rotate(m, ang_v, glm.vec3(0.0, 0.0, 1.0))
                m = glm.scale(m, glm.vec3(s * stretch, s * 0.48, s * 0.48))
                shader.set_mat4("model", m)
                assets.cube.draw()

        # 4. Draw Expanding 3D Impact & Ground-Slam Shockwave Rings + Martial-Arts Swing Ribbons
        if self.shock_rings or self.trails[1] or self.trails[2]:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            shader.set_vec3("baseColor", 0.05, 0.05, 0.05)

            for r in self.shock_rings:
                prog = 1.0 - max(0.0, r["life"] / max(r["max_life"], 1e-4))
                fade = (1.0 - prog) ** 1.4
                sc = (0.22 + 0.78 * (prog ** 0.55)) * r["max_scale"] * 2.0
                c = r["color"]
                shader.set_vec3("emissiveColor", c[0] * 1.85, c[1] * 1.85, c[2] * 1.85)
                shader.set_float("alpha", 0.78 * fade)
                m = glm.translate(glm.mat4(1.0), glm.vec3(r["x"], r["y"], r["z"]))
                if not r["ground"]:
                    m = glm.rotate(m, math.radians(90.0), glm.vec3(1.0, 0.0, 0.0))
                    m = glm.rotate(m, math.radians(18.0), glm.vec3(0.0, 0.0, 1.0))
                m = glm.scale(m, glm.vec3(sc, 1.0, sc))
                shader.set_mat4("model", m)
                assets.shock_ring.draw()

            # Smooth 3D Triangle-Strip Swing Motion Ribbons
            shader.set_mat4("model", glm.mat4(1.0))
            for pid in (1, 2):
                samples = self.trails[pid]
                n = len(samples)
                if n < 2:
                    continue
                c = samples[-1]["color"]
                avg_life = samples[-1]["life"] / max(samples[-1]["max_life"], 1e-4)
                shader.set_vec3("emissiveColor", c[0] * 1.80, c[1] * 1.80, c[2] * 1.80)
                shader.set_float("alpha", 0.52 * avg_life)

                buf = np.zeros((2 * n, 8), dtype=np.float32)
                buf[:, 5] = 1.0  # +Z normal
                for idx_s, smp in enumerate(samples):
                    t_w = ((idx_s + 1) / n) ** 0.75
                    bx, by, bz = smp["b"]
                    tx, ty, tz = smp["t"]
                    # Taper width smoothly toward the oldest tail
                    ix = tx + (bx - tx) * (0.55 * t_w)
                    iy = ty + (by - ty) * (0.55 * t_w)
                    iz = tz + (bz - tz) * (0.55 * t_w)
                    buf[2 * idx_s, 0:3] = (ix, iy, iz + 0.03)
                    buf[2 * idx_s + 1, 0:3] = (tx, ty, tz + 0.03)

                GL.glBindVertexArray(assets.trail_vao)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, assets.trail_vbo)
                GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, buf.nbytes, buf)
                GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 2 * n)
                GL.glBindVertexArray(0)

            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

        shader.set_float("alpha", 1.0)
        shader.set_vec3("emissiveColor", 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Hierarchical 3D Ninja Fighter
# ---------------------------------------------------------------------------
class Fighter:
    MAX_HP = 200.0
    MAX_METER = 100.0

    def __init__(self, player_id: int, name: str, archetype: str, start_x: float, facing: int):
        self.player_id = player_id
        self.start_x = start_x
        self.default_facing = facing
        self.wins = 0
        self.set_archetype(archetype, custom_name=name)
        self.reset_for_round()

    def set_archetype(self, archetype: str, custom_name: str | None = None):
        info = ROSTER_BY_KEY.get(archetype, ROSTER_BY_KEY["scorpion"])
        self.archetype = info["archetype"]
        self.name = custom_name or info["name"]
        self.armor_color = info["armor"]
        self.suit_color = info["suit"]
        self.eye_glow = info["eyes"]
        self.rim_color = info["rim"]
        self.proj_kind = info["proj"]

    def reset_for_round(self):
        self.x = self.start_x
        self.y = PitArena.GROUND_Y
        self.z = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.facing = self.default_facing

        self.hp = self.MAX_HP
        self.display_hp = self.MAX_HP
        self.meter = 30.0
        self.ability_cooldowns = {k: 0.0 for k in ABILITY_COOLDOWNS}
        self.wakeup_invuln_timer = 0.0
        self.knockdown_ground_time = 0.0
        self.has_hit_floor = False
        self.juggle_count = 0
        self.chain_depth = 0

        self.state = "IDLE"
        self.state_time = 0.0
        self.anim_clock = 0.0

        self.current_move: MoveSpec | None = None
        self.move_has_hit = False
        self.projectile_spawned = False
        self.signature_triggered = False
        self.combo_queued = False
        self.queued_next_move: str | None = None
        self.combo_count = 0
        self.combo_timer = 0.0
        self._opp_gap = 4.0

        self.crouching = False
        self.blocking = False
        self.freeze_timer = 0.0
        self.burn_timer = 0.0
        self.shock_timer = 0.0              # Raiden high-voltage plasma veins!
        self.poison_timer = 0.0             # Reptile corrosive acid DoT!
        self.stealth_timer = 0.0            # Reptile optical invisibility!
        self.tk_lift_timer = 0.0            # Ermac telekinetic levitation!
        self.pit_falling = False

        # Impact recoil & hit-stop micro-shudder state
        self.hit_zone = "mid"
        self.hit_twist = 1.0
        self.hit_jolt_timer = 0.0
        self.hit_jolt_phase = 0.0
        self.block_recoil_timer = 0.0
        self.bounced_on_deck = False

        self.limb_world_pos = {
            "lead_fist": glm.vec3(self.x, 1.25, 0.0),
            "rear_fist": glm.vec3(self.x, 1.25, 0.0),
            "lead_elbow": glm.vec3(self.x, 1.25, 0.0),
            "rear_elbow": glm.vec3(self.x, 1.25, 0.0),
            "lead_foot": glm.vec3(self.x, 0.20, 0.0),
            "rear_foot": glm.vec3(self.x, 0.20, 0.0),
            "lead_knee": glm.vec3(self.x, 0.50, 0.0),
            "rear_knee": glm.vec3(self.x, 0.50, 0.0),
            "head": glm.vec3(self.x, 1.65, 0.0),
            "chest": glm.vec3(self.x, 1.15, 0.0),
        }
        self.cloth_ribbons = [VerletRibbon(num_nodes=5, seg_len=0.095), VerletRibbon(num_nodes=5, seg_len=0.095)]

    def step_cloth(self, dt: float, stage_key: str = "the_pit"):
        """Updates real-time 3D Verlet spring-chain cloth streamers with inertia, gravity & stage wind!"""
        J = getattr(self, "_joints", None)
        if not J:
            return
        wind_x = 0.0
        if stage_key == "frost_shrine":
            wind_x = 2.8 + 0.9 * math.sin(self.anim_clock * 3.1)
        elif stage_key == "sky_temple":
            wind_x = 3.4 + 1.2 * math.sin(self.anim_clock * 4.2)
        else:
            wind_x = 0.45 * math.sin(self.anim_clock * 2.2)
        wind = glm.vec3(wind_x, 0.35 * math.sin(self.anim_clock * 5.4), 0.25 * math.cos(self.anim_clock * 3.7))
        trail = glm.vec3(-self.facing * 0.85, -0.45, 0.0)

        if self.archetype == "raiden":
            # Raiden's Twin Flowing Thunder-God Obi Sash Ribbons anchored at waist!
            body_c = glm.vec3(J["pelvis"] * glm.vec4(0.0, -0.08, 0.0, 1.0))
            for idx_c, z_s in enumerate((0.15, -0.15)):
                anc = glm.vec3(J["pelvis"] * glm.vec4(-0.12, 0.02, z_s, 1.0))
                self.cloth_ribbons[idx_c].step(anc, dt, wind, body_c, trail)
        else:
            # Iconic MK Ninja Flowing Headband Streamers anchored at back of cowl!
            body_c = glm.vec3(J["head"] * glm.vec4(0.0, 0.08, 0.0, 1.0))
            for idx_c, z_s in enumerate((0.038, -0.038)):
                anc = glm.vec3(J["head"] * glm.vec4(-0.138, 0.145 - 0.016 * idx_c, z_s, 1.0))
                self.cloth_ribbons[idx_c].step(anc, dt, wind, body_c, trail)

    def tick_visual_jolts(self, raw_dt: float):
        """Advances hit-stop impact vibration & block shudder even while sim_dt is frozen."""
        if self.hit_jolt_timer > 0.0:
            self.hit_jolt_timer = max(0.0, self.hit_jolt_timer - raw_dt)
            self.hit_jolt_phase += raw_dt * 62.0
            self._update_joint_matrices()
        if self.block_recoil_timer > 0.0:
            self.block_recoil_timer = max(0.0, self.block_recoil_timer - raw_dt)

    @property
    def on_ground(self) -> bool:
        return (not self.pit_falling) and (self.tk_lift_timer <= 0.0) and (self.y <= PitArena.GROUND_Y + 0.001)

    @property
    def is_invulnerable(self) -> bool:
        """Hittable in mid-air for up to 3 juggle hits; 100% protected once on the floor or waking up!"""
        if self.state == "KO" or self.wakeup_invuln_timer > 0.0:
            return True
        if self.state == "KNOCKDOWN":
            if self.has_hit_floor or self.on_ground or self.juggle_count >= 3:
                return True
        return False

    def can_use_ability(self, move_key: str) -> bool:
        """Checks both super meter cost AND per-ability cooldown timer."""
        return (
            self.meter >= MOVES[move_key].meter_cost
            and self.ability_cooldowns.get(move_key, 0.0) <= 0.0
        )

    def hurtbox_bounds(self):
        half_w = 0.36
        if self.state in ("KNOCKDOWN", "KO"):
            return (self.x - 0.55, self.x + 0.55, self.y, self.y + 0.45)
        is_low = self.crouching or (
            self.state == "ATTACK" and self.current_move and self.current_move.name == "SIGNATURE" and self.archetype == "subzero"
        )
        top_y = 1.15 if is_low else 1.82
        return (self.x - half_w, self.x + half_w, self.y, self.y + top_y)

    def active_hitbox(self):
        if self.state != "ATTACK" or self.current_move is None or self.move_has_hit:
            return None
        mv = self.current_move
        # Scorpion & Ermac handle SIGNATURE via HarpoonSpear / Telekinesis rather than limb hitbox
        if mv.name == "SIGNATURE" and self.archetype in ("scorpion", "ermac"):
            return None
        if mv.name == "SIGNATURE" and self.archetype == "raiden":
            if mv.startup <= self.state_time <= (mv.startup + mv.active):
                center = glm.vec3(self.x + self.facing * 0.65, self.y + 1.05, 0.0)
                return (center, 0.56, mv)
            return None
        if mv.limb == "none":
            return None
        if mv.startup <= self.state_time <= (mv.startup + mv.active):
            center = self.limb_world_pos.get(mv.limb, glm.vec3(self.x + self.facing * 0.8, self.y + 1.1, 0.0))
            return (center, mv.hitbox_radius, mv)
        return None

    def apply_commands(self, cmd: dict, can_fight: bool = True, sfx_out: list[str] | None = None):
        sfx_out = sfx_out if sfx_out is not None else []
        if not can_fight:
            cmd = {}

        if self.freeze_timer > 0.0 or self.tk_lift_timer > 0.0 or self.state in (
            "HIT_STUN", "KNOCKDOWN", "KO", "DIZZY", "VICTORY", "REELING"
        ):
            return

        # Fluid Freeform Martial-Arts Mash-Up Chains & Special Cancels:
        # Mix PUNCH / COMBO_PUNCH / KICK freely up to 3 normal hits, plus Special/Signature/Arcane/X-Ray cancels!
        if self.state == "ATTACK" and self.current_move and self.current_move.name in ("PUNCH", "COMBO_PUNCH", "KICK", "COMBO_FINISHER"):
            if self.state_time > 0.045:
                mv_cur = self.current_move.name
                want_d = bool(cmd.get("down")) and self.on_ground
                if cmd.get("xray") and self.can_use_ability("XRAY"):
                    self.queued_next_move = "XRAY"
                elif cmd.get("arcane") and self.can_use_ability("ARCANE"):
                    self.queued_next_move = "ARCANE"
                elif cmd.get("signature") and self.can_use_ability("SIGNATURE"):
                    self.queued_next_move = "SIGNATURE"
                elif cmd.get("special") and self.can_use_ability("SPECIAL"):
                    self.queued_next_move = "SPECIAL"
                elif mv_cur in ("PUNCH", "COMBO_PUNCH", "KICK") and self.chain_depth < 2:
                    if cmd.get("uppercut") or (want_d and cmd.get("punch")):
                        self.queued_next_move = "UPPERCUT"
                    elif want_d and cmd.get("kick"):
                        self.queued_next_move = "SWEEP"
                    elif cmd.get("kick"):
                        self.queued_next_move = "KICK" if (mv_cur == "PUNCH" and self.chain_depth == 0) else "COMBO_FINISHER"
                    elif cmd.get("punch"):
                        self.combo_queued = True
                        self.queued_next_move = "COMBO_PUNCH" if (mv_cur in ("PUNCH", "KICK") and self.chain_depth == 0) else "COMBO_FINISHER"
            return

        if self.state == "ATTACK":
            return

        want_down = bool(cmd.get("down")) and self.on_ground
        want_block = bool(cmd.get("block")) and self.on_ground

        if cmd.get("xray") and self.can_use_ability("XRAY"):
            self._start_move("XRAY", sfx_out)
            return
        if cmd.get("arcane") and self.can_use_ability("ARCANE"):
            self._start_move("ARCANE", sfx_out)
            return
        if cmd.get("signature") and self.can_use_ability("SIGNATURE"):
            self._start_move("SIGNATURE", sfx_out)
            return
        if cmd.get("special") and self.can_use_ability("SPECIAL"):
            self._start_move("SPECIAL", sfx_out)
            return
        if cmd.get("uppercut") or (want_down and cmd.get("punch")):
            self._start_move("UPPERCUT", sfx_out)
            return
        if want_down and cmd.get("kick"):
            self._start_move("SWEEP", sfx_out)
            return
        if cmd.get("punch"):
            self._start_move("PUNCH", sfx_out)
            return
        if cmd.get("kick"):
            self._start_move("KICK", sfx_out)
            return

        self.blocking = want_block
        self.crouching = want_down

        if want_block:
            self.state = "BLOCK"
            self.vx = 0.0
            return

        if cmd.get("up") and self.on_ground:
            self.vy = 9.8
            self.y += 0.02
            self.crouching = False
            self.state = "JUMP"
            sfx_out.append("whoosh")
            self.vx = 4.2 if cmd.get("right") else (-4.2 if cmd.get("left") else 0.0)
            return

        if not self.on_ground:
            self.state = "JUMP"
            return

        if want_down:
            self.state = "CROUCH"
            self.vx = 0.0
            return

        move_dir = (1 if cmd.get("right") else 0) - (1 if cmd.get("left") else 0)
        if move_dir != 0:
            fwd = (move_dir == self.facing)
            self.vx = move_dir * (4.3 if fwd else 3.5)
            self.state = "WALK_FWD" if fwd else "WALK_BACK"
        else:
            self.vx = 0.0
            self.state = "IDLE"

    def _start_move(self, move_key: str, sfx_out: list[str], is_chain: bool = False):
        mv = MOVES[move_key]
        self.meter = max(0.0, self.meter - mv.meter_cost)
        if move_key in ABILITY_COOLDOWNS:
            self.ability_cooldowns[move_key] = ABILITY_COOLDOWNS[move_key]
        self.wakeup_invuln_timer = 0.0      # Attacking ends wakeup invulnerability fairly
        self.chain_depth = (self.chain_depth + 1) if is_chain else 0
        self.current_move = mv
        self.state = "ATTACK"
        self.state_time = 0.0
        self.move_has_hit = False
        self.projectile_spawned = False
        self.signature_triggered = False
        self.combo_queued = False
        self.queued_next_move = None
        self.blocking = False

        if move_key in ("PUNCH", "COMBO_PUNCH", "COMBO_FINISHER", "KICK", "UPPERCUT", "SWEEP", "XRAY"):
            sfx_out.append("whoosh")

        if self.on_ground:
            if move_key == "SIGNATURE":
                if self.archetype == "subzero":
                    self.vx = self.facing * 10.5    # Fast Glacial Ice Slide!
                    sfx_out.append("iceball")
                elif self.archetype == "reptile":
                    self.vx = self.facing * 7.5
                    self.stealth_timer = 3.0        # Chameleon Stealth Invisibility!
                    sfx_out.append("acid")
                elif self.archetype == "raiden":
                    self.vx = self.facing * 13.0    # Raiden's Iconic Horizontal "ELECTRIC FLY!" Torpedo!
                    sfx_out.append("thunderbolt")
                else:
                    self.vx = 0.0
            else:
                base_lunge = {
                    "PUNCH": 2.1, "COMBO_PUNCH": 3.0, "COMBO_FINISHER": 4.2,
                    "KICK": 2.9, "UPPERCUT": 2.4, "SWEEP": 1.6, "XRAY": 6.4,
                }.get(move_key, 0.0)
                # Proximity Footwork Magnetism: smoothly closes whiff gaps when within striking zone!
                mag_boost = 0.0
                if base_lunge > 0.0 and 0.80 < self._opp_gap < 2.40:
                    mag_boost = min(5.4, (self._opp_gap - 0.80) * 3.85)
                self.vx = self.facing * (base_lunge + mag_boost)

    def update(self, dt: float, opponent: "Fighter", fx: CombatFXSystem,
               sfx_out: list[str] | None = None, callout_out: list[str] | None = None,
               stage_key: str = "the_pit"):
        sfx_out = sfx_out if sfx_out is not None else []
        callout_out = callout_out if callout_out is not None else []

        self.anim_clock += dt
        self.state_time += dt
        self._opp_gap = abs(opponent.x - self.x)

        if self.display_hp > self.hp:
            self.display_hp = max(self.hp, self.display_hp - 52.0 * dt)
        else:
            self.display_hp = self.hp

        if self.state not in ("KO", "DIZZY"):
            self.meter = min(self.MAX_METER, self.meter + 2.2 * dt)
        for ak in self.ability_cooldowns:
            if self.ability_cooldowns[ak] > 0.0:
                self.ability_cooldowns[ak] = max(0.0, self.ability_cooldowns[ak] - dt)
        if self.wakeup_invuln_timer > 0.0:
            self.wakeup_invuln_timer = max(0.0, self.wakeup_invuln_timer - dt)

        if self.combo_timer > 0.0:
            self.combo_timer = max(0.0, self.combo_timer - dt)
            # Reset combo counter once the opponent has genuinely recovered to neutral/actionable play!
            opp_neutral = (
                opponent.freeze_timer <= 0.0
                and opponent.tk_lift_timer <= 0.0
                and opponent.state in ("IDLE", "WALK_FWD", "WALK_BACK", "CROUCH", "BLOCK", "JUMP", "ATTACK")
                and opponent.state_time > 0.10
            )
            if self.combo_timer <= 0.0 or opp_neutral:
                self.combo_timer = 0.0
                self.combo_count = 0

        if self.burn_timer > 0.0:
            self.burn_timer = max(0.0, self.burn_timer - dt)

        if self.shock_timer > 0.0:
            self.shock_timer = max(0.0, self.shock_timer - dt)

        if self.stealth_timer > 0.0:
            self.stealth_timer = max(0.0, self.stealth_timer - dt)

        # Reptile Corrosive Acid DoT!
        if self.poison_timer > 0.0:
            self.poison_timer = max(0.0, self.poison_timer - dt)
            if self.hp > 1.5:
                self.hp = max(1.0, self.hp - 3.6 * dt)
            if fx.rng.random() < 0.25:
                fx.spawn_burst(self.x, self.y + 1.1, 0.0, (0.2, 1.0, 0.25), count=1, speed=1.8, gravity=4.0, size=0.06)

        # Ermac Telekinetic Levitation -> Violent Slam onto Bridge!
        if self.tk_lift_timer > 0.0:
            self.tk_lift_timer -= dt
            self.y = min(2.15, self.y + 8.5 * dt)
            self.vx = 0.0
            if fx.rng.random() < 0.55:
                fx.spawn_burst(self.x, self.y + 0.9, 0.0, (0.30, 1.0, 0.55), count=2, speed=2.4, gravity=0.0, size=0.07)
            if self.tk_lift_timer <= 0.0:
                self.vy = -18.5
                self.hp = max(0.0, self.hp - 15.0)
                self.state = "KNOCKDOWN" if self.hp > 0.0 else "KO"
                self.state_time = 0.0
                self.knockdown_ground_time = 0.0
                self.has_hit_floor = True
                self.juggle_count = 3
                sfx_out.append("hit_heavy")
                fx.spawn_burst(self.x, 0.2, 0.0, (0.95, 0.18, 0.30), count=24, speed=6.5)
            self._update_joint_matrices()
            self.step_cloth(dt, stage_key)
            return

        if self.freeze_timer > 0.0:
            self.freeze_timer = max(0.0, self.freeze_timer - dt)
            self.vx *= 0.85
            self._update_joint_matrices()
            self.step_cloth(dt, stage_key)
            return

        if self.state == "REELING":
            self._update_joint_matrices()
            self.step_cloth(dt, stage_key)
            return

        # Spawn Elemental Projectile on SPECIAL (`H` key)
        if self.state == "ATTACK" and self.current_move and self.current_move.name == "SPECIAL":
            if (not self.projectile_spawned) and self.state_time >= self.current_move.startup:
                self.projectile_spawned = True
                px = self.x + self.facing * 0.78
                py = self.y + 1.18
                fx.projectiles.append(Projectile(self.player_id, px, py, self.facing, self.proj_kind))
                _, outer_c, _ = PROJ_COLORS[self.proj_kind]
                fx.spawn_burst(px, py, 0.0, outer_c, count=12, speed=3.5, gravity=2.0)
                snd_map = {"fire": "fireball", "ice": "iceball", "acid": "acid", "soul": "telekinesis", "lightning": "thunderbolt"}
                sfx_out.append(snd_map.get(self.proj_kind, "fireball"))

        # Spawn Graphical L1 / [Q] Elemental Arcane Anomaly on ARCANE!
        if self.state == "ATTACK" and self.current_move and self.current_move.name == "ARCANE":
            if (not self.signature_triggered) and self.state_time >= self.current_move.startup:
                self.signature_triggered = True
                fx.arcane_zones.append(ArcaneAnomaly(self, opponent))
                fx.spawn_shockwave(self.x, 0.03, 0.0, self.rim_color, max_scale=1.35, duration=0.26, ground=True)

        # Trigger Archetype Signature Power on SIGNATURE (`E` / `R1`)!
        if self.state == "ATTACK" and self.current_move and self.current_move.name == "SIGNATURE":
            if self.archetype == "subzero" and fx.rng.random() < 0.72:
                fx.spawn_burst(self.x, 0.08, 0.0, (0.35, 0.94, 1.0), count=3, speed=2.6, gravity=4.0, size=0.07)
                if fx.rng.random() < 0.28:
                    fx.spawn_decal(self.x, 0.0, (0.35, 0.85, 1.0), emissive=(0.06, 0.26, 0.38), radius=0.30, alpha=0.45)
            elif self.archetype == "raiden" and fx.rng.random() < 0.85:
                fx.spawn_burst(self.x, 1.05, 0.0, (0.45, 0.92, 1.0), count=4, speed=3.8, gravity=0.0, size=0.075)

            if (not self.signature_triggered) and self.state_time >= self.current_move.startup:
                self.signature_triggered = True
                if self.archetype == "scorpion":
                    fx.spears.append(HarpoonSpear(self, opponent))
                    sfx_out.append("spear_throw")
                    sfx_out.append("get_over_here")
                    callout_out.append("GET OVER HERE!")
                elif self.archetype == "raiden":
                    callout_out.append("ELECTRIC FLY!")
                    fx.spawn_shockwave(self.x + self.facing * 0.4, 1.05, 0.0, (0.38, 0.90, 1.0), max_scale=1.35, duration=0.22)
                elif self.archetype == "ermac":
                    sfx_out.append("telekinesis")
                    if abs(opponent.x - self.x) < 5.2 and not opponent.is_invulnerable:
                        if opponent.blocking:
                            opponent.block_recoil_timer = 0.20
                            sfx_out.append("block")
                            fx.spawn_burst(opponent.x, 1.1, 0.0, (0.5, 1.0, 0.7), count=14)
                            fx.spawn_shockwave(opponent.x, 1.1, 0.06, (0.4, 1.0, 0.65), max_scale=0.95)
                        else:
                            opponent.tk_lift_timer = 0.42
                            opponent.bounced_on_deck = False
                            opponent.freeze_timer = 0.0
                            opponent.current_move = None
                            fx.spawn_shockwave(opponent.x, 0.03, 0.0, (0.35, 1.0, 0.55), max_scale=1.35, ground=True)
                            callout_out.append("TELEKINETIC SLAM!")

        # Complete Attack / Fast Hit-Confirm Combo Cancel Chain!
        if self.state == "ATTACK" and self.current_move is not None:
            mv = self.current_move
            is_slide = (mv.name == "SIGNATURE" and self.archetype in ("subzero", "reptile", "raiden"))
            if self.on_ground and not is_slide:
                damp = 3.0 if self.state_time <= (mv.startup + mv.active * 0.65) else 11.5
                self.vx *= max(0.0, 1.0 - damp * dt)
            elif is_slide and self.state_time > mv.startup + mv.active:
                self.vx *= max(0.0, 1.0 - 12.0 * dt)

            next_mv = self.queued_next_move or ("COMBO_PUNCH" if (self.combo_queued and mv.name == "PUNCH") else None)
            is_special_cancel = next_mv in ("SPECIAL", "SIGNATURE", "ARCANE", "XRAY")
            if mv.name == "COMBO_FINISHER" or is_special_cancel:
                cancel_ready = (next_mv is not None and self.move_has_hit and self.state_time >= mv.startup + mv.active * 0.55)
            else:
                cancel_ready = (
                    next_mv is not None
                    and (
                        (self.move_has_hit and self.state_time >= mv.startup + mv.active * 0.52)
                        or (self.state_time >= mv.total_time * 0.78)
                    )
                )
            if cancel_ready:
                self._start_move(next_mv, sfx_out, is_chain=True)
            elif self.state_time >= mv.total_time:
                self.current_move = None
                self.chain_depth = 0
                self.state = "IDLE" if self.on_ground else "JUMP"
                self.state_time = 0.0

        elif self.state == "HIT_STUN":
            self.vx *= max(0.0, 1.0 - 6.5 * dt)
            if self.state_time >= getattr(self, "_stun_duration", 0.3) and self.on_ground:
                self.state = "IDLE"
                self.state_time = 0.0

        elif self.state == "KNOCKDOWN":
            self.vx *= max(0.0, 1.0 - 5.5 * dt)
            if self.on_ground:
                self.has_hit_floor = True
                self.knockdown_ground_time += dt
            # Guaranteed crisp wakeup + invulnerability frames so a fallen fighter can NEVER be locked down!
            if (self.on_ground and self.knockdown_ground_time >= 0.50) or self.state_time >= 1.25:
                self.y = PitArena.GROUND_Y
                self.vy = 0.0
                self.vx = 0.0
                self.state = "IDLE"
                self.state_time = 0.0
                self.knockdown_ground_time = 0.0
                self.has_hit_floor = False
                self.juggle_count = 0
                self.wakeup_invuln_timer = 0.42

        # Gravity, Ground-Slam Bounce & Stage-Specific Hazard Fatalities!
        if self.pit_falling:
            self.vy -= 25.0 * dt
            self.y += self.vy * dt
            self.x += self.vx * dt
            land_y = PitArena.PIT_FLOOR_Y + (0.25 if stage_key == "dead_pool" else 0.95)
            if self.y <= land_y:
                self.y = land_y
                if abs(self.vy) > 2.0:
                    if stage_key == "dead_pool":
                        sfx_out.append("acid")
                        self.poison_timer = 4.0
                        fx.spawn_burst(self.x, self.y + 0.35, 0.0, (0.25, 1.0, 0.30), count=44, speed=8.5, gravity=16.0)
                        fx.spawn_shockwave(self.x, self.y + 0.08, 0.0, (0.30, 1.0, 0.35), max_scale=2.4, duration=0.40, ground=True)
                    elif stage_key == "frost_shrine":
                        sfx_out.append("iceball")
                        self.freeze_timer = 3.5
                        fx.spawn_burst(self.x, self.y + 0.35, 0.0, (0.38, 0.94, 1.0), count=40, speed=8.0, gravity=15.0)
                        fx.spawn_shockwave(self.x, self.y + 0.08, 0.0, (0.35, 0.92, 1.0), max_scale=2.1, duration=0.35, ground=True)
                    elif stage_key == "sky_temple":
                        sfx_out.append("thunderbolt")
                        fx.spawn_burst(self.x, self.y + 0.4, 0.0, (0.45, 0.92, 1.0), count=48, speed=9.2, gravity=10.0)
                        fx.spawn_shockwave(self.x, self.y + 0.08, 0.0, (0.48, 0.90, 1.0), max_scale=2.6, duration=0.42, ground=True)
                        fx.spawn_impact_light(self.x, self.y + 1.2, (0.45, 0.90, 1.0), intensity=5.5, duration=0.45)
                    else:
                        sfx_out.append("hit_heavy")
                        fx.spawn_burst(self.x, self.y + 0.3, 0.0, (0.85, 0.04, 0.06), count=36, speed=7.5, kind="blood")
                        fx.spawn_shockwave(self.x, self.y + 0.05, 0.0, (0.95, 0.12, 0.12), max_scale=1.8, ground=True)
                self.vy = 0.0
                self.vx = 0.0
        else:
            if not self.on_ground or self.vy > 0.0:
                self.vy -= 24.5 * dt
                self.y += self.vy * dt
                if self.y <= PitArena.GROUND_Y:
                    impact_vy = self.vy
                    self.y = PitArena.GROUND_Y
                    # Heavy knockdown / telekinetic slam bounces once off the stone bridge (immediately floor-protected)!
                    if self.state in ("KNOCKDOWN", "KO"):
                        self.has_hit_floor = True
                    if self.state in ("KNOCKDOWN", "KO") and impact_vy < -6.5 and not self.bounced_on_deck:
                        self.bounced_on_deck = True
                        self.vy = abs(impact_vy) * 0.34
                        self.hit_jolt_timer = 0.10
                        sfx_out.append("hit_light")
                        fx.spawn_shockwave(self.x, 0.018, 0.0, (0.72, 0.68, 0.62), max_scale=1.45, duration=0.28, ground=True)
                        fx.spawn_burst(self.x, 0.06, 0.0, (0.65, 0.62, 0.58), count=14, speed=3.8, gravity=9.0, size=0.065)
                    else:
                        self.vy = 0.0
                        if impact_vy < -7.5:
                            fx.spawn_shockwave(self.x, 0.015, 0.0, (0.55, 0.56, 0.64), max_scale=0.85, duration=0.20, ground=True)
                        if self.state == "JUMP" or (
                            self.state == "ATTACK" and self.current_move and self.current_move.name in ("PUNCH", "KICK")
                        ):
                            self.current_move = None
                            self.state = "IDLE"
                            self.state_time = 0.0
                            self.vx = 0.0

            self.x += self.vx * dt
            self.x = max(PitArena.STAGE_LEFT, min(PitArena.STAGE_RIGHT, self.x))

        if self.on_ground and self.state in ("IDLE", "WALK_FWD", "WALK_BACK", "CROUCH", "BLOCK"):
            if abs(opponent.x - self.x) > 0.08:
                self.facing = 1 if opponent.x > self.x else -1

        self._update_joint_matrices()
        self.step_cloth(dt, stage_key)

        # Ambient Thunder-God hand sparks on Raiden!
        if self.archetype == "raiden" and self.hp > 0.0 and fx.rng.random() < 0.18:
            fp = self.limb_world_pos["lead_fist" if fx.rng.random() < 0.5 else "rear_fist"]
            fx.particles.append({
                "x": float(fp.x) + float(fx.rng.uniform(-0.05, 0.05)),
                "y": float(fp.y) + float(fx.rng.uniform(-0.05, 0.05)),
                "z": float(fp.z) + float(fx.rng.uniform(-0.05, 0.05)),
                "vx": float(fx.rng.uniform(-1.2, 1.2)),
                "vy": float(fx.rng.uniform(0.4, 1.8)),
                "vz": float(fx.rng.uniform(-0.8, 0.8)),
                "color": (0.55, 0.95, 1.25),
                "life": 0.14, "max_life": 0.14, "gravity": 0.0, "size": 0.042,
                "kind": "spark",
            })

        # Record 3D limb swing motion-trail ribbon during active attack arcs!
        if self.state == "ATTACK" and self.current_move is not None:
            mv = self.current_move
            if mv.limb != "none" and not (mv.name == "SIGNATURE" and self.archetype in ("scorpion", "ermac")):
                if mv.startup * 0.45 <= self.state_time <= mv.startup + mv.active + 0.04:
                    limb_pairs = {
                        "lead_fist": ("lead_elbow", "lead_fist"),
                        "rear_fist": ("rear_elbow", "rear_fist"),
                        "lead_foot": ("lead_knee", "lead_foot"),
                        "rear_foot": ("rear_knee", "rear_foot"),
                    }
                    b_key, t_key = limb_pairs.get(mv.limb, ("rear_elbow", "rear_fist"))
                    fx.record_trail_sample(
                        self.player_id,
                        self.limb_world_pos[b_key],
                        self.limb_world_pos[t_key],
                        self.rim_color,
                    )

        # Subtle cold-air frost breath vapor exhaled on Lin Kuei Frost Shrine!
        if stage_key == "frost_shrine" and self.hp > 0.0 and math.sin(self.anim_clock * 3.6) > 0.86:
            if fx.rng.random() < 0.22:
                hp_pos = self.limb_world_pos["head"]
                fx.particles.append({
                    "x": float(hp_pos.x) + self.facing * 0.17,
                    "y": float(hp_pos.y) - 0.05,
                    "z": float(hp_pos.z) + float(fx.rng.uniform(-0.02, 0.02)),
                    "vx": self.facing * float(fx.rng.uniform(0.35, 0.75)) + 0.35,
                    "vy": float(fx.rng.uniform(0.18, 0.45)),
                    "vz": float(fx.rng.uniform(-0.08, 0.08)),
                    "color": (0.55, 0.68, 0.82),
                    "life": 0.32, "max_life": 0.32, "gravity": -0.35, "size": 0.048,
                    "kind": "spark",
                })

    # ------------------------------------------------------------------
    # 3-Phase Kinetic Martial-Arts Pose Solver (Anticipation -> Snap -> Follow-Through)
    # ------------------------------------------------------------------
    @staticmethod
    def _strike_curve(st: float, mv: MoveSpec) -> tuple[float, float]:
        """Returns (ext, windup) for snappy martial-arts chambering, overshoot & weighted recovery."""
        if st < mv.startup:
            u = st / max(mv.startup, 0.001)
            if u < 0.38:
                # Anticipation coil / chambering!
                w = math.sin((u / 0.38) * math.pi * 0.5)
                return -0.20 * w, w
            # Explosive snap acceleration into impact with slight overshoot!
            s = (u - 0.38) / 0.62
            snap = 1.0 - (1.0 - s) ** 2.8
            return -0.20 * (1.0 - snap) + 1.07 * snap, 1.0 - snap
        if st <= mv.startup + mv.active:
            a = (st - mv.startup) / max(mv.active, 0.001)
            return 1.07 - 0.07 * a, 0.0
        rec_t = min(1.0, (st - mv.startup - mv.active) / max(mv.recovery, 0.001))
        # Fast initial recoil, smooth damped return to fighting guard
        settle = (1.0 - rec_t) ** 1.75
        return settle, 0.0

    def _compute_pose(self) -> dict:
        t = self.anim_clock
        st = self.state_time

        pose = {
            "pelvis_y": 0.90, "pelvis_lean": 5.0, "body_yaw": 24.0,
            "torso_pitch": 7.0, "torso_yaw": -12.0,
            "head_pitch": -4.0, "head_yaw": -14.0,
            "l_sh_pitch": 44.0, "l_sh_roll": 14.0, "l_elb": 82.0,
            "r_sh_pitch": 26.0, "r_sh_roll": -16.0, "r_elb": 102.0,
            "l_hip": 18.0, "l_knee": -22.0,
            "r_hip": -20.0, "r_knee": -18.0,
        }

        if self.tk_lift_timer > 0.0:
            w = math.sin(t * 22.0)
            pose.update({
                "torso_pitch": -24.0, "head_pitch": -22.0,
                "l_sh_pitch": 130.0 + 22 * w, "r_sh_pitch": 130.0 - 22 * w,
                "l_hip": 28.0 * w, "r_hip": -28.0 * w, "l_knee": -42.0, "r_knee": -38.0,
            })
            return pose

        if self.state == "REELING":
            yank = math.sin(t * 18.0) * 6.0
            pose.update({
                "pelvis_y": 0.86, "torso_pitch": 34.0 + yank, "head_pitch": -18.0,
                "l_sh_pitch": -28.0, "r_sh_pitch": -24.0, "l_elb": 38.0, "r_elb": 42.0,
                "l_hip": -14.0, "r_hip": 12.0,
            })
            return pose

        if self.state == "IDLE":
            # Authentic rhythmic martial-arts footwork bounce + weight transfer + weaving guard
            bob = math.sin(t * 5.2)
            sway = math.cos(t * 2.6)
            pose["pelvis_y"] += 0.030 * bob
            pose["pelvis_lean"] += 2.5 * sway
            pose["torso_yaw"] += 4.0 * sway
            pose["l_hip"] += 4.5 * sway
            pose["r_hip"] -= 4.5 * sway
            pose["l_knee"] -= 5.0 * max(0.0, -bob)
            pose["r_knee"] -= 5.0 * max(0.0, -bob)
            pose["l_sh_pitch"] += 6.5 * bob
            pose["r_sh_pitch"] -= 5.0 * bob
            pose["l_elb"] += 5.0 * sway

        elif self.state in ("WALK_FWD", "WALK_BACK"):
            d = 1.0 if self.state == "WALK_FWD" else -1.0
            cyc = math.sin(t * 11.0 * d)
            pose["pelvis_y"] = 0.87 + 0.035 * abs(cyc)
            pose["pelvis_lean"] = 8.0 * d
            pose["torso_pitch"] = 11.0 * d
            pose["torso_yaw"] = -12.0 - 10.0 * cyc
            pose["l_hip"] = 32.0 * cyc
            pose["r_hip"] = -32.0 * cyc
            pose["l_knee"] = -20.0 - 24.0 * max(0.0, -cyc)
            pose["r_knee"] = -20.0 - 24.0 * max(0.0, cyc)
            pose["l_sh_pitch"] = 42.0 - 18.0 * cyc
            pose["r_sh_pitch"] = 30.0 + 18.0 * cyc

        elif self.state == "CROUCH":
            pose.update({
                "pelvis_y": 0.54, "torso_pitch": 20.0, "body_yaw": 18.0,
                "l_hip": 62.0, "l_knee": -96.0, "r_hip": 45.0, "r_knee": -92.0,
                "l_sh_pitch": 52.0, "l_elb": 96.0, "r_sh_pitch": 38.0, "r_elb": 106.0,
            })

        elif self.state == "BLOCK":
            rec = self.block_recoil_timer / 0.20 if self.block_recoil_timer > 0.0 else 0.0
            if self.crouching:
                pose.update({"pelvis_y": 0.54 - 0.04 * rec, "l_hip": 58.0, "l_knee": -92.0, "r_hip": 42.0, "r_knee": -88.0})
            else:
                pose["pelvis_y"] = 0.86 - 0.05 * rec
                pose["l_knee"] = -28.0 - 12.0 * rec
                pose["r_knee"] = -24.0 - 10.0 * rec
            pose.update({
                "body_yaw": 10.0, "torso_pitch": 10.0 - 18.0 * rec, "head_pitch": 8.0 - 12.0 * rec,
                "l_sh_pitch": 76.0 + 10.0 * rec, "l_sh_roll": -22.0, "l_elb": 108.0 + 10.0 * rec,
                "r_sh_pitch": 72.0 + 10.0 * rec, "r_sh_roll": 22.0, "r_elb": 108.0 + 10.0 * rec,
            })

        elif self.state == "JUMP":
            air_tilt = max(-14.0, min(18.0, -self.vy * 1.4))
            pose.update({
                "pelvis_y": 0.92, "torso_pitch": 14.0 + air_tilt * 0.5,
                "l_hip": 54.0, "l_knee": -76.0, "r_hip": 28.0, "r_knee": -58.0,
                "l_sh_pitch": 64.0, "r_sh_pitch": 42.0, "l_elb": 88.0, "r_elb": 95.0,
            })

        elif self.state == "ATTACK" and self.current_move is not None:
            mv = self.current_move
            ext, wind = self._strike_curve(st, mv)
            ext_pos = max(0.0, ext)

            if mv.name == "PUNCH":
                # Full-Extension Snap Lead Jab with Shoulder Drive & Tight Chin Guard!
                pose["pelvis_y"] = 0.88 - 0.04 * ext_pos
                pose["pelvis_lean"] = 6.0 + 13.0 * ext
                pose["body_yaw"] = 24.0 - 36.0 * ext
                pose["torso_yaw"] = -12.0 + 30.0 * ext
                pose["torso_pitch"] = 7.0 + 13.0 * ext_pos
                pose["l_sh_pitch"] = 44.0 + 52.0 * ext
                pose["l_sh_roll"] = 14.0 * (1.0 - ext_pos)
                pose["l_elb"] = 82.0 * (1.0 - 0.96 * ext_pos) + 18.0 * wind
                pose["r_sh_pitch"] = 34.0 - 12.0 * ext_pos
                pose["r_elb"] = 118.0
                pose["l_hip"] = 18.0 + 18.0 * ext_pos
                pose["l_knee"] = -22.0 - 16.0 * ext_pos

            elif mv.name == "COMBO_PUNCH":
                # Deep Hip-Torque Rear Cross Power Straight (full reach into opponent's chest/jaw!)
                pose["pelvis_y"] = 0.85 - 0.05 * ext_pos
                pose["pelvis_lean"] = 6.0 + 18.0 * ext
                pose["body_yaw"] = 24.0 + 42.0 * ext
                pose["torso_yaw"] = -12.0 - 28.0 * ext
                pose["torso_pitch"] = 8.0 + 18.0 * ext_pos
                pose["r_sh_pitch"] = 26.0 + 72.0 * ext
                pose["r_sh_roll"] = -16.0 * (1.0 - ext_pos)
                pose["r_elb"] = 102.0 * (1.0 - 0.96 * ext_pos) + 16.0 * wind
                pose["l_sh_pitch"] = 44.0 - 38.0 * ext_pos
                pose["l_elb"] = 114.0
                pose["l_hip"] = 34.0 * ext_pos + 14.0
                pose["l_knee"] = -38.0
                pose["r_hip"] = -20.0 - 20.0 * ext_pos

            elif mv.name == "COMBO_FINISHER":
                # 3rd-Hit Spinning Martial-Arts Tornado Hook Kick Launcher!
                spin_u = min(1.0, st / max(mv.startup + mv.active, 0.001))
                pose["pelvis_y"] = 0.96 + 0.14 * math.sin(spin_u * math.pi)
                pose["pelvis_lean"] = -32.0 * ext_pos
                pose["torso_pitch"] = -22.0 * ext_pos
                pose["body_yaw"] = 24.0 + 360.0 * (spin_u ** 0.85)
                pose["r_hip"] = -18.0 + 68.0 * wind + 130.0 * ext_pos
                pose["r_knee"] = -88.0 * wind - 10.0 * (1.0 - 0.94 * ext_pos)
                pose["l_hip"] = 22.0 - 16.0 * ext_pos
                pose["l_knee"] = -32.0
                pose["l_sh_pitch"] = 68.0; pose["l_elb"] = 88.0
                pose["r_sh_pitch"] = -24.0 * ext_pos; pose["r_elb"] = 72.0

            elif mv.name == "KICK":
                # Chambered High Roundhouse / Side Kick with full hip extension & counter-balance!
                pose["pelvis_y"] = 0.91 + 0.05 * ext_pos
                pose["pelvis_lean"] = -30.0 * ext_pos + 8.0 * wind
                pose["torso_pitch"] = -20.0 * ext_pos
                pose["body_yaw"] = 24.0 + 36.0 * ext
                pose["r_hip"] = -20.0 + 75.0 * wind + 126.0 * ext_pos
                pose["r_knee"] = -95.0 * wind - 12.0 * (1.0 - 0.95 * ext_pos)
                pose["l_hip"] = 10.0 - 14.0 * ext_pos
                pose["l_knee"] = -18.0
                pose["l_sh_pitch"] = 62.0; pose["l_elb"] = 96.0
                pose["r_sh_pitch"] = 18.0 - 32.0 * ext_pos; pose["r_elb"] = 76.0

            elif mv.name == "UPPERCUT":
                # Deep Crouch Coil -> Explosive Skyward Dragon Uppercut (chest & glowing eyes face camera!)
                pose["pelvis_y"] = 0.78 - 0.18 * wind + 0.25 * ext_pos
                pose["pelvis_lean"] = 14.0 * wind - 10.0 * ext_pos
                pose["torso_pitch"] = 28.0 * wind - 26.0 * ext_pos
                pose["body_yaw"] = 24.0 + 38.0 * ext
                pose["torso_yaw"] = -12.0 - 22.0 * ext
                pose["r_sh_pitch"] = -22.0 * (1.0 + wind) + 178.0 * ext_pos
                pose["r_elb"] = 108.0 * (1.0 - 0.72 * ext_pos)
                pose["l_sh_pitch"] = 36.0 - 38.0 * ext_pos; pose["l_elb"] = 98.0
                pose["l_knee"] = -22.0 - 42.0 * wind + 14.0 * ext_pos
                pose["r_knee"] = -18.0 - 38.0 * wind + 10.0 * ext_pos

            elif mv.name == "SWEEP":
                pose["pelvis_y"] = 0.46
                pose["torso_pitch"] = 28.0 * ext_pos
                pose["body_yaw"] = 24.0 + 36.0 * ext
                pose["l_hip"] = 66.0; pose["l_knee"] = -102.0
                pose["r_hip"] = -14.0 + 104.0 * ext; pose["r_knee"] = -6.0
                pose["l_sh_pitch"] = -28.0 * ext_pos; pose["r_sh_pitch"] = 48.0

            elif mv.name == "SPECIAL":
                pose["pelvis_y"] = 0.85
                pose["body_yaw"] = 24.0 * (1.0 - ext_pos)
                pose["torso_pitch"] = -14.0 * wind + 18.0 * ext_pos
                pose["l_sh_pitch"] = 44.0 - 30.0 * wind + 48.0 * ext_pos
                pose["r_sh_pitch"] = 26.0 - 25.0 * wind + 66.0 * ext_pos
                pose["l_elb"] = 92.0 * (1.0 - 0.84 * ext_pos)
                pose["r_elb"] = 104.0 * (1.0 - 0.86 * ext_pos)
                pose["l_hip"] = 26.0; pose["l_knee"] = -32.0

            elif mv.name == "SIGNATURE":
                if self.archetype == "subzero":
                    pose["pelvis_y"] = 0.34
                    pose["pelvis_lean"] = -44.0 * ext_pos
                    pose["l_hip"] = 84.0 * ext_pos; pose["l_knee"] = -6.0
                    pose["r_hip"] = 46.0; pose["r_knee"] = -98.0
                    pose["l_sh_pitch"] = -20.0; pose["r_sh_pitch"] = 58.0
                elif self.archetype == "scorpion":
                    pose["pelvis_y"] = 0.85
                    pose["body_yaw"] = -16.0 * ext
                    pose["torso_yaw"] = 22.0 * ext
                    pose["r_sh_pitch"] = -20.0 * wind + 94.0 * ext_pos
                    pose["r_elb"] = 10.0 + 65.0 * wind
                    pose["l_sh_pitch"] = 28.0 - 42.0 * ext_pos
                elif self.archetype == "ermac":
                    pose["pelvis_y"] = 0.94 + 0.04 * ext_pos
                    pose["torso_pitch"] = -12.0 * ext_pos
                    pose["r_sh_pitch"] = 136.0 * ext_pos; pose["r_elb"] = 24.0
                    pose["l_sh_pitch"] = 132.0 * ext_pos; pose["l_elb"] = 24.0
                elif self.archetype == "raiden":
                    # Iconic Horizontal "ELECTRIC FLY!" Torpedo Superfly Pose!
                    pose["pelvis_y"] = 1.05
                    pose["pelvis_lean"] = 78.0 * ext_pos
                    pose["torso_pitch"] = 12.0 * ext_pos
                    pose["head_pitch"] = -52.0 * ext_pos
                    pose["l_sh_pitch"] = 172.0 * ext_pos; pose["l_elb"] = 8.0
                    pose["r_sh_pitch"] = 172.0 * ext_pos; pose["r_elb"] = 8.0
                    pose["l_hip"] = -14.0 * ext_pos; pose["r_hip"] = -18.0 * ext_pos
                    pose["l_knee"] = -6.0; pose["r_knee"] = -6.0
                else:
                    pose["pelvis_y"] = 0.64
                    pose["torso_pitch"] = 28.0 * ext_pos
                    pose["l_hip"] = 76.0 * ext_pos; pose["l_knee"] = -10.0

            elif mv.name == "ARCANE":
                # Heroic Skyward / Ground-Channelling Arcane Invocation Pose!
                pose["pelvis_y"] = 0.84 - 0.08 * wind + 0.10 * ext_pos
                pose["body_yaw"] = 24.0 * (1.0 - 0.65 * ext_pos)
                pose["torso_pitch"] = 18.0 * wind - 22.0 * ext_pos
                pose["head_pitch"] = 12.0 * wind - 26.0 * ext_pos
                pose["l_sh_pitch"] = 22.0 * wind + 154.0 * ext_pos
                pose["r_sh_pitch"] = 18.0 * wind + 158.0 * ext_pos
                pose["l_sh_roll"] = 24.0 * ext_pos
                pose["r_sh_roll"] = -24.0 * ext_pos
                pose["l_elb"] = 96.0 * (1.0 - 0.78 * ext_pos)
                pose["r_elb"] = 96.0 * (1.0 - 0.78 * ext_pos)
                pose["l_knee"] = -28.0; pose["r_knee"] = -24.0

            elif mv.name == "XRAY":
                # Crushing Bone-Breaker Lunging Haymaker (chest open toward camera!)
                pose["pelvis_y"] = 0.83 - 0.05 * wind
                pose["pelvis_lean"] = -12.0 * wind + 18.0 * ext_pos
                pose["torso_pitch"] = -16.0 * wind + 22.0 * ext_pos
                pose["body_yaw"] = 24.0 - 16.0 * wind + 40.0 * ext_pos
                pose["torso_yaw"] = -12.0 - 24.0 * ext_pos
                pose["r_sh_pitch"] = -28.0 * wind + 98.0 * ext_pos
                pose["r_elb"] = 102.0 * (1.0 - 0.88 * ext_pos)
                pose["l_sh_pitch"] = 34.0 - 48.0 * ext_pos
                pose["l_hip"] = 34.0 * ext_pos + 16.0; pose["l_knee"] = -38.0

        elif self.state == "HIT_STUN":
            dur = getattr(self, "_stun_duration", 0.3)
            if dur > 0.7:
                wob = math.sin(t * 9.0)
                pose["torso_pitch"] = 18.0 + 11.0 * wob
                pose["head_pitch"] = 20.0
                pose["l_sh_pitch"] = 10.0 + 12.0 * wob
                pose["r_sh_pitch"] = 10.0 - 12.0 * wob
            else:
                recoil = max(0.0, 1.0 - st / max(dur, 0.1)) ** 0.75
                if self.hit_zone == "high":
                    # Violent 3D head-snap & directional upper-spine whiplash!
                    pose["pelvis_lean"] = -14.0 * recoil
                    pose["torso_pitch"] = -34.0 * recoil
                    pose["torso_yaw"] = 28.0 * recoil * self.hit_twist
                    pose["head_yaw"] = 22.0 * recoil * self.hit_twist
                    pose["head_pitch"] = -40.0 * recoil
                    pose["l_sh_pitch"] = 72.0 * recoil + 18.0
                    pose["r_sh_pitch"] = 62.0 * recoil + 14.0
                    pose["l_elb"] = 46.0; pose["r_elb"] = 50.0
                elif self.hit_zone == "low":
                    # Buckled knees from low sweep / shin kick
                    pose["pelvis_y"] = 0.90 - 0.14 * recoil
                    pose["pelvis_lean"] = 18.0 * recoil
                    pose["torso_pitch"] = 24.0 * recoil
                    pose["l_knee"] = -22.0 - 38.0 * recoil
                    pose["r_knee"] = -18.0 - 32.0 * recoil
                else:
                    # Gut-punch fold! Doubles over clutching midsection
                    pose["pelvis_y"] = 0.90 - 0.10 * recoil
                    pose["torso_pitch"] = 34.0 * recoil
                    pose["head_pitch"] = 22.0 * recoil
                    pose["l_sh_pitch"] = 34.0 - 14.0 * recoil
                    pose["r_sh_pitch"] = 26.0 - 10.0 * recoil
                    pose["l_elb"] = 112.0; pose["r_elb"] = 114.0
                    pose["l_knee"] = -22.0 - 18.0 * recoil

        elif self.state == "DIZZY":
            wob = math.sin(t * 5.0)
            pose.update({
                "pelvis_y": 0.84, "torso_pitch": 16.0 + 11.0 * wob,
                "body_yaw": 20.0 + 20.0 * math.cos(t * 4.0), "head_pitch": 20.0,
                "l_sh_pitch": 10.0 + 16.0 * wob, "r_sh_pitch": 10.0 - 16.0 * wob,
            })

        elif self.state in ("KNOCKDOWN", "KO"):
            if not self.on_ground:
                # Airborne launch arc: arched back & flailing limbs!
                pose.update({
                    "pelvis_y": 0.72,
                    "pelvis_lean": -58.0,
                    "torso_pitch": -24.0,
                    "head_pitch": -22.0,
                    "l_sh_pitch": 95.0, "r_sh_pitch": 78.0,
                    "l_elb": 38.0, "r_elb": 44.0,
                    "l_hip": 32.0, "r_hip": -14.0,
                    "l_knee": -45.0, "r_knee": -28.0,
                })
            else:
                fall = min(1.0, st / 0.20)
                if self.state == "KNOCKDOWN" and self.knockdown_ground_time > 0.30:
                    rise = min(1.0, (self.knockdown_ground_time - 0.30) / 0.24)
                    fall = max(0.12, 1.0 - rise * 0.88)
                pose.update({
                    "pelvis_y": 0.90 * (1.0 - fall) + 0.18 * fall,
                    "pelvis_lean": -86.0 * fall,
                    "l_sh_pitch": -25.0 * fall, "r_sh_pitch": -15.0 * fall,
                    "l_hip": 12.0 * (1.0 - fall), "r_hip": -8.0 * (1.0 - fall),
                    "l_knee": -12.0 - 26.0 * (1.0 - fall), "r_knee": -10.0 - 20.0 * (1.0 - fall),
                })

        elif self.state == "VICTORY":
            pose.update({
                "body_yaw": 68.0, "torso_pitch": -10.0,
                "r_sh_pitch": 162.0, "r_elb": 16.0,
                "l_sh_pitch": 28.0, "l_elb": 88.0,
            })

        return pose

    def _update_joint_matrices(self):
        p = self._compute_pose()
        self._last_pose = p
        base_yaw = 0.0 if self.facing > 0 else 180.0
        yaw_rad = math.radians(base_yaw - self.facing * p["body_yaw"])

        # Hit-stop micro-shudder gives heavy impacts bone-rattling physical crunch!
        jolt_x = 0.0
        if self.hit_jolt_timer > 0.0:
            jolt_x = math.sin(self.hit_jolt_phase) * 0.048 * min(1.0, self.hit_jolt_timer * 10.0)

        m_root = glm.translate(glm.mat4(1.0), glm.vec3(self.x + jolt_x, self.y + p["pelvis_y"], self.z))
        m_root = glm.rotate(m_root, yaw_rad, glm.vec3(0.0, 1.0, 0.0))
        m_pelvis = glm.rotate(m_root, math.radians(p["pelvis_lean"]), glm.vec3(0.0, 0.0, 1.0))

        m_torso = glm.translate(m_pelvis, glm.vec3(0.0, 0.10, 0.0))
        m_torso = glm.rotate(m_torso, math.radians(-p["torso_pitch"]), glm.vec3(0.0, 0.0, 1.0))
        m_torso = glm.rotate(m_torso, math.radians(p["torso_yaw"]), glm.vec3(0.0, 1.0, 0.0))

        m_head = glm.translate(m_torso, glm.vec3(0.0, 0.56, 0.0))
        m_head = glm.rotate(m_head, math.radians(-p["head_pitch"]), glm.vec3(0.0, 0.0, 1.0))
        m_head = glm.rotate(m_head, math.radians(p["head_yaw"]), glm.vec3(0.0, 1.0, 0.0))

        def build_arm(z_off, sh_pitch, sh_roll, elb):
            m_sh = glm.translate(m_torso, glm.vec3(0.0, 0.44, z_off))
            m_ua = glm.rotate(m_sh, math.radians(sh_pitch - 90.0), glm.vec3(0.0, 0.0, 1.0))
            m_ua = glm.rotate(m_ua, math.radians(sh_roll), glm.vec3(1.0, 0.0, 0.0))
            m_el = glm.translate(m_ua, glm.vec3(0.28, 0.0, 0.0))
            m_fa = glm.rotate(m_el, math.radians(elb), glm.vec3(0.0, 0.0, 1.0))
            m_fi = glm.translate(m_fa, glm.vec3(0.26, 0.0, 0.0))
            return m_sh, m_ua, m_fa, m_fi

        l_sh, l_ua, l_fa, l_fi = build_arm(0.265, p["l_sh_pitch"], p["l_sh_roll"], p["l_elb"])
        r_sh, r_ua, r_fa, r_fi = build_arm(-0.265, p["r_sh_pitch"], p["r_sh_roll"], p["r_elb"])

        l_pauldron = glm.rotate(l_sh, math.radians((p["l_sh_pitch"] - 35.0) * 0.35), glm.vec3(0.0, 0.0, 1.0))
        r_pauldron = glm.rotate(r_sh, math.radians((p["r_sh_pitch"] - 35.0) * 0.35), glm.vec3(0.0, 0.0, 1.0))
        breath = 1.0 + 0.014 * math.sin(self.anim_clock * 3.6)
        m_torso_b = glm.scale(m_torso, glm.vec3(breath, 1.0, breath))

        def build_leg(z_off, hip_ang, knee_ang):
            m_hp = glm.translate(m_pelvis, glm.vec3(0.0, -0.06, z_off))
            m_th = glm.rotate(m_hp, math.radians(hip_ang), glm.vec3(0.0, 0.0, 1.0))
            m_kn = glm.translate(m_th, glm.vec3(0.0, -0.40, 0.0))
            m_shn = glm.rotate(m_kn, math.radians(knee_ang), glm.vec3(0.0, 0.0, 1.0))
            m_bt = glm.translate(m_shn, glm.vec3(0.05, -0.40, 0.0))
            return m_th, m_shn, m_bt

        l_th, l_shn, l_bt = build_leg(0.13, p["l_hip"], p["l_knee"])
        r_th, r_shn, r_bt = build_leg(-0.13, p["r_hip"], p["r_knee"])

        self._joints = {
            "pelvis": m_pelvis, "torso": m_torso, "torso_b": m_torso_b, "head": m_head,
            "l_sh": l_sh, "l_pauldron": l_pauldron, "l_ua": l_ua, "l_fa": l_fa, "l_fi": l_fi,
            "r_sh": r_sh, "r_pauldron": r_pauldron, "r_ua": r_ua, "r_fa": r_fa, "r_fi": r_fi,
            "l_th": l_th, "l_shn": l_shn, "l_bt": l_bt,
            "r_th": r_th, "r_shn": r_shn, "r_bt": r_bt,
        }

        origin = glm.vec4(0.0, 0.0, 0.0, 1.0)
        self.limb_world_pos["lead_fist"] = glm.vec3(l_fi * origin)
        self.limb_world_pos["rear_fist"] = glm.vec3(r_fi * origin)
        self.limb_world_pos["lead_elbow"] = glm.vec3(l_fa * origin)
        self.limb_world_pos["rear_elbow"] = glm.vec3(r_fa * origin)
        self.limb_world_pos["lead_foot"] = glm.vec3(l_bt * origin)
        self.limb_world_pos["rear_foot"] = glm.vec3(r_bt * origin)
        self.limb_world_pos["lead_knee"] = glm.vec3(l_shn * origin)
        self.limb_world_pos["rear_knee"] = glm.vec3(r_shn * origin)
        self.limb_world_pos["head"] = glm.vec3(m_head * glm.vec4(0.0, 0.12, 0.0, 1.0))
        self.limb_world_pos["chest"] = glm.vec3(m_torso * glm.vec4(0.0, 0.26, 0.0, 1.0))

    def draw(self, shader, assets: FighterAssets, xray_active: bool = False, reflection_pass: bool = False):
        shader.use()
        J = self._joints
        pose = getattr(self, "_last_pose", None) or self._compute_pose()

        is_reptile = self.archetype == "reptile"
        is_scorpion = self.archetype == "scorpion"
        is_ermac = self.archetype == "ermac"

        mat_textures = {
            "armor": (assets.armor_diff, assets.armor_spec, 0 if reflection_pass else assets.armor_norm, 1.15, 0.0, 0.28),
            "cloth": (assets.cloth_diff, assets.cloth_spec, 0 if reflection_pass else assets.cloth_norm, 0.85, 0.0, 0.02),
            "skin": (
                (assets.reptile_diff, assets.reptile_spec, 0 if reflection_pass else assets.reptile_norm, 1.35, 0.16, 0.14)
                if is_reptile
                else (assets.skin_diff, assets.skin_spec, 0, 0.0, 0.36, 0.02)
            ),
            "metal": (assets.metal_diff, assets.metal_spec, 0, 0.0, 0.0, 0.58),
            "flat": (0, 0, 0, 0.0, 0.0, 0.0),
        }
        gl_state = {"mat": None, "color": None, "spec": None, "shiny": None, "em": None, "alpha": None}

        def set_draw_state(mat_name, color, spec, shiny, em, alpha):
            if gl_state["mat"] != mat_name:
                gl_state["mat"] = mat_name
                d_tex, s_tex, n_tex, n_str, wrap, env_r = mat_textures[mat_name]
                has_tex = d_tex != 0
                has_norm = n_tex != 0
                if has_tex:
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, d_tex)
                    GL.glActiveTexture(GL.GL_TEXTURE1)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, s_tex)
                if has_norm:
                    GL.glActiveTexture(GL.GL_TEXTURE2)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, n_tex)
                shader.set_bool("useTexture", has_tex)
                shader.set_bool("useSpecularMap", has_tex)
                shader.set_bool("useNormalMap", has_norm)
                shader.set_float("normalStrength", n_str if has_norm else 0.0)
                shader.set_float("wrapLighting", wrap)
                shader.set_float("envReflectivity", 0.0 if reflection_pass else env_r)
            if gl_state["color"] != color:
                gl_state["color"] = color
                shader.set_vec3("baseColor", *color)
            if gl_state["spec"] != spec:
                gl_state["spec"] = spec
                shader.set_float("specStrength", spec)
            if gl_state["shiny"] != shiny:
                gl_state["shiny"] = shiny
                shader.set_float("shininess", shiny)
            if gl_state["em"] != em:
                gl_state["em"] = em
                shader.set_vec3("emissiveColor", *em)
            if gl_state["alpha"] != alpha:
                gl_state["alpha"] = alpha
                shader.set_float("alpha", alpha)

        def dyn_part(mesh, parent_m, offset, scale, color, mat="flat", spec=0.55, shiny=28.0, emissive=(0.0, 0.0, 0.0), alpha=1.0, rot_z=0.0):
            m = glm.translate(parent_m, glm.vec3(*offset))
            if rot_z != 0.0:
                m = glm.rotate(m, math.radians(rot_z), glm.vec3(0.0, 0.0, 1.0))
            m = glm.scale(m, glm.vec3(*scale))
            set_draw_state(mat, color, spec, shiny, emissive, alpha)
            shader.set_mat4("model", m)
            mesh.draw()

        status_em = (0.0, 0.0, 0.0)
        if self.burn_timer > 0.0:
            status_em = (0.45, 0.14, 0.0)
        elif self.poison_timer > 0.0:
            status_em = (0.06, 0.38, 0.08)
        elif self.tk_lift_timer > 0.0:
            status_em = (0.12, 0.48, 0.25)

        stealth_on = self.stealth_timer > 0.0
        body_alpha = 0.26 if xray_active else (0.20 if stealth_on else 1.0)
        if xray_active or stealth_on:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

        if self.wakeup_invuln_timer > 0.0:
            pulse_inv = 0.55 + 0.45 * math.sin(self.anim_clock * 32.0)
            shader.set_vec3("rimColor", 0.78, 0.94, 1.0)
            shader.set_float("rimStrength", 0.55 + 0.45 * pulse_inv)
        else:
            shader.set_vec3("rimColor", *self.rim_color)
            shader.set_float("rimStrength", 0.44)

        # Procedural 3D Battle Damage (scratches + blood speculars) & Elemental Surface Coatings!
        dmg_fx = max(0.0, min(1.0, (1.0 - self.hp / self.MAX_HP) * 1.15))
        frost_fx = min(1.0, self.freeze_timer * 1.25)
        burn_fx = min(1.0, self.burn_timer * 1.15)
        raiden_cast = (
            self.archetype == "raiden"
            and self.state == "ATTACK"
            and self.current_move is not None
            and self.current_move.name in ("SPECIAL", "SIGNATURE", "ARCANE")
        )
        shock_fx = 1.0 if (self.shock_timer > 0.0 or raiden_cast) else 0.0
        shader.set_vec4("statusFX", dmg_fx, frost_fx, burn_fx, shock_fx)

        hand_open_flag = int(
            self.state == "ATTACK"
            and self.current_move is not None
            and (self.current_move.name in ("SPECIAL", "ARCANE") or (self.current_move.name == "SIGNATURE" and self.archetype in ("ermac", "raiden")))
        )

        # 1. Draw pre-merged anatomical & armor batches per joint (fast GPU path!)
        for batch in assets.get_compiled_rig(self, hand_open_flag):
            em = status_em if (batch["status_tint"] and status_em != (0.0, 0.0, 0.0)) else batch["emissive"]
            set_draw_state(batch["mat"], batch["color"], batch["spec"], batch["shiny"], em, body_alpha)
            shader.set_mat4("model", J[batch["joint"]])
            batch["mesh"].draw()

        # 2. Secondary-motion cloth (skipped in reflection_pass for extra GPU speed)
        if not reflection_pass:
            t = self.anim_clock
            armor = self.armor_color
            gold_trim = (0.92, 0.72, 0.22) if (is_scorpion or is_ermac) else (0.70, 0.82, 0.94)
            move_drag = max(-18.0, min(18.0, -self.facing * self.vx * 3.2))
            cloth_wave = 6.5 * math.sin(t * 5.8)

            kick_lift = max(0.0, pose["l_hip"], pose["r_hip"]) * 0.42
            front_a1 = 8.0 + kick_lift + max(0.0, -move_drag) * 0.6 + cloth_wave * 0.6
            front_a2 = 10.0 + cloth_wave * 1.15
            m_lf1 = glm.rotate(glm.translate(J["pelvis"], glm.vec3(0.148, 0.01, 0.0)), math.radians(front_a1), glm.vec3(0.0, 0.0, 1.0))
            dyn_part(assets.bevel_box, m_lf1, (0.0, -0.10, 0.0), (0.034, 0.21, 0.175), armor, mat="armor", spec=1.25, shiny=48.0, emissive=status_em, alpha=body_alpha)
            m_lf2 = glm.rotate(glm.translate(m_lf1, glm.vec3(0.0, -0.19, 0.0)), math.radians(front_a2), glm.vec3(0.0, 0.0, 1.0))
            dyn_part(assets.bevel_box, m_lf2, (0.0, -0.095, 0.0), (0.030, 0.19, 0.155), armor, mat="armor", spec=1.25, shiny=48.0, emissive=status_em, alpha=body_alpha)
            dyn_part(assets.bevel_box, m_lf2, (0.004, -0.182, 0.0), (0.036, 0.026, 0.158), gold_trim, mat="metal", spec=1.8, shiny=78.0, alpha=body_alpha)

            back_a1 = -8.0 - abs(move_drag) * 0.5 - cloth_wave * 0.6
            m_lb1 = glm.rotate(glm.translate(J["pelvis"], glm.vec3(-0.145, 0.01, 0.0)), math.radians(back_a1), glm.vec3(0.0, 0.0, 1.0))
            dyn_part(assets.bevel_box, m_lb1, (0.0, -0.15, 0.0), (0.030, 0.30, 0.185), armor, mat="armor", spec=1.2, shiny=46.0, emissive=status_em, alpha=body_alpha)

            # Real-time 3D Verlet Spring-Chain Cloth Streamers (Headbands for Ninjas / Thunder Obi Ribbons for Raiden!)
            rib_col = (0.14, 0.15, 0.20) if self.archetype == "raiden" else armor
            rib_em = (0.04, 0.16, 0.32) if self.archetype == "raiden" else status_em
            set_draw_state("armor", rib_col, 1.15, 42.0, rib_em, body_alpha)
            for rib in self.cloth_ribbons:
                if not rib.initialized:
                    continue
                for ni in range(rib.num_nodes - 1):
                    p_a, p_b = rib.pos[ni], rib.pos[ni + 1]
                    seg_v = p_b - p_a
                    slen = max(0.02, float(glm.length(seg_v)))
                    mid_p = (p_a + p_b) * 0.5
                    ang_xy = math.atan2(float(seg_v.y), float(seg_v.x))
                    taper = 1.0 - 0.28 * (ni / max(rib.num_nodes - 1, 1))
                    m_seg = glm.translate(glm.mat4(1.0), mid_p)
                    m_seg = glm.rotate(m_seg, ang_xy, glm.vec3(0.0, 0.0, 1.0))
                    m_seg = glm.scale(m_seg, glm.vec3(slen * 1.12, 0.036 * taper, 0.024 * taper))
                    shader.set_mat4("model", m_seg)
                    assets.bevel_box.draw()

            if is_ermac:
                pulse = 0.75 + 0.25 * math.sin(t * 6.0)
                dyn_part(
                    assets.sphere, J["torso_b"], (0.182, 0.33, 0.0), (0.028, 0.062, 0.062),
                    (0.35, 1.0, 0.58), spec=2.0, shiny=96.0,
                    emissive=(0.22 * pulse, 0.88 * pulse, 0.40 * pulse), alpha=body_alpha
                )

        # 3. Batched Anatomical X-Ray Skeleton Overlay
        if xray_active:
            GL.glDisable(GL.GL_DEPTH_TEST)
            set_draw_state("flat", (0.95, 0.98, 1.0), 0.6, 32.0, (0.72, 0.92, 1.0), 1.0)
            for jname, xmesh in assets.get_xray_batches():
                shader.set_mat4("model", J[jname])
                xmesh.draw()
            for side in (1.0, -1.0):
                dyn_part(assets.sphere, J["head"], (0.112, 0.148, side * 0.044), (0.032, 0.032, 0.038), (0.05, 0.12, 0.18), emissive=(0.04, 0.15, 0.25))
            GL.glEnable(GL.GL_DEPTH_TEST)

        if xray_active or stealth_on:
            GL.glDisable(GL.GL_BLEND)

        if self.freeze_timer > 0.0:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            dyn_part(
                assets.bevel_box,
                glm.translate(glm.mat4(1.0), glm.vec3(self.x, self.y + 0.92, self.z)),
                (0.0, 0.0, 0.0), (0.92, 1.90, 0.78),
                (0.35, 0.90, 1.0), spec=2.0, shiny=96.0,
                emissive=(0.12, 0.50, 0.75), alpha=0.42
            )
            GL.glDisable(GL.GL_BLEND)

        set_draw_state("flat", (1.0, 1.0, 1.0), 0.55, 28.0, (0.0, 0.0, 0.0), 1.0)
        shader.set_vec4("statusFX", 0.0, 0.0, 0.0, 0.0)
        shader.set_float("envReflectivity", 0.0)

    def draw_shadow(self, shadow_shader, assets: FighterAssets):
        """Renders this fighter's articulated 3D rig + Verlet cloth into the 2048x2048 Directional Shadow Map!"""
        if self.stealth_timer > 0.0:
            return
        shadow_shader.use()
        J = self._joints
        hand_open_flag = int(
            self.state == "ATTACK"
            and self.current_move is not None
            and (self.current_move.name in ("SPECIAL", "ARCANE") or (self.current_move.name == "SIGNATURE" and self.archetype in ("ermac", "raiden")))
        )
        for batch in assets.get_compiled_rig(self, hand_open_flag):
            shadow_shader.set_mat4("model", J[batch["joint"]])
            batch["mesh"].draw()
        for rib in self.cloth_ribbons:
            if not rib.initialized:
                continue
            for ni in range(rib.num_nodes - 1):
                p_a, p_b = rib.pos[ni], rib.pos[ni + 1]
                seg_v = p_b - p_a
                slen = max(0.02, float(glm.length(seg_v)))
                mid_p = (p_a + p_b) * 0.5
                ang_xy = math.atan2(float(seg_v.y), float(seg_v.x))
                m_seg = glm.scale(glm.rotate(glm.translate(glm.mat4(1.0), mid_p), ang_xy, glm.vec3(0.0, 0.0, 1.0)), glm.vec3(slen * 1.12, 0.034, 0.022))
                shadow_shader.set_mat4("model", m_seg)
                assets.bevel_box.draw()

    def draw_debug_hitboxes(self, shader, assets: FighterAssets):
        shader.use()
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
        shader.set_int("debugMode", 1)
        shader.set_float("alpha", 1.0)

        x0, x1, y0, y1 = self.hurtbox_bounds()
        m = glm.translate(glm.mat4(1.0), glm.vec3(0.5 * (x0 + x1), 0.5 * (y0 + y1), self.z))
        m = glm.scale(m, glm.vec3(x1 - x0, y1 - y0, 0.55))
        shader.set_mat4("model", m)
        shader.set_vec3("baseColor", 0.15, 1.0, 0.35)
        shader.set_vec3("emissiveColor", 0.1, 0.8, 0.2)
        assets.cube.draw()

        hb = self.active_hitbox()
        if hb is not None:
            center, rad, _ = hb
            mh = glm.translate(glm.mat4(1.0), center)
            mh = glm.scale(mh, glm.vec3(rad * 2.0, rad * 2.0, rad * 2.0))
            shader.set_mat4("model", mh)
            shader.set_vec3("baseColor", 1.0, 0.12, 0.12)
            shader.set_vec3("emissiveColor", 1.0, 0.2, 0.1)
            assets.cube.draw()

        shader.set_vec3("emissiveColor", 0.0, 0.0, 0.0)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)


# ---------------------------------------------------------------------------
# Combat Collision Resolver
# ---------------------------------------------------------------------------
def resolve_combat(
    f1: Fighter, f2: Fighter, fx: CombatFXSystem,
    finish_him_window: bool = False, sfx_out: list[str] | None = None
) -> dict:
    sfx_out = sfx_out if sfx_out is not None else []
    events = {
        "hit_stop": 0.0, "shake": 0.0, "flash": 0.0,
        "xray_trigger": False, "finisher_landed": False,
        "shock_world": None, "zoom_punch": 0.0,
    }

    for az in fx.arcane_zones:
        if az.just_detonated:
            events["shake"] = max(events["shake"], 0.36)
            events["flash"] = max(events["flash"], 0.45)
            events["zoom_punch"] = max(events["zoom_punch"], 0.48)
            events["shock_world"] = (az.x, 1.0, 0.0)
            if finish_him_window and abs(az.target.x - az.x) <= 1.25 and not az.target.blocking:
                _handle_ko_or_finisher(az.owner, az.target, az.owner.facing * 5.8, 10.2, True, events)

    if not f1.pit_falling and not f2.pit_falling:
        dx = f2.x - f1.x
        min_sep = 0.72
        if abs(dx) < min_sep and abs(f1.y - f2.y) < 1.1:
            push = 0.5 * (min_sep - abs(dx))
            sign = 1.0 if (dx >= 0.0) else -1.0
            f1.x = max(PitArena.STAGE_LEFT, min(PitArena.STAGE_RIGHT, f1.x - sign * push))
            f2.x = max(PitArena.STAGE_LEFT, min(PitArena.STAGE_RIGHT, f2.x + sign * push))

    for attacker, defender in ((f1, f2), (f2, f1)):
        hb = attacker.active_hitbox()
        if hb is None or defender.is_invulnerable:
            continue
        center, rad, mv = hb
        x0, x1, y0, y1 = defender.hurtbox_bounds()
        cx = max(x0, min(center.x, x1))
        cy = max(y0, min(center.y, y1))

        if mv.hit_level == "high" and defender.crouching and defender.on_ground:
            continue

        if (center.x - cx) ** 2 + (center.y - cy) ** 2 <= rad * rad:
            attacker.move_has_hit = True
            # Place sparks & shockwave directly on the physical 3D contact surface of the defender!
            imp_x = 0.38 * float(center.x) + 0.62 * cx
            imp_y = 0.50 * (float(center.y) + cy)
            _apply_hit(attacker, defender, mv, imp_x, imp_y, fx, events, finish_him_window, sfx_out)

    for p in fx.projectiles:
        if not p.alive:
            continue
        defender = f2 if p.owner_id == f1.player_id else f1
        attacker = f1 if p.owner_id == f1.player_id else f2
        if defender.is_invulnerable:
            continue

        x0, x1, y0, y1 = defender.hurtbox_bounds()
        if (y1 - y0) < 1.25 and defender.on_ground and p.y > y1 + 0.05:
            continue

        cx = max(x0, min(p.x, x1))
        cy = max(y0, min(p.y, y1))
        if (p.x - cx) ** 2 + (p.y - cy) ** 2 <= p.radius ** 2:
            p.alive = False
            _, outer_c, light_c = PROJ_COLORS.get(p.kind, PROJ_COLORS["fire"])
            if defender.blocking:
                defender.hp = max(1.0, defender.hp - 2.5)
                defender.vx = p.direction * 2.4
                defender.block_recoil_timer = 0.20
                sfx_out.append("block")
                fx.spawn_burst(p.x, p.y, 0.0, (0.85, 0.94, 1.0), count=16, speed=5.0)
                fx.spawn_shockwave(p.x, p.y, 0.08, (0.65, 0.88, 1.0), max_scale=0.95, duration=0.18)
                fx.spawn_impact_light(p.x, p.y, (0.7, 0.9, 1.0), intensity=2.6)
                events["shake"] = max(events["shake"], 0.14)
            else:
                dmg_map = {"fire": 14.0, "ice": 10.0, "acid": 9.0, "soul": 15.0, "lightning": 14.0}
                defender.hp = max(0.0, defender.hp - dmg_map.get(p.kind, 12.0))
                attacker.meter = min(Fighter.MAX_METER, attacker.meter + 10.0)
                attacker.combo_count = attacker.combo_count + 1 if attacker.combo_timer > 0.0 else 1
                attacker.combo_timer = 2.05 if p.kind == "ice" else 1.55
                defender.hit_jolt_timer = 0.12
                defender.hit_zone = "mid"
                fx.spawn_shockwave(p.x, p.y, 0.08, outer_c, max_scale=1.45, duration=0.25)
                fx.spawn_impact_light(p.x, p.y, light_c, intensity=3.8, duration=0.22)
                events["shock_world"] = (p.x, p.y, 0.0)
                events["zoom_punch"] = max(events["zoom_punch"], 0.35)

                if p.kind == "ice" and defender.hp > 0.0 and not finish_him_window:
                    defender.freeze_timer = 1.25
                    defender.state = "IDLE"
                    defender.current_move = None
                    sfx_out.append("iceball")
                    fx.spawn_burst(p.x, p.y, 0.0, (0.35, 0.95, 1.0), count=28, speed=6.0)
                    fx.spawn_decal(defender.x, 0.0, (0.35, 0.88, 1.0), emissive=(0.08, 0.32, 0.45), radius=0.48, alpha=0.62)
                elif p.kind == "acid" and defender.hp > 0.0 and not finish_him_window:
                    defender.poison_timer = 2.6
                    defender.vx = p.direction * 3.0
                    defender.state = "HIT_STUN"
                    defender.state_time = 0.0
                    defender._stun_duration = 0.28
                    sfx_out.append("acid")
                    fx.spawn_burst(p.x, p.y, 0.0, (0.25, 1.0, 0.30), count=26, speed=5.8)
                    fx.spawn_decal(defender.x, 0.0, (0.18, 0.72, 0.16), emissive=(0.08, 0.42, 0.08), radius=0.44, alpha=0.68)
                else:
                    if p.kind == "fire":
                        defender.burn_timer = 1.3
                    elif p.kind == "lightning":
                        defender.shock_timer = 1.5
                    defender.vx = p.direction * 4.8
                    defender.vy = 3.2
                    defender.y += 0.02
                    defender.state = "HIT_STUN"
                    defender.state_time = 0.0
                    defender._stun_duration = 0.36
                    sfx_out.append("hit_heavy")
                    fx.spawn_burst(p.x, p.y, 0.0, outer_c, count=30, speed=6.8, dir_bias=p.direction * 2.2)
                    if p.kind == "fire":
                        fx.spawn_decal(defender.x, 0.0, (0.05, 0.04, 0.04), emissive=(0.32, 0.09, 0.01), radius=0.46, alpha=0.72)

                events["hit_stop"] = max(events["hit_stop"], 0.055)
                events["shake"] = max(events["shake"], 0.24)
                events["flash"] = max(events["flash"], 0.38)
                if finish_him_window or defender.hp <= 0.0:
                    _handle_ko_or_finisher(attacker, defender, p.direction * 6.0, 8.5, finish_him_window, events)

    return events


def _apply_hit(attacker: Fighter, defender: Fighter, mv: MoveSpec,
               hx: float, hy: float, fx: CombatFXSystem, events: dict,
               finish_him_window: bool, sfx_out: list[str]):
    blocked = defender.blocking and not finish_him_window
    if blocked and mv.hit_level == "low" and not defender.crouching:
        blocked = False

    if blocked:
        defender.hp = max(1.0, defender.hp - mv.chip_damage)
        defender.vx = attacker.facing * (mv.knockback_x * 0.45)
        defender.block_recoil_timer = 0.20
        attacker.meter = min(Fighter.MAX_METER, attacker.meter + mv.meter_gain * 0.4)
        sfx_out.append("block")
        fx.spawn_burst(hx, hy, 0.0, (0.75, 0.90, 1.0), count=14, speed=5.0, dir_bias=-attacker.facing * 1.5)
        fx.spawn_shockwave(hx, hy, 0.08, (0.55, 0.85, 1.0), max_scale=0.82, duration=0.17)
        fx.spawn_impact_light(hx, hy, (0.65, 0.88, 1.0), intensity=2.5, duration=0.14)
        events["hit_stop"] = max(events["hit_stop"], 0.035)
        events["shake"] = max(events["shake"], 0.10)
        return

    # Counter-Hit Detection: interrupting an opponent's attack startup/active frames!
    is_counter = (defender.state == "ATTACK" and defender.current_move is not None and not finish_him_window)
    dmg_mult = 1.20 if is_counter else 1.0

    defender.hp = max(0.0, defender.hp - mv.damage * dmg_mult)
    defender.freeze_timer = 0.0
    defender.stealth_timer = 0.0
    if attacker.archetype == "raiden" and mv.name in ("SIGNATURE", "UPPERCUT", "XRAY", "COMBO_FINISHER"):
        defender.shock_timer = 1.6
    attacker.meter = min(Fighter.MAX_METER, attacker.meter + mv.meter_gain)
    defender.meter = min(Fighter.MAX_METER, defender.meter + mv.damage * 0.28)

    attacker.combo_count = attacker.combo_count + 1 if attacker.combo_timer > 0.0 else 1
    attacker.combo_timer = 1.65
    attacker.hit_jolt_timer = max(attacker.hit_jolt_timer, 0.045)  # Tactile attacker hit-confirm snap!

    heavy = mv.name in ("UPPERCUT", "KICK", "COMBO_FINISHER", "XRAY", "SWEEP", "SIGNATURE") or is_counter
    defender.hit_zone = "high" if mv.name in ("PUNCH", "UPPERCUT") else mv.hit_level
    defender.hit_twist = -1.0 if mv.limb.startswith("rear") else 1.0
    defender.hit_jolt_timer = 0.16 if heavy else 0.095
    defender.bounced_on_deck = False

    if is_counter:
        events["callout"] = f"COUNTER HIT! ({attacker.combo_count}-HIT)" if attacker.combo_count >= 3 else "COUNTER HIT!"
    elif attacker.combo_count >= 3:
        events["callout"] = f"{attacker.combo_count}-HIT KOMBO!"

    # Directional blood droplets (stamp persistent decals on stone floor!) + HDR impact sparks
    fx.spawn_burst(
        hx, hy, 0.0, (0.82, 0.04, 0.06),
        count=24 if heavy else 12, speed=6.2 if heavy else 4.5,
        kind="blood", dir_bias=attacker.facing * 2.4
    )
    fx.spawn_burst(
        hx, hy, 0.0, (1.0, 0.84, 0.28),
        count=16 if heavy else 9, speed=7.4 if heavy else 5.4,
        kind="spark", dir_bias=attacker.facing * 2.8
    )
    fx.spawn_impact_light(
        hx, hy, (1.0, 0.72, 0.28) if not mv.triggers_xray else (0.35, 0.92, 1.0),
        intensity=3.8 if heavy else 2.4, duration=0.20 if heavy else 0.13
    )
    fx.spawn_shockwave(
        hx, hy, 0.08,
        attacker.rim_color if heavy else (1.0, 0.82, 0.35),
        max_scale=1.55 if heavy else 0.78, duration=0.24 if heavy else 0.16
    )
    if mv.name == "UPPERCUT":
        fx.spawn_shockwave(attacker.x + attacker.facing * 0.4, 0.02, 0.0, attacker.rim_color, max_scale=1.4, duration=0.25, ground=True)

    if heavy:
        events["shock_world"] = (hx, hy, 0.0)
        events["zoom_punch"] = max(events["zoom_punch"], 0.65 if mv.name in ("UPPERCUT", "XRAY") else 0.38)

    if mv.triggers_xray:
        sfx_out.append("xray_crunch")
        events["xray_trigger"] = True
    else:
        sfx_out.append("hit_heavy" if heavy else "hit_light")

    events["hit_stop"] = max(events["hit_stop"], 0.095 if heavy else 0.045)
    events["shake"] = max(events["shake"], 0.38 if heavy else 0.15)
    events["flash"] = max(events["flash"], 0.58 if heavy else 0.22)

    if finish_him_window or defender.hp <= 0.0:
        _handle_ko_or_finisher(
            attacker, defender,
            attacker.facing * max(mv.knockback_x, 5.5),
            max(mv.launch_y, 9.5),
            finish_him_window and mv.name in ("UPPERCUT", "XRAY", "KICK", "COMBO_FINISHER"),
            events,
        )
        return

    is_jump_in_strike = (not attacker.on_ground) and mv.name in ("KICK", "PUNCH") and defender.on_ground
    was_air_juggle = (defender.state == "KNOCKDOWN" and not defender.on_ground)
    defender.current_move = None
    if was_air_juggle:
        # Mid-Air Juggle Hit! Pop gently on juggles 1-2, then hard floor knockdown on juggle hit 3!
        defender.juggle_count += 1
        defender.vx = attacker.facing * min(mv.knockback_x, 2.4)
        defender.vy = max(mv.launch_y * 0.65, 5.2) if defender.juggle_count < 3 else -2.0
        defender.state = "KNOCKDOWN"
        defender.state_time = 0.0
        defender.knockdown_ground_time = 0.0
        defender.has_hit_floor = False
    elif is_jump_in_strike:
        # Classic MK Jump-In Hit Stagger: keeps defender grounded in front for a seamless ground combo link!
        defender.vx = attacker.facing * 1.05
        defender.state = "HIT_STUN"
        defender.state_time = 0.0
        defender._stun_duration = 0.45
    else:
        defender.vx = attacker.facing * mv.knockback_x
        if mv.launch_y > 0.5:
            defender.vy = mv.launch_y
            defender.y += 0.03
            defender.state = "KNOCKDOWN" if mv.name in ("UPPERCUT", "SWEEP", "XRAY", "SIGNATURE", "COMBO_FINISHER") else "HIT_STUN"
            if defender.state == "KNOCKDOWN":
                defender.knockdown_ground_time = 0.0
                # Low SWEEP trips straight onto the floor (no floor-spam!); launchers allow mid-air juggles!
                defender.has_hit_floor = (mv.name == "SWEEP")
                defender.juggle_count = 3 if mv.name == "SWEEP" else 0
        else:
            defender.state = "HIT_STUN"
        defender.state_time = 0.0
        defender._stun_duration = mv.hit_stun


def _handle_ko_or_finisher(attacker: Fighter, defender: Fighter,
                           vx: float, vy: float, launch_into_pit: bool, events: dict):
    defender.hp = 0.0
    defender.current_move = None
    defender.state = "KO"
    defender.state_time = 0.0
    if launch_into_pit:
        defender.pit_falling = True
        defender.vx = vx * 0.55
        defender.vy = 11.5
        defender.z = -0.35
        events["finisher_landed"] = True
        events["xray_trigger"] = True
        events["shake"] = 0.55
    else:
        defender.vx = vx
        defender.vy = max(vy * 0.55, 3.5)
        defender.y += 0.03
