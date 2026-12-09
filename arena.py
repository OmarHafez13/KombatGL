"""arena.py - Multi-Arena 3D Mortal Kombat Stage Engine (OpenGL 3.3 Core).

Playable 3-Arena Showcase Roster (`STAGE_ROSTER`):
  1. THE PIT               : Moonlit obsidian bridge, wet puddle reflections, chasm mist,
                             distant storm lightning flashes, fire braziers & steel spike abyss.
  2. THE DEAD POOL         : Subterranean dungeon foundry, churning HDR emerald acid vat (y=-2.15),
                             rising 3D acid bubbles, pendulum-swinging iron chains/hooks & soul-fire.
  3. LIN KUEI FROST SHRINE : Mirror glacier-ice reflections, crimson-gold Torii pagoda gate,
                             translucent HDR crystal ice spires, cryo-flames & 3D blizzard snow!
"""
import math

import glm
import numpy as np
from OpenGL import GL

from glutils import (
    load_cubemap,
    load_texture,
    make_bevel_box_mesh,
    make_cone_mesh,
    make_cube_mesh,
    make_cylinder_mesh,
    make_ring_mesh,
    make_skybox_vao,
    make_sphere_mesh,
    merge_transformed_meshes,
    texture_path,
)

STAGE_ROSTER = [
    {
        "key": "the_pit",
        "name": "THE PIT",
        "subtitle": "MOONLIT TEMPLE BRIDGE",
        "accent": (0.96, 0.74, 0.20),
        "gfx_features": "WET PUDDLE REFLECTIONS  |  STORM LIGHTNING  |  CHASM MIST",
        "hazard": "FATALITY : STEEL SPIKE ABYSS",
        "finisher_banner": "PIT FATALITY!",
        "floor_y": -8.0,
        "deck_alpha": 0.79,
    },
    {
        "key": "dead_pool",
        "name": "THE DEAD POOL",
        "subtitle": "TOXIC CHAMBER OF SOULS",
        "accent": (0.24, 0.96, 0.34),
        "gfx_features": "BOILING HDR ACID VAT  |  SWINGING 3D HOOKS  |  ACID BUBBLES",
        "hazard": "FATALITY : CORROSIVE ACID VAT",
        "finisher_banner": "ACID BATH FATALITY!",
        "floor_y": -1.15,
        "deck_alpha": 0.83,
    },
    {
        "key": "frost_shrine",
        "name": "LIN KUEI SHRINE",
        "subtitle": "FROZEN AURORA SANCTUARY",
        "accent": (0.28, 0.88, 1.00),
        "gfx_features": "MIRROR GLACIER ICE  |  CRYSTAL SPIRES  |  3D BLIZZARD SNOW",
        "hazard": "FATALITY : CRYO-CRYSTAL RAVINE",
        "finisher_banner": "CRYO SHATTER FATALITY!",
        "floor_y": -6.8,
        "deck_alpha": 0.69,
    },
    {
        "key": "sky_temple",
        "name": "SKY TEMPLE",
        "subtitle": "THUNDERHEAD CLOUD SANCTUARY",
        "accent": (0.58, 0.76, 1.00),
        "gfx_features": "ROTATING RAIJIN HALO  |  3D TESLA ARCS  |  STORM RAIN",
        "hazard": "FATALITY : HIGH-VOLTAGE STORM ABYSS",
        "finisher_banner": "THUNDER GOD FATALITY!",
        "floor_y": -7.4,
        "deck_alpha": 0.72,
    },
]

STAGE_BY_KEY = {s["key"]: s for s in STAGE_ROSTER}


class PitArena:
    """Multi-World 3D Mortal Kombat Stage Renderer with Normal Maps, Planar Reflections & Weather."""

    STAGE_LEFT = -7.2
    STAGE_RIGHT = 7.2
    GROUND_Y = 0.0
    PIT_FLOOR_Y = -8.0  # Updated dynamically per active stage so Pit Fatalities match each hazard!

    BRAZIER_POSITIONS = [
        glm.vec3(-6.8, 1.95, -1.85),
        glm.vec3(-2.8, 1.95, -1.85),
        glm.vec3( 2.8, 1.95, -1.85),
        glm.vec3( 6.8, 1.95, -1.85),
    ]

    def __init__(self, initial_stage: str = "the_pit"):
        self.cube = make_cube_mesh()
        self.bevel_box = make_bevel_box_mesh(bevel=0.08, subdiv=4)
        self.cylinder = make_cylinder_mesh(segments=24)
        self.cone = make_cone_mesh(segments=16)
        self.sphere = make_sphere_mesh(rings=14, sectors=20)
        self.disc = make_ring_mesh(inner_r=0.0, outer_r=0.5, segments=24)
        self.ring = make_ring_mesh(inner_r=0.35, outer_r=0.5, segments=28)
        self.sky_vao = make_skybox_vao()

        # Shared & Stage-Specific Diffuse / Specular / Tangent-Space Normal Maps
        self.stone_diff = load_texture(texture_path("pit_stone_diffuse.png"))
        self.stone_spec = load_texture(texture_path("pit_stone_specular.png"))
        self.stone_norm = load_texture(texture_path("pit_stone_normal.png"))

        self.pillar_diff = load_texture(texture_path("pillar_diffuse.png"))
        self.pillar_spec = load_texture(texture_path("pillar_specular.png"))
        self.pillar_norm = load_texture(texture_path("pillar_normal.png"))

        self.dp_diff = load_texture(texture_path("deadpool_stone_diffuse.png"))
        self.dp_spec = load_texture(texture_path("deadpool_stone_specular.png"))
        self.dp_norm = load_texture(texture_path("deadpool_stone_normal.png"))

        self.ice_diff = load_texture(texture_path("glacier_ice_diffuse.png"))
        self.ice_spec = load_texture(texture_path("glacier_ice_specular.png"))
        self.ice_norm = load_texture(texture_path("glacier_ice_normal.png"))

        self.sky_m_diff = load_texture(texture_path("temple_marble_diffuse.png"))
        self.sky_m_spec = load_texture(texture_path("temple_marble_specular.png"))
        self.sky_m_norm = load_texture(texture_path("temple_marble_normal.png"))

        self.metal_diff = load_texture(texture_path("dark_metal_diffuse.png"))
        self.metal_spec = load_texture(texture_path("dark_metal_specular.png"))

        # 4 Distinct 6-Face Skybox Cubemaps
        self.cubemaps = {
            "the_pit": load_cubemap([texture_path(f"sky_{f}.png") for f in ("px", "nx", "py", "ny", "pz", "nz")]),
            "dead_pool": load_cubemap([texture_path(f"sky_dp_{f}.png") for f in ("px", "nx", "py", "ny", "pz", "nz")]),
            "frost_shrine": load_cubemap([texture_path(f"sky_frost_{f}.png") for f in ("px", "nx", "py", "ny", "pz", "nz")]),
            "sky_temple": load_cubemap([texture_path(f"sky_temple_{f}.png") for f in ("px", "nx", "py", "ny", "pz", "nz")]),
        }

        self._build_all_stage_batches()

        rng = np.random.default_rng(99)
        # Brazier rising embers / sparks
        self.embers = [
            {
                "origin": self.BRAZIER_POSITIONS[i % 4],
                "phase": float(rng.uniform(0.0, 10.0)),
                "speed": float(rng.uniform(0.65, 1.45)),
                "drift_x": float(rng.uniform(-0.38, 0.38)),
                "drift_z": float(rng.uniform(-0.28, 0.28)),
            }
            for i in range(36)
        ]

        # Dead Pool buoyant 3D acid bubbles
        self.acid_bubbles = [
            {
                "x": float(rng.uniform(-9.2, 9.2)),
                "z": float(rng.uniform(-4.8, 3.2)),
                "phase": float(rng.uniform(0.0, 8.0)),
                "speed": float(rng.uniform(0.55, 1.15)),
                "max_r": float(rng.uniform(0.14, 0.34)),
            }
            for _ in range(30)
        ]

        # Lin Kuei Frost Shrine 3D wind-driven blizzard snowflakes (also reused as diagonal storm rain in Sky Temple!)
        self.snowflakes = [
            {
                "x0": float(rng.uniform(-11.0, 11.0)),
                "y0": float(rng.uniform(0.2, 6.8)),
                "z0": float(rng.uniform(-4.8, 3.6)),
                "speed_y": float(rng.uniform(0.9, 2.1)),
                "wind_x": float(rng.uniform(1.4, 2.8)),
                "phase": float(rng.uniform(0.0, 6.28)),
                "size": float(rng.uniform(0.026, 0.055)),
            }
            for _ in range(96)
        ]

        self.stage_key = "the_pit"
        self.set_stage(initial_stage)

    def set_stage(self, stage_key: str):
        info = STAGE_BY_KEY.get(stage_key, STAGE_ROSTER[0])
        self.stage_key = info["key"]
        self.stage_info = info
        PitArena.PIT_FLOOR_Y = info["floor_y"]

    @staticmethod
    def _trs(pos, scale, rot_x=0.0, rot_y=0.0, rot_z=0.0):
        m = glm.translate(glm.mat4(1.0), glm.vec3(*pos))
        if rot_y != 0.0:
            m = glm.rotate(m, math.radians(rot_y), glm.vec3(0.0, 1.0, 0.0))
        if rot_x != 0.0:
            m = glm.rotate(m, math.radians(rot_x), glm.vec3(1.0, 0.0, 0.0))
        if rot_z != 0.0:
            m = glm.rotate(m, math.radians(rot_z), glm.vec3(0.0, 0.0, 1.0))
        return glm.scale(m, glm.vec3(*scale))

    def _build_all_stage_batches(self):
        trs = self._trs
        self.batches = {}

        # =================================================================
        # WORLD 1 BATCHES: THE PIT
        # =================================================================
        pit_stone = [
            (self.bevel_box, trs((0.0, 0.06, -1.92), (19.5, 0.16, 0.36))),
            (self.bevel_box, trs((0.0, 0.04,  1.94), (19.5, 0.11, 0.26))),
            # Deep-background 3D secondary chasm bridge viaduct for multi-plane 3D parallax!
            (self.bevel_box, trs((0.0, -1.05, -8.4), (24.0, 0.45, 1.5))),
        ]
        for vx in (-7.5, -2.5, 2.5, 7.5):
            pit_stone.append((self.bevel_box, trs((vx, -4.4, -8.4), (1.45, 6.5, 1.4))))
        # Foreground 3D Bridge Parallax Bollards (z = +1.94)
        for fx_b in (-8.2, -5.0, 5.0, 8.2):
            pit_stone.append((self.bevel_box, trs((fx_b, 0.20, 1.94), (0.38, 0.30, 0.34))))
        for bx in np.linspace(-8.5, 8.5, 9):
            pit_stone.append((self.bevel_box, trs((float(bx), 0.17, -1.94), (0.42, 0.14, 0.42))))
        for px in (-6.5, 0.0, 6.5):
            pit_stone.append((self.cube, trs((px, -4.4, 0.0), (2.3, 7.8, 3.3))))
            pit_stone.append((self.bevel_box, trs((px, -0.85, 0.0), (3.4, 0.65, 3.6))))
            pit_stone.append((self.bevel_box, trs((px, -1.45, 0.0), (2.8, 0.55, 3.45))))
        for px in (-8.2, -4.3, 4.3, 8.2):
            pit_stone.append((self.bevel_box, trs((px, 0.35, -2.35), (1.08, 0.70, 1.08))))
            pit_stone.append((self.bevel_box, trs((px, 5.0, -2.35), (1.18, 0.44, 1.18))))
        for side_x in (-6.25, 6.25):
            pit_stone.append((self.bevel_box, trs((side_x, 5.42, -2.35), (5.2, 0.48, 0.95))))
            pit_stone.append((self.bevel_box, trs((side_x, 5.80, -2.35), (5.7, 0.28, 1.28))))
            pit_stone.append((self.bevel_box, trs((side_x, 6.08, -2.35), (4.6, 0.24, 0.92))))

        pit_pillars, pit_refl = [], []
        for px in (-8.2, -4.3, 4.3, 8.2):
            mc = trs((px, 2.75, -2.35), (0.72, 4.2, 0.72))
            pit_pillars.append((self.cylinder, mc))
            pit_refl.append((self.cylinder, mc))
        for bpos in self.BRAZIER_POSITIONS:
            pit_pillars.append((self.cylinder, trs((bpos.x, 0.82, bpos.z), (0.36, 1.55, 0.36))))
        for dx, dz in ((-11.5, -8.5), (11.5, -8.5), (-15.5, -13.0), (15.5, -13.0)):
            pit_pillars.append((self.cylinder, trs((dx, 0.5, dz), (1.4, 13.0, 1.4))))

        brazier_cages = []
        for bpos in self.BRAZIER_POSITIONS:
            brazier_cages.append((self.cylinder, trs((bpos.x, 1.72, bpos.z), (0.74, 0.30, 0.74))))
            for ang_c in (0.0, 1.57, 3.14, 4.71):
                rx, rz = bpos.x + 0.34 * math.cos(ang_c), bpos.z + 0.34 * math.sin(ang_c)
                brazier_cages.append((self.bevel_box, trs((rx, 1.94, rz), (0.055, 0.24, 0.055))))

        pit_metal = list(brazier_cages)
        for cx in (-3.25, 3.25):
            pit_metal.append((self.cylinder, trs((cx, -2.6, 1.55), (0.09, 4.2, 0.09))))
            pit_metal.append((self.cylinder, trs((cx, -2.6, -1.55), (0.09, 4.2, 0.09))))
        for sx in np.linspace(-10.0, 10.0, 17):
            if any(abs(sx - p) < 1.1 for p in (-6.5, 0.0, 6.5)):
                continue
            for sz in (-2.6, -0.9, 0.9, 2.6):
                pit_metal.append((self.cone, trs((float(sx), -8.0 + 0.85, sz), (0.32, 1.75, 0.32))))

        self.batches["the_pit"] = {
            "stone": merge_transformed_meshes(pit_stone),
            "pillar": merge_transformed_meshes(pit_pillars),
            "refl": merge_transformed_meshes(pit_refl),
            "metal": merge_transformed_meshes(pit_metal),
        }

        # =================================================================
        # WORLD 2 BATCHES: THE DEAD POOL (Dungeon Arches, Chains & Vat Walls)
        # =================================================================
        dp_stone = [
            (self.bevel_box, trs((0.0, 0.07, -1.92), (19.5, 0.18, 0.40))),
            (self.bevel_box, trs((0.0, 0.05,  1.94), (19.5, 0.12, 0.28))),
            # Back dungeon catwalk & acid vat retaining wall
            (self.cube, trs((0.0, -1.6, -5.8), (28.0, 2.4, 1.2))),
        ]
        for px in (-6.0, 0.0, 6.0):
            dp_stone.append((self.bevel_box, trs((px, -1.35, 0.0), (2.2, 2.5, 3.5))))
        # Heavy Fortress Dungeon Pillars & Overhead Vaulted Beam Arches
        dp_pillars, dp_refl = [], []
        for px in (-7.8, -3.6, 3.6, 7.8):
            dp_stone.append((self.bevel_box, trs((px, 0.40, -2.55), (1.25, 0.80, 1.25))))
            mc = trs((px, 2.45, -2.55), (0.88, 3.8, 0.88))
            dp_pillars.append((self.bevel_box, mc))
            dp_refl.append((self.bevel_box, mc))
            dp_stone.append((self.bevel_box, trs((px, 4.42, -2.55), (1.38, 0.44, 1.38))))
        # Continuous dungeon ceiling architrave beam (supports hanging meat hooks!)
        dp_stone.append((self.bevel_box, trs((0.0, 4.82, -2.55), (18.5, 0.50, 1.15))))
        for arch_x in (-5.7, 0.0, 5.7):
            dp_stone.append((self.bevel_box, trs((arch_x, 4.42, -2.55), (2.4, 0.38, 0.95))))
        for bpos in self.BRAZIER_POSITIONS:
            dp_pillars.append((self.cylinder, trs((bpos.x, 0.82, bpos.z), (0.38, 1.55, 0.38))))

        dp_metal = list(brazier_cages)
        # Iron hazard bollards & grate teeth along bridge edge
        for gx in np.linspace(-8.0, 8.0, 11):
            dp_metal.append((self.bevel_box, trs((float(gx), 0.20, -1.92), (0.18, 0.24, 0.44))))
            dp_metal.append((self.cone, trs((float(gx), 0.38, -1.92), (0.14, 0.16, 0.14))))

        # Reusable single swinging dungeon chain + curved meat-hook VAO + 3D Rotating Foundry Gear VAO!
        hook_parts = [
            (self.cylinder, trs((0.0, -1.15, 0.0), (0.075, 2.30, 0.075))),
            (self.bevel_box, trs((0.0, -2.32, 0.0), (0.16, 0.14, 0.16))),
            (self.cone, trs((0.09, -2.52, 0.0), (0.09, 0.36, 0.09), rot_z=145.0)),
            (self.cone, trs((-0.09, -2.52, 0.0), (0.09, 0.36, 0.09), rot_z=-145.0)),
        ]
        for fx_b in (-8.0, -4.8, 4.8, 8.0):
            dp_metal.append((self.bevel_box, trs((fx_b, 0.19, 1.94), (0.28, 0.28, 0.30))))

        gear_parts = [
            (self.ring, trs((0.0, 0.0, 0.0), (2.2, 0.18, 2.2), rot_x=90.0)),
            (self.cylinder, trs((0.0, 0.0, 0.0), (0.55, 0.22, 0.55), rot_x=90.0)),
        ]
        for gi in range(10):
            ga = gi * 36.0
            gr = math.radians(ga)
            gear_parts.append((self.bevel_box, trs((1.16 * math.cos(gr), 1.16 * math.sin(gr), 0.0), (0.24, 0.28, 0.18), rot_z=ga)))
        for gi in range(4):
            ga = gi * 45.0
            gear_parts.append((self.bevel_box, trs((0.0, 0.0, 0.0), (2.05, 0.11, 0.12), rot_z=ga)))

        self.batches["dead_pool"] = {
            "stone": merge_transformed_meshes(dp_stone),
            "pillar": merge_transformed_meshes(dp_pillars),
            "refl": merge_transformed_meshes(dp_refl),
            "metal": merge_transformed_meshes(dp_metal),
            "hook": merge_transformed_meshes(hook_parts),
            "gear": merge_transformed_meshes(gear_parts),
        }

        # =================================================================
        # WORLD 3 BATCHES: LIN KUEI FROST SHRINE (Torii Gate & Ice Spires)
        # =================================================================
        fr_stone = [
            (self.bevel_box, trs((0.0, 0.06, -1.90), (19.5, 0.15, 0.34))),
            (self.bevel_box, trs((0.0, 0.04,  1.92), (19.5, 0.10, 0.24))),
        ]
        for bx in np.linspace(-8.4, 8.4, 9):
            fr_stone.append((self.bevel_box, trs((float(bx), 0.20, -1.90), (0.32, 0.22, 0.36))))
        for fx_b in (-8.2, -5.0, 5.0, 8.2):
            fr_stone.append((self.bevel_box, trs((fx_b, 0.19, 1.92), (0.34, 0.28, 0.30))))
        for px in (-6.2, 0.0, 6.2):
            fr_stone.append((self.bevel_box, trs((px, -3.6, 0.0), (2.1, 6.8, 3.2))))
        for bpos in self.BRAZIER_POSITIONS:
            fr_stone.append((self.cylinder, trs((bpos.x, 0.82, bpos.z), (0.34, 1.55, 0.34))))

        # Grand Crimson-Lacquer Lin Kuei Torii Pagoda Gate framing the Aurora!
        torii_red = []
        for tx in (-3.65, 3.65):
            torii_red.append((self.cylinder, trs((tx, 1.95, -2.95), (0.54, 3.85, 0.54))))
            torii_red.append((self.bevel_box, trs((tx, 0.26, -2.95), (0.84, 0.52, 0.84))))
        # Lower Nuki crossbeam + central plaque + sweeping curved Kasagi Pagoda Roof!
        torii_red.append((self.bevel_box, trs((0.0, 2.95, -2.95), (8.9, 0.30, 0.46))))
        torii_red.append((self.bevel_box, trs((0.0, 3.72, -2.95), (10.2, 0.38, 0.88))))
        torii_red.append((self.bevel_box, trs((-5.25, 3.90, -2.95), (1.55, 0.30, 0.92), rot_z=15.0)))
        torii_red.append((self.bevel_box, trs(( 5.25, 3.90, -2.95), (1.55, 0.30, 0.92), rot_z=-15.0)))
        torii_red.append((self.bevel_box, trs((0.0, 3.34, -2.95), (0.62, 0.68, 0.44))))

        # Translucent Crystalline Ice Spires & Ravine Cryo-Spikes!
        ice_crystals = []
        spire_specs = [
            (-8.6, 1.8, -2.4, 1.15, 4.2, -12.0),
            (-7.3, 1.1, -2.8, 0.78, 2.8,  8.0),
            ( 8.6, 1.8, -2.4, 1.15, 4.2,  12.0),
            ( 7.3, 1.1, -2.8, 0.78, 2.8, -8.0),
            (-5.1, 0.95, -2.35, 0.62, 2.45, -15.0),
            ( 5.1, 0.95, -2.35, 0.62, 2.45,  15.0),
            (-1.6, 0.60, -2.30, 0.44, 1.55, -10.0),
            ( 1.6, 0.60, -2.30, 0.44, 1.55,  10.0),
        ]
        for sx, sy, sz, sr, sh, sang in spire_specs:
            ice_crystals.append((self.cone, trs((sx, sy, sz), (sr, sh, sr), rot_z=sang)))
        # Deadly Ravine Cryo-Spikes below
        for sx in np.linspace(-9.5, 9.5, 15):
            if any(abs(sx - p) < 1.1 for p in (-6.2, 0.0, 6.2)):
                continue
            for sz in (-2.2, 0.0, 2.2):
                ice_crystals.append((self.cone, trs((float(sx), -6.8 + 1.1, sz), (0.48, 2.4, 0.48))))

        self.batches["frost_shrine"] = {
            "stone": merge_transformed_meshes(fr_stone),
            "torii": merge_transformed_meshes(torii_red),
            "crystals": merge_transformed_meshes(ice_crystals),
            "metal": merge_transformed_meshes(brazier_cages),
        }

        # =================================================================
        # WORLD 4 BATCHES: RAIDEN'S SKY TEMPLE (Raijin Drum Halo & Obelisks)
        # =================================================================
        st_stone = [
            (self.bevel_box, trs((0.0, 0.08, -1.92), (19.5, 0.18, 0.36))),
            (self.bevel_box, trs((0.0, 0.05,  1.92), (19.5, 0.11, 0.24))),
        ]
        for bx in np.linspace(-8.4, 8.4, 11):
            st_stone.append((self.bevel_box, trs((float(bx), 0.24, -1.92), (0.36, 0.28, 0.40))))
        for fx_b in (-8.2, -5.0, 5.0, 8.2):
            st_stone.append((self.bevel_box, trs((fx_b, 0.21, 1.92), (0.36, 0.30, 0.30))))
        for px in (-6.4, 0.0, 6.4):
            st_stone.append((self.bevel_box, trs((px, -3.2, 0.0), (2.2, 5.8, 3.3))))

        st_pillars = []
        st_refl = []
        for px in (-8.0, -4.6, 4.6, 8.0):
            st_stone.append((self.bevel_box, trs((px, 0.35, -2.65), (1.15, 0.70, 1.15))))
            h_p = 3.35 if abs(px) < 6.0 else 4.25
            mc = trs((px, 0.70 + h_p * 0.5, -2.65), (0.68, h_p, 0.68))
            st_pillars.append((self.cylinder, mc))
            st_refl.append((self.cylinder, mc))
            st_stone.append((self.bevel_box, trs((px, 0.72 + h_p, -2.65), (1.05, 0.36, 1.05))))

        for bpos in self.BRAZIER_POSITIONS:
            st_pillars.append((self.cylinder, trs((bpos.x, 0.82, bpos.z), (0.35, 1.55, 0.35))))

        # Imperial Gold Trim + Twin Tesla Conductor Spires + Rotating 8-Drum Raijin Celestial Halo!
        st_gold = list(brazier_cages)
        for ox in (-4.6, 4.6):
            st_gold.append((self.cone, trs((ox, 4.65, -2.65), (0.48, 0.85, 0.48))))
            for ry in (4.15, 4.42):
                st_gold.append((self.cylinder, trs((ox, ry, -2.65), (0.82, 0.06, 0.82))))

        raijin_wheel = [
            (self.ring, trs((0.0, 0.0, 0.0), (3.55, 0.14, 3.55), rot_x=90.0)),
            (self.ring, trs((0.0, 0.0, 0.0), (2.35, 0.10, 2.35), rot_x=90.0)),
        ]
        for di in range(8):
            ang_d = di * 45.0
            rad_d = math.radians(ang_d)
            dx_d, dy_d = 1.76 * math.cos(rad_d), 1.76 * math.sin(rad_d)
            raijin_wheel.append((self.cylinder, trs((dx_d, dy_d, 0.0), (0.44, 0.24, 0.44), rot_x=90.0)))
            raijin_wheel.append((self.bevel_box, trs((dx_d * 0.52, dy_d * 0.52, 0.0), (1.15, 0.08, 0.08), rot_z=ang_d)))

        self.batches["sky_temple"] = {
            "stone": merge_transformed_meshes(st_stone),
            "pillar": merge_transformed_meshes(st_pillars),
            "refl": merge_transformed_meshes(st_refl),
            "gold": merge_transformed_meshes(st_gold),
            "raijin": merge_transformed_meshes(raijin_wheel),
        }

    def _deck_textures(self):
        if self.stage_key == "dead_pool":
            return self.dp_diff, self.dp_spec, self.dp_norm
        if self.stage_key == "frost_shrine":
            return self.ice_diff, self.ice_spec, self.ice_norm
        if self.stage_key == "sky_temple":
            return self.sky_m_diff, self.sky_m_spec, self.sky_m_norm
        return self.stone_diff, self.stone_spec, self.stone_norm

    def _flame_colors(self):
        if self.stage_key == "dead_pool":
            return (0.28, 1.65, 0.35), (0.75, 1.95, 0.55), (0.22, 0.98, 0.32)
        if self.stage_key == "frost_shrine":
            return (0.18, 0.95, 1.75), (0.75, 1.65, 2.05), (0.28, 0.85, 1.00)
        if self.stage_key == "sky_temple":
            return (0.42, 0.82, 1.95), (0.95, 1.75, 2.25), (0.48, 0.78, 1.00)
        return (1.55, 0.56, 0.08), (1.85, 1.45, 0.52), (1.00, 0.54, 0.14)

    def _bind_material(
        self, shader, diff_tex, spec_tex, norm_tex=None, norm_str=1.0,
        base=(1.0, 1.0, 1.0), spec_str=1.0, shininess=36.0, uv=(1.0, 1.0),
        use_tex=True, use_spec=True, emissive=(0.0, 0.0, 0.0),
        rim_col=(0.25, 0.30, 0.45), rim_str=0.15, alpha=1.0, env_refl=0.0,
    ):
        if use_tex and diff_tex is not None:
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, diff_tex)
        if use_spec and spec_tex is not None:
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, spec_tex)
        has_norm = (norm_tex is not None) and (norm_str > 0.001)
        if has_norm:
            GL.glActiveTexture(GL.GL_TEXTURE2)
            GL.glBindTexture(GL.GL_TEXTURE_2D, norm_tex)

        shader.set_bool("useTexture", use_tex)
        shader.set_bool("useSpecularMap", use_spec)
        shader.set_bool("useNormalMap", has_norm)
        shader.set_float("normalStrength", norm_str if has_norm else 0.0)
        shader.set_float("wrapLighting", 0.0)
        shader.set_float("envReflectivity", env_refl)
        shader.set_vec4("statusFX", 0.0, 0.0, 0.0, 0.0)
        shader.set_vec3("baseColor", *base)
        shader.set_float("specStrength", spec_str)
        shader.set_float("shininess", shininess)
        shader.set_vec2("uvScale", uv[0], uv[1])
        shader.set_vec3("emissiveColor", *emissive)
        shader.set_vec3("rimColor", *rim_col)
        shader.set_float("rimStrength", rim_str)
        shader.set_float("alpha", alpha)

    def _draw_box(self, shader, pos, scale):
        m = glm.scale(glm.translate(glm.mat4(1.0), glm.vec3(*pos)), glm.vec3(*scale))
        shader.set_mat4("model", m)
        self.cube.draw()

    def _lightning_intensity(self, time_sec: float) -> float:
        if self.stage_key not in ("the_pit", "sky_temple"):
            return 0.0
        period = 6.2 if self.stage_key == "sky_temple" else 9.5
        cyc = time_sec % period
        t0 = period - 0.90
        if t0 < cyc < t0 + 0.11 or (t0 + 0.18) < cyc < (t0 + 0.32):
            return 0.92 if self.stage_key == "sky_temple" else 0.85
        return 0.0

    def _dir_light_vector(self) -> glm.vec3:
        if self.stage_key == "dead_pool":
            return glm.normalize(glm.vec3(0.20, -0.78, 0.59))
        if self.stage_key == "frost_shrine":
            return glm.normalize(glm.vec3(-0.22, -0.74, 0.63))
        if self.stage_key == "sky_temple":
            return glm.normalize(glm.vec3(0.18, -0.75, 0.63))
        return glm.normalize(glm.vec3(0.16, -0.74, 0.65))

    def get_light_space_matrix(self) -> glm.mat4:
        """Orthographic Directional Shadow-Map Projection*View Matrix covering the entire combat bridge!"""
        l_dir = self._dir_light_vector()
        focus = glm.vec3(0.0, 0.85, -0.45)
        light_pos = focus - l_dir * 16.5
        l_view = glm.lookAt(light_pos, focus, glm.vec3(0.0, 1.0, 0.0))
        l_proj = glm.ortho(-10.5, 10.5, -5.2, 7.8, 1.0, 32.0)
        return l_proj * l_view

    def celestial_godray_source(self, time_sec: float) -> tuple[glm.vec3, tuple[float, float, float]]:
        """World-space anchor & volumetric scattering radiance for Screen-Space Crepuscular God Rays!"""
        bolt = self._lightning_intensity(time_sec)
        if self.stage_key == "dead_pool":
            return glm.vec3(-0.4, 3.6, -12.0), (0.14, 0.48, 0.18)
        if self.stage_key == "frost_shrine":
            return glm.vec3(0.0, 3.1, -12.5), (0.18, 0.42, 0.56)
        if self.stage_key == "sky_temple":
            return glm.vec3(0.0, 2.65, -11.5), (0.34 + 0.35 * bolt, 0.38 + 0.42 * bolt, 0.58 + 0.52 * bolt)
        return glm.vec3(0.0, 4.4, -15.0), (0.28 + 0.42 * bolt, 0.32 + 0.48 * bolt, 0.50 + 0.62 * bolt)

    def draw_shadow_casters(self, shadow_shader, time_sec: float):
        """Fast batched depth pass of stage columns, Torii gate, swinging hooks & rotating Raijin wheel!"""
        shadow_shader.use()
        ident = glm.mat4(1.0)
        b = self.batches[self.stage_key]
        shadow_shader.set_mat4("model", ident)
        b["stone"].draw()
        if "pillar" in b:
            b["pillar"].draw()
        if "metal" in b:
            b["metal"].draw()
        if "gold" in b:
            b["gold"].draw()
        if self.stage_key == "frost_shrine":
            b["torii"].draw()
            b["crystals"].draw()
        elif self.stage_key == "sky_temple":
            mw = glm.rotate(glm.translate(ident, glm.vec3(0.0, 2.65, -3.15)), math.radians(time_sec * 18.0), glm.vec3(0.0, 0.0, 1.0))
            shadow_shader.set_mat4("model", mw)
            b["raijin"].draw()
        elif self.stage_key == "dead_pool":
            for hi, hx in enumerate((-6.0, -3.6, -1.45, 1.45, 3.6, 6.0)):
                hz = -2.05 if hi % 2 == 0 else -2.95
                sway_ang = math.radians(8.5 * math.sin(time_sec * 1.55 + hi * 1.25))
                mh = glm.rotate(glm.translate(ident, glm.vec3(hx, 4.65, hz)), sway_ang, glm.vec3(0.0, 0.0, 1.0))
                shadow_shader.set_mat4("model", mh)
                b["hook"].draw()

    def setup_lights(self, shader, time_sec, extra_lights=None, finish_him=False):
        shader.use()
        shader.set_float("shaderTime", time_sec)
        GL.glActiveTexture(GL.GL_TEXTURE4)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, self.cubemaps[self.stage_key])
        GL.glActiveTexture(GL.GL_TEXTURE0)

        bolt = self._lightning_intensity(time_sec)
        d_vec = self._dir_light_vector()

        if finish_him:
            shader.set_vec3("dirLight.direction", d_vec.x, d_vec.y, d_vec.z)
            shader.set_vec3("dirLight.ambient", 0.22, 0.09, 0.11)
            shader.set_vec3("dirLight.diffuse", 0.62, 0.22, 0.25)
            shader.set_vec3("dirLight.specular", 0.88, 0.35, 0.35)
            shader.set_vec3("underLightColor", 0.32, 0.04, 0.05)
            shader.set_vec3("fogColor", 0.10, 0.02, 0.03)
            shader.set_float("fogDensity", 0.022)
        elif self.stage_key == "dead_pool":
            acid_p = 0.85 + 0.15 * math.sin(time_sec * 3.8)
            shader.set_vec3("dirLight.direction", d_vec.x, d_vec.y, d_vec.z)
            shader.set_vec3("dirLight.ambient", 0.12, 0.21, 0.13)
            shader.set_vec3("dirLight.diffuse", 0.38, 0.66, 0.40)
            shader.set_vec3("dirLight.specular", 0.56, 0.96, 0.58)
            shader.set_vec3("underLightColor", 0.10 * acid_p, 0.48 * acid_p, 0.14 * acid_p)
            shader.set_vec3("fogColor", 0.03, 0.10, 0.04)
            shader.set_float("fogDensity", 0.024)
        elif self.stage_key == "frost_shrine":
            shader.set_vec3("dirLight.direction", d_vec.x, d_vec.y, d_vec.z)
            shader.set_vec3("dirLight.ambient", 0.19, 0.26, 0.36)
            shader.set_vec3("dirLight.diffuse", 0.58, 0.74, 0.94)
            shader.set_vec3("dirLight.specular", 0.92, 1.05, 1.24)
            shader.set_vec3("underLightColor", 0.14, 0.38, 0.56)
            shader.set_vec3("fogColor", 0.05, 0.11, 0.19)
            shader.set_float("fogDensity", 0.019)
        elif self.stage_key == "sky_temple":
            shader.set_vec3("dirLight.direction", d_vec.x, d_vec.y, d_vec.z)
            shader.set_vec3("dirLight.ambient", 0.21 + 0.16 * bolt, 0.22 + 0.20 * bolt, 0.35 + 0.30 * bolt)
            shader.set_vec3("dirLight.diffuse", 0.66 + 0.55 * bolt, 0.65 + 0.65 * bolt, 0.92 + 0.88 * bolt)
            shader.set_vec3("dirLight.specular", 1.02 + 0.70 * bolt, 1.04 + 0.78 * bolt, 1.32 + 0.92 * bolt)
            shader.set_vec3("underLightColor", 0.22 + 0.20 * bolt, 0.28 + 0.28 * bolt, 0.52 + 0.42 * bolt)
            shader.set_vec3("fogColor", 0.08 + 0.08 * bolt, 0.10 + 0.11 * bolt, 0.22 + 0.18 * bolt)
            shader.set_float("fogDensity", 0.017)
        else:  # the_pit
            shader.set_vec3("dirLight.direction", d_vec.x, d_vec.y, d_vec.z)
            shader.set_vec3("dirLight.ambient", 0.16 + 0.15 * bolt, 0.19 + 0.18 * bolt, 0.29 + 0.28 * bolt)
            shader.set_vec3("dirLight.diffuse", 0.54 + 0.55 * bolt, 0.60 + 0.62 * bolt, 0.84 + 0.85 * bolt)
            shader.set_vec3("dirLight.specular", 0.82 + 0.70 * bolt, 0.92 + 0.75 * bolt, 1.15 + 0.90 * bolt)
            shader.set_vec3("underLightColor", 0.24, 0.12, 0.09)
            shader.set_vec3("fogColor", 0.04 + 0.08 * bolt, 0.04 + 0.09 * bolt, 0.09 + 0.16 * bolt)
            shader.set_float("fogDensity", 0.021)

        _, _, l_col = self._flame_colors()
        lights = []
        for idx, bpos in enumerate(self.BRAZIER_POSITIONS):
            flicker = (
                1.32
                + 0.24 * math.sin(time_sec * 9.5 + idx * 1.7)
                + 0.14 * math.cos(time_sec * 17.3 + idx * 2.9)
            )
            lights.append({
                "pos": (bpos.x, bpos.y + 0.35, bpos.z + 0.25),
                "color": l_col,
                "intensity": flicker,
                "linear": 0.15,
                "quadratic": 0.060,
            })

        if extra_lights:
            for el in extra_lights[:2]:
                lights.append(el)

        count = min(len(lights), 6)
        shader.set_int("numPointLights", count)
        for i in range(count):
            L = lights[i]
            prefix = f"pointLights[{i}]"
            shader.set_vec3(f"{prefix}.position", *L["pos"])
            shader.set_vec3(f"{prefix}.color", *L["color"])
            shader.set_float(f"{prefix}.intensity", L["intensity"])
            shader.set_float(f"{prefix}.linear", L.get("linear", 0.14))
            shader.set_float(f"{prefix}.quadratic", L.get("quadratic", 0.07))

    def draw_bridge_stencil_mask(self, phong_shader):
        phong_shader.use()
        self._bind_material(phong_shader, None, None, use_tex=False, use_spec=False)
        self._draw_box(phong_shader, (0.0, -0.01, 0.0), (19.5, 0.02, 3.56))

    def draw_reflected_props(self, phong_shader, time_sec):
        phong_shader.use()
        ident = glm.mat4(1.0)
        b = self.batches[self.stage_key]
        if self.stage_key == "frost_shrine":
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.72, 0.12, 0.12), spec_str=1.3, shininess=52.0
            )
            phong_shader.set_mat4("model", ident)
            b["torii"].draw()
        elif self.stage_key == "sky_temple":
            self._bind_material(
                phong_shader, self.sky_m_diff, self.sky_m_spec, None, 0.0,
                base=(1.0, 1.0, 1.0), spec_str=1.3, shininess=54.0, uv=(1.0, 2.0)
            )
            phong_shader.set_mat4("model", ident)
            b["refl"].draw()
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.92, 0.74, 0.25), spec_str=1.8, shininess=82.0, emissive=(0.18, 0.14, 0.04)
            )
            mw = glm.rotate(glm.translate(ident, glm.vec3(0.0, 2.65, -3.15)), math.radians(time_sec * 18.0), glm.vec3(0.0, 0.0, 1.0))
            phong_shader.set_mat4("model", mw)
            b["raijin"].draw()
        else:
            p_tex = self.dp_diff if self.stage_key == "dead_pool" else self.pillar_diff
            p_spc = self.dp_spec if self.stage_key == "dead_pool" else self.pillar_spec
            self._bind_material(
                phong_shader, p_tex, p_spc, None, 0.0,
                base=(1.0, 1.0, 1.0), spec_str=1.2, shininess=48.0, uv=(1.0, 2.5)
            )
            phong_shader.set_mat4("model", ident)
            b["refl"].draw()

        self._draw_brazier_flames(phong_shader, time_sec)
        phong_shader.set_vec3("emissiveColor", 0.0, 0.0, 0.0)

    def _draw_brazier_flames(self, phong_shader, time_sec: float):
        """Multi-layered turbulent 3D HDR fire plumes (coal bed + hot core + 3 flickering tongues)."""
        ident = glm.mat4(1.0)
        outer_em, core_em, _ = self._flame_colors()
        self._bind_material(
            phong_shader, None, None, use_tex=False, use_spec=False,
            base=(0.05, 0.04, 0.04), spec_str=0.0, emissive=outer_em, rim_str=0.0
        )
        for idx, bpos in enumerate(self.BRAZIER_POSITIONS):
            ph = idx * 1.9
            sway_x = 0.045 * math.sin(time_sec * 8.5 + ph)
            # Glowing ember bed + bright teardrop inner core
            phong_shader.set_vec3("emissiveColor", *core_em)
            m_core = glm.scale(
                glm.translate(ident, glm.vec3(bpos.x + sway_x * 0.4, 1.98, bpos.z)),
                glm.vec3(0.32, 0.42 + 0.06 * math.sin(time_sec * 15.0 + ph), 0.32),
            )
            phong_shader.set_mat4("model", m_core)
            self.sphere.draw()

            # 3 swirling outer flame tongues at offset angles so fire looks organic & volumetric!
            phong_shader.set_vec3("emissiveColor", *outer_em)
            for ti, (ox, oz, base_tilt) in enumerate(((-0.08, 0.03, 9.0), (0.08, -0.03, -9.0), (0.0, 0.05, 0.0))):
                flick = math.sin(time_sec * (11.0 + ti * 2.7) + ph + ti * 1.6)
                h_sc = 0.56 + 0.16 * flick
                w_sc = 0.24 + 0.04 * math.cos(time_sec * 9.0 + ti)
                mt = glm.translate(ident, glm.vec3(bpos.x + ox + sway_x, 2.08 + h_sc * 0.22, bpos.z + oz))
                mt = glm.rotate(mt, math.radians(base_tilt + 7.5 * flick), glm.vec3(0.0, 0.0, 1.0))
                mt = glm.scale(mt, glm.vec3(w_sc, h_sc, w_sc))
                phong_shader.set_mat4("model", mt)
                self.cone.draw()

    def draw_bridge_surface(self, phong_shader, blend_reflection=True):
        phong_shader.use()
        d_tex, s_tex, n_tex = self._deck_textures()
        deck_alpha = self.stage_info["deck_alpha"] if blend_reflection else 1.0
        if blend_reflection:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

        spec_val = 2.05 if self.stage_key == "frost_shrine" else 1.55
        shiny_val = 88.0 if self.stage_key == "frost_shrine" else 64.0
        env_r = 0.32 if self.stage_key == "frost_shrine" else (0.24 if self.stage_key == "sky_temple" else 0.16)
        self._bind_material(
            phong_shader, d_tex, s_tex, n_tex, norm_str=1.15,
            base=(1.0, 1.0, 1.0), spec_str=spec_val, shininess=shiny_val,
            uv=(7.5, 1.8), alpha=deck_alpha, env_refl=env_r
        )
        self._draw_box(phong_shader, (0.0, -0.02, 0.0), (19.5, 0.04, 3.60))

        if blend_reflection:
            GL.glDisable(GL.GL_BLEND)

    def draw(self, phong_shader, time_sec, skip_top_surface=False):
        phong_shader.use()
        ident = glm.mat4(1.0)
        d_tex, s_tex, n_tex = self._deck_textures()
        b = self.batches[self.stage_key]

        if not skip_top_surface:
            self.draw_bridge_surface(phong_shader, blend_reflection=False)

        # Solid lower bridge slab
        self._bind_material(
            phong_shader, d_tex, s_tex, n_tex, norm_str=1.05,
            base=(0.84, 0.86, 0.92), spec_str=1.2, shininess=46.0, uv=(8.0, 1.5)
        )
        self._draw_box(phong_shader, (0.0, -0.31, 0.0), (19.5, 0.54, 4.12))

        # =====================================================================
        # STAGE-SPECIFIC ARCHITECTURE & ANIMATED ENVIRONMENTAL HAZARDS
        # =====================================================================
        if self.stage_key == "the_pit":
            self._bind_material(
                phong_shader, self.stone_diff, self.stone_spec, self.stone_norm, norm_str=1.0,
                base=(0.45, 0.44, 0.52), spec_str=0.95, shininess=34.0, uv=(12.0, 8.0)
            )
            self._draw_box(phong_shader, (0.0, -8.3, -1.0), (28.0, 0.6, 16.0))

            self._bind_material(
                phong_shader, self.stone_diff, self.stone_spec, self.stone_norm, norm_str=1.1,
                base=(0.86, 0.84, 0.90), spec_str=1.35, shininess=50.0, uv=(1.5, 1.5)
            )
            phong_shader.set_mat4("model", ident)
            b["stone"].draw()

            self._bind_material(
                phong_shader, self.pillar_diff, self.pillar_spec, self.pillar_norm, norm_str=1.25,
                base=(1.0, 1.0, 1.0), spec_str=1.55, shininess=60.0, uv=(1.0, 2.5)
            )
            phong_shader.set_mat4("model", ident)
            b["pillar"].draw()

            self._bind_material(
                phong_shader, self.metal_diff, self.metal_spec,
                base=(0.64, 0.66, 0.74), spec_str=2.1, shininess=92.0,
                rim_col=(0.55, 0.65, 0.90), rim_str=0.28
            )
            phong_shader.set_mat4("model", ident)
            b["metal"].draw()

            # 6 Circling 3D Winged Shadow Gargoyles / Chasm Bats gliding through the moonlight!
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.06, 0.06, 0.10), spec_str=0.4, rim_col=(0.45, 0.55, 0.85), rim_str=0.35
            )
            for bi in range(6):
                b_ph = time_sec * (0.65 + 0.08 * bi) + bi * 1.4
                bx_p = 7.5 * math.sin(b_ph)
                by_p = 3.1 + 1.1 * math.sin(b_ph * 2.0 + bi)
                bz_p = -5.6 - 2.2 * math.cos(b_ph)
                flap = 34.0 * math.sin(time_sec * 11.5 + bi * 1.9)
                m_bat = glm.translate(ident, glm.vec3(bx_p, by_p, bz_p))
                for w_side in (-1.0, 1.0):
                    mw_b = glm.rotate(m_bat, math.radians(w_side * flap), glm.vec3(0.0, 0.0, 1.0))
                    mw_b = glm.translate(mw_b, glm.vec3(w_side * 0.18, 0.0, 0.0))
                    mw_b = glm.scale(mw_b, glm.vec3(0.36, 0.03, 0.14))
                    phong_shader.set_mat4("model", mw_b)
                    self.cube.draw()

        elif self.stage_key == "dead_pool":
            # Dungeon masonry + pillars + iron grates
            self._bind_material(
                phong_shader, self.dp_diff, self.dp_spec, self.dp_norm, norm_str=1.15,
                base=(0.88, 0.92, 0.86), spec_str=1.35, shininess=50.0, uv=(1.8, 1.8)
            )
            phong_shader.set_mat4("model", ident)
            b["stone"].draw()
            b["pillar"].draw()

            self._bind_material(
                phong_shader, self.metal_diff, self.metal_spec,
                base=(0.48, 0.50, 0.46), spec_str=1.95, shininess=84.0,
                rim_col=(0.30, 0.95, 0.35), rim_str=0.25
            )
            phong_shader.set_mat4("model", ident)
            b["metal"].draw()

            # 6 Pendulum-Swinging 3D Overhead Iron Chains & Meat-Hooks + Rotating Foundry Gears!
            hook_tips = []
            for hi, hx in enumerate((-6.0, -3.6, -1.45, 1.45, 3.6, 6.0)):
                hz = -2.05 if hi % 2 == 0 else -2.95
                sway_ang = math.radians(8.5 * math.sin(time_sec * 1.55 + hi * 1.25))
                mh = glm.translate(ident, glm.vec3(hx, 4.65, hz))
                mh = glm.rotate(mh, sway_ang, glm.vec3(0.0, 0.0, 1.0))
                phong_shader.set_mat4("model", mh)
                b["hook"].draw()
                hook_tips.append((hx + 2.55 * math.sin(sway_ang), 4.65 - 2.55 * math.cos(sway_ang), hz))

            for gi, gx_w in enumerate((-5.65, 5.65)):
                mg = glm.translate(ident, glm.vec3(gx_w, 2.55, -3.55))
                mg = glm.rotate(mg, math.radians(time_sec * (24.0 if gi == 0 else -24.0)), glm.vec3(0.0, 0.0, 1.0))
                phong_shader.set_mat4("model", mg)
                b["gear"].draw()

            # Boiling HDR Emerald Acid Moat surrounding & beneath the bridge (y = -1.15)!
            acid_pulse = 0.90 + 0.10 * math.sin(time_sec * 3.8)
            self._bind_material(
                phong_shader, self.dp_diff, self.dp_spec, self.dp_norm, norm_str=0.65,
                base=(0.14, 0.62, 0.16), spec_str=1.85, shininess=78.0, uv=(9.0, 5.0),
                emissive=(0.20 * acid_pulse, 1.32 * acid_pulse, 0.24 * acid_pulse),
                rim_col=(0.45, 1.0, 0.45), rim_str=0.35
            )
            bob_y = 0.04 * math.sin(time_sec * 2.4)
            self._draw_box(phong_shader, (0.0, -1.18 + bob_y, 0.2), (28.0, 0.25, 17.5))

            # Rising 3D Buoyant Glowing Acid Bubbles & Popping Globules!
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.25, 0.88, 0.25), spec_str=2.0, shininess=96.0,
                emissive=(0.55, 1.80, 0.42), rim_str=0.0
            )
            for ab in self.acid_bubbles:
                t_b = ((time_sec * ab["speed"] + ab["phase"]) % 1.8) / 1.8
                by = -1.10 + bob_y + 0.48 * t_b
                rad = ab["max_r"] * math.sin(t_b * math.pi)
                # Bias half the bubbles into the visible foreground/background moat bands!
                az = (2.35 + abs(ab["z"]) * 0.42) if ab["phase"] < 4.0 else (-2.35 - abs(ab["z"]) * 0.35)
                mb = glm.scale(glm.translate(ident, glm.vec3(ab["x"], by, az)), glm.vec3(rad, rad * 0.85, rad))
                phong_shader.set_mat4("model", mb)
                self.sphere.draw()

            # Dripping Corrosive Acid Droplets falling from the 6 Swinging Meat-Hooks!
            for hi, (htx, hty, htz) in enumerate(hook_tips):
                drip_u = ((time_sec * 0.85 + hi * 0.37) % 1.0)
                dy_p = hty - (hty + 1.10) * (drip_u * drip_u)
                md = glm.scale(glm.translate(ident, glm.vec3(htx, dy_p, htz)), glm.vec3(0.065, 0.13, 0.065))
                phong_shader.set_mat4("model", md)
                self.sphere.draw()

        elif self.stage_key == "sky_temple":
            # Imperial white-violet marble pillars, obelisks & golden Raijin Taiko Thunder-Drum Halo!
            self._bind_material(
                phong_shader, self.sky_m_diff, self.sky_m_spec, self.sky_m_norm, norm_str=1.15,
                base=(0.96, 0.96, 1.0), spec_str=1.55, shininess=66.0, uv=(1.6, 1.6)
            )
            phong_shader.set_mat4("model", ident)
            b["stone"].draw()
            b["pillar"].draw()

            self._bind_material(
                phong_shader, self.metal_diff, self.metal_spec,
                base=(0.95, 0.76, 0.28), spec_str=2.15, shininess=92.0,
                emissive=(0.12, 0.09, 0.02), rim_col=(0.55, 0.85, 1.0), rim_str=0.32, env_refl=0.52
            )
            phong_shader.set_mat4("model", ident)
            b["gold"].draw()

            mw = glm.rotate(glm.translate(ident, glm.vec3(0.0, 2.65, -3.15)), math.radians(time_sec * 18.0), glm.vec3(0.0, 0.0, 1.0))
            phong_shader.set_mat4("model", mw)
            b["raijin"].draw()

            # Counter-rotating inner sacred ring + 2 Levitating 3D Cloud-Sanctuary Floating Islands!
            mw_in = glm.scale(glm.rotate(glm.translate(ident, glm.vec3(0.0, 2.65, -3.10)), math.radians(-time_sec * 34.0), glm.vec3(0.0, 0.0, 1.0)), glm.vec3(0.54, 0.54, 1.0))
            phong_shader.set_mat4("model", mw_in)
            b["raijin"].draw()

            self._bind_material(
                phong_shader, self.sky_m_diff, self.sky_m_spec, self.sky_m_norm, norm_str=1.0,
                base=(0.90, 0.92, 1.0), spec_str=1.35, shininess=56.0, uv=(1.2, 1.2)
            )
            for si_idx, ix_f in enumerate((-7.4, 7.4)):
                bob_isl = 0.24 * math.sin(time_sec * 1.15 + si_idx * 2.4)
                m_isl = glm.translate(ident, glm.vec3(ix_f, 1.45 + bob_isl, -6.4))
                phong_shader.set_mat4("model", glm.scale(m_isl, glm.vec3(2.1, 0.42, 1.8)))
                self.bevel_box.draw()
                phong_shader.set_mat4("model", glm.scale(glm.translate(m_isl, glm.vec3(0.0, -0.58, 0.0)), glm.vec3(1.45, 1.1, 1.45)))
                self.cone.draw()
                phong_shader.set_mat4("model", glm.scale(glm.translate(m_isl, glm.vec3(0.0, 0.85, 0.0)), glm.vec3(0.45, 1.35, 0.45)))
                self.cylinder.draw()

            # Glowing HDR Electro-Orbs atop Twin Obelisks + Live 3D Jagged Tesla Lightning Arcs!
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.6, 0.9, 1.0), spec_str=0.0, emissive=(0.85, 1.65, 2.35), rim_str=0.0
            )
            for ox in (-4.6, 4.6):
                mo = glm.scale(glm.translate(ident, glm.vec3(ox, 5.12, -2.65)), glm.vec3(0.36, 0.36, 0.36))
                phong_shader.set_mat4("model", mo)
                self.sphere.draw()

            # Procedural 8-segment 3D Lightning Arcs snapping from both Obelisks into the Raijin Halo!
            q_tick = int(time_sec * 16.0)
            for side_idx, ox in enumerate((-4.6, 4.6)):
                p_prev = glm.vec3(ox, 5.12, -2.65)
                p_end = glm.vec3(side_idx * 3.1 - 1.55, 2.85, -3.10)
                for seg in range(1, 8):
                    u_s = seg / 7.0
                    base_pt = p_prev * 0.0 + (glm.vec3(ox, 5.12, -2.65) * (1.0 - u_s) + p_end * u_s)
                    if seg < 7:
                        jit_y = 0.28 * math.sin(q_tick * 3.7 + seg * 2.3 + side_idx * 4.1)
                        jit_z = 0.16 * math.cos(q_tick * 5.1 + seg * 1.9 + side_idx)
                        base_pt = base_pt + glm.vec3(0.0, jit_y, jit_z)
                    diff = base_pt - p_prev
                    seg_len = max(0.04, float(glm.length(diff)))
                    mid = (p_prev + base_pt) * 0.5
                    ang_z = math.atan2(float(diff.y), float(diff.x)) - math.pi * 0.5
                    mb = glm.translate(ident, mid)
                    mb = glm.rotate(mb, ang_z, glm.vec3(0.0, 0.0, 1.0))
                    mb = glm.scale(mb, glm.vec3(0.055, seg_len, 0.055))
                    phong_shader.set_mat4("model", mb)
                    self.cylinder.draw()
                    p_prev = base_pt

        else:  # frost_shrine
            # Frozen ravine floor + snow-drifted jade masonry
            self._bind_material(
                phong_shader, self.ice_diff, self.ice_spec, self.ice_norm, norm_str=1.0,
                base=(0.65, 0.80, 0.95), spec_str=1.4, shininess=64.0, uv=(10.0, 7.0)
            )
            self._draw_box(phong_shader, (0.0, -7.1, -1.0), (28.0, 0.6, 16.0))

            self._bind_material(
                phong_shader, self.ice_diff, self.ice_spec, self.ice_norm, norm_str=1.15,
                base=(0.92, 0.96, 1.0), spec_str=1.5, shininess=68.0, uv=(1.6, 1.6)
            )
            phong_shader.set_mat4("model", ident)
            b["stone"].draw()

            # Crimson-Lacquer & Gold Lin Kuei Torii Pagoda Gate
            self._bind_material(
                phong_shader, self.pillar_diff, self.pillar_spec, self.pillar_norm, norm_str=0.9,
                base=(0.86, 0.16, 0.16), spec_str=1.55, shininess=64.0, uv=(1.0, 2.0),
                rim_col=(0.45, 0.88, 1.0), rim_str=0.25
            )
            phong_shader.set_mat4("model", ident)
            b["torii"].draw()

            self._bind_material(
                phong_shader, self.metal_diff, self.metal_spec,
                base=(0.72, 0.82, 0.94), spec_str=2.0, shininess=90.0
            )
            phong_shader.set_mat4("model", ident)
            b["metal"].draw()

            # 4 Floating 3D Glowing Cryo-Lotus Shrine Lanterns bobbing behind the Torii Gate!
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.55, 0.92, 1.0), spec_str=1.8, emissive=(0.42, 1.35, 1.85), rim_str=0.0
            )
            for li_idx, lx_p in enumerate((-6.2, -2.1, 2.1, 6.2)):
                ly_p = 1.95 + 0.22 * math.sin(time_sec * 1.6 + li_idx * 1.5)
                lz_p = -4.65 - 0.45 * math.cos(time_sec * 1.1 + li_idx)
                ml = glm.rotate(glm.translate(ident, glm.vec3(lx_p, ly_p, lz_p)), time_sec * 1.2 + li_idx, glm.vec3(0.0, 1.0, 0.0))
                phong_shader.set_mat4("model", glm.scale(ml, glm.vec3(0.24, 0.34, 0.24)))
                self.bevel_box.draw()

        # Foreground 3D Bridge Parallax Rune Gems (z = +1.93) giving real multi-plane 3D depth!
        _, fg_em, _ = self._flame_colors()
        self._bind_material(
            phong_shader, None, None, use_tex=False, use_spec=False,
            base=(0.2, 0.2, 0.25), spec_str=0.0, emissive=(fg_em[0] * 0.72, fg_em[1] * 0.72, fg_em[2] * 0.72)
        )
        for fx_b in (-8.2, -5.0, 5.0, 8.2):
            mfg = glm.scale(glm.translate(ident, glm.vec3(fx_b, 0.38, 1.93)), glm.vec3(0.11, 0.14, 0.11))
            phong_shader.set_mat4("model", mfg)
            self.sphere.draw()

        # =====================================================================
        # BRAZIER HDR FLAMES & STAGE ATMOSPHERIC WEATHER / MIST
        # =====================================================================
        _, core_em, _ = self._flame_colors()
        self._draw_brazier_flames(phong_shader, time_sec)

        # Rising HDR Brazier Embers (tinted to match Fire / Soul-Acid / Cryo-Frost!)
        phong_shader.set_vec3("baseColor", 0.0, 0.0, 0.0)
        phong_shader.set_vec3("emissiveColor", *core_em)
        for e in self.embers:
            life = ((time_sec * e["speed"] + e["phase"]) % 2.6) / 2.6
            ex = e["origin"].x + math.sin(time_sec * 3.0 + e["phase"]) * 0.18 + e["drift_x"] * life
            ey = e["origin"].y + 0.25 + life * 2.6
            ez = e["origin"].z + e["drift_z"] * life
            size = 0.046 * (1.0 - 0.65 * life)
            self._draw_box(phong_shader, (ex, ey, ez), (size, size, size))

        # Translucent Stage Immersion Layer (Crystal Ice Spires + Blizzard Snow OR Chasm Mist!)
        if self.stage_key == "frost_shrine":
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            self._bind_material(
                phong_shader, self.ice_diff, self.ice_spec, None, 0.0,
                base=(0.48, 0.90, 1.0), spec_str=2.2, shininess=96.0,
                emissive=(0.12, 0.42, 0.68), rim_col=(0.65, 0.98, 1.0), rim_str=0.65, alpha=0.72, env_refl=0.55
            )
            phong_shader.set_mat4("model", ident)
            b["crystals"].draw()

            # 96 Wind-Swept 3D Blizzard Snowflakes!
            GL.glDepthMask(GL.GL_FALSE)
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.9, 0.96, 1.0), spec_str=0.0, emissive=(0.85, 0.95, 1.15), alpha=0.78
            )
            for sf in self.snowflakes:
                sx = ((sf["x0"] + time_sec * sf["wind_x"] + 11.0) % 22.0) - 11.0
                sy = 6.8 - ((sf["y0"] + time_sec * sf["speed_y"]) % 7.2)
                sz = sf["z0"] + 0.25 * math.sin(time_sec * 2.4 + sf["phase"])
                s = sf["size"]
                self._draw_box(phong_shader, (sx, sy, sz), (s * 1.4, s, s))
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

        elif self.stage_key == "dead_pool":
            # Glowing Toxic Emerald Acid Fumes drifting above the boiling vat!
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.14, 0.55, 0.18), spec_str=0.0, emissive=(0.10, 0.42, 0.12), alpha=0.14
            )
            for mi, my in enumerate((-0.78, -0.42)):
                mx = 1.8 * math.sin(time_sec * 0.48 + mi * 2.2)
                m = glm.scale(glm.translate(ident, glm.vec3(mx, my, -0.6)), glm.vec3(22.0, 1.0, 12.0))
                phong_shader.set_mat4("model", m)
                self.disc.draw()
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

        elif self.stage_key == "sky_temple":
            # Swirling Electrified Sea-of-Clouds Layers + Diagonal High-Altitude Storm Rain!
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.24, 0.30, 0.52), spec_str=0.0, emissive=(0.10, 0.18, 0.36), alpha=0.22
            )
            for mi, my in enumerate((-1.45, -2.95)):
                mx = 2.2 * math.sin(time_sec * 0.42 + mi * 2.1)
                m = glm.scale(glm.translate(ident, glm.vec3(mx, my, -0.8)), glm.vec3(24.0, 1.0, 14.0))
                phong_shader.set_mat4("model", m)
                self.disc.draw()

            # Diagonal Wind-Driven Rain Streaks!
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.75, 0.88, 1.0), spec_str=0.0, emissive=(0.55, 0.80, 1.25), alpha=0.52
            )
            for sf in self.snowflakes:
                rx = ((sf["x0"] + time_sec * 3.8 + 11.0) % 22.0) - 11.0
                ry = 6.8 - ((sf["y0"] + time_sec * (sf["speed_y"] * 5.2)) % 7.5)
                rz = sf["z0"]
                mr = glm.translate(ident, glm.vec3(rx, ry, rz))
                mr = glm.rotate(mr, math.radians(-18.0), glm.vec3(0.0, 0.0, 1.0))
                mr = glm.scale(mr, glm.vec3(0.014, 0.28, 0.014))
                phong_shader.set_mat4("model", mr)
                self.cube.draw()
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

        elif self.stage_key == "the_pit":
            # Drifting Moonlit Chasm Mist Layers floating beneath the bridge!
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_FALSE)
            self._bind_material(
                phong_shader, None, None, use_tex=False, use_spec=False,
                base=(0.22, 0.26, 0.42), spec_str=0.0, emissive=(0.06, 0.08, 0.16), alpha=0.16
            )
            for mi, my in enumerate((-2.3, -4.4)):
                mx = 1.6 * math.sin(time_sec * 0.35 + mi * 2.0)
                m = glm.scale(glm.translate(ident, glm.vec3(mx, my, -1.2)), glm.vec3(22.0, 1.0, 11.0))
                phong_shader.set_mat4("model", m)
                self.disc.draw()
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_BLEND)

        phong_shader.set_float("alpha", 1.0)
        phong_shader.set_vec3("emissiveColor", 0.0, 0.0, 0.0)
        phong_shader.set_bool("useNormalMap", False)

    def draw_contact_shadows(self, phong_shader, fighters):
        phong_shader.use()
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)

        self._bind_material(
            phong_shader, None, None, use_tex=False, use_spec=False,
            base=(0.01, 0.01, 0.02), spec_str=0.0, rim_str=0.0
        )
        for f in fighters:
            if f.pit_falling or f.y < -0.2:
                continue
            h = max(0.0, f.y - self.GROUND_Y)
            atten = 1.0 / (1.0 + h * 0.85)
            spread = 1.0 + h * 0.32

            for rad_x, rad_z, base_a in ((1.05, 0.68, 0.26), (0.68, 0.44, 0.36)):
                phong_shader.set_float("alpha", base_a * atten)
                m = glm.scale(glm.translate(glm.mat4(1.0), glm.vec3(f.x, self.GROUND_Y + 0.003, f.z)), glm.vec3(rad_x * spread, 1.0, rad_z * spread))
                phong_shader.set_mat4("model", m)
                self.disc.draw()

            for foot_key in ("lead_foot", "rear_foot"):
                fp = f.limb_world_pos.get(foot_key)
                if fp is not None and fp.y < 0.45:
                    f_att = max(0.0, 1.0 - fp.y * 2.1)
                    phong_shader.set_float("alpha", 0.42 * f_att)
                    mf = glm.scale(glm.translate(glm.mat4(1.0), glm.vec3(float(fp.x), self.GROUND_Y + 0.004, float(fp.z))), glm.vec3(0.36, 1.0, 0.24))
                    phong_shader.set_mat4("model", mf)
                    self.disc.draw()

        phong_shader.set_float("alpha", 1.0)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)

    def draw_skybox(self, sky_shader, view, proj, finish_him=False, time_sec=0.0):
        GL.glDepthFunc(GL.GL_LEQUAL)
        sky_shader.use()
        sky_shader.set_mat4("view", view)
        sky_shader.set_mat4("projection", proj)
        bolt = self._lightning_intensity(time_sec)
        if finish_him:
            sky_shader.set_vec3("skyTint", 1.28, 0.42, 0.46)
        elif bolt > 0.0:
            sky_shader.set_vec3("skyTint", 1.65, 1.75, 2.05)
        else:
            sky_shader.set_vec3("skyTint", 1.0, 1.0, 1.0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, self.cubemaps[self.stage_key])
        GL.glBindVertexArray(self.sky_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 36)
        GL.glDepthFunc(GL.GL_LESS)
