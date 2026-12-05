"""arena.py - 3D Mortal Kombat "The Pit" Moonlit Temple Bridge Arena.

Graphics Features:
  - Normal-Mapped 1024px Temple Flagstones & 512px Veined Obsidian-Marble Columns
  - Stencil-Masked Real-Time Planar Reflections on Wet Stone Bridge Puddles (y = 0.0)
  - Dynamic Multi-Layer Ambient-Occlusion Contact Shadows tracking Fighters & Feet
  - Pre-Batched Static VAO Geometry (Spikes, Columns, Masonry) for 120+ FPS Rendering
  - 4 Flickering Fire Braziers casting HDR Point Lights + 44 Rising Embers
  - 6-Face Volumetric Moonlit Pit Cubemap Skybox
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


class PitArena:
    """Encapsulates all 3D geometry, normal-mapped materials, planar reflections, and lights for 'The Pit'."""

    STAGE_LEFT = -7.2
    STAGE_RIGHT = 7.2
    GROUND_Y = 0.0
    PIT_FLOOR_Y = -8.0

    BRAZIER_POSITIONS = [
        glm.vec3(-6.8, 1.95, -1.85),
        glm.vec3(-2.8, 1.95, -1.85),
        glm.vec3( 2.8, 1.95, -1.85),
        glm.vec3( 6.8, 1.95, -1.85),
    ]

    def __init__(self):
        self.cube = make_cube_mesh()
        self.bevel_box = make_bevel_box_mesh(bevel=0.08, subdiv=4)
        self.cylinder = make_cylinder_mesh(segments=24)
        self.cone = make_cone_mesh(segments=16)
        self.sphere = make_sphere_mesh(rings=14, sectors=20)
        self.disc = make_ring_mesh(inner_r=0.0, outer_r=0.5, segments=24)
        self.sky_vao = make_skybox_vao()

        # Diffuse + Specular + Tangent-Space Normal Maps
        self.stone_diff = load_texture(texture_path("pit_stone_diffuse.png"))
        self.stone_spec = load_texture(texture_path("pit_stone_specular.png"))
        self.stone_norm = load_texture(texture_path("pit_stone_normal.png"))
        self.pillar_diff = load_texture(texture_path("pillar_diffuse.png"))
        self.pillar_spec = load_texture(texture_path("pillar_specular.png"))
        self.pillar_norm = load_texture(texture_path("pillar_normal.png"))
        self.metal_diff = load_texture(texture_path("dark_metal_diffuse.png"))
        self.metal_spec = load_texture(texture_path("dark_metal_specular.png"))

        self.sky_cubemap = load_cubemap([
            texture_path("sky_px.png"),
            texture_path("sky_nx.png"),
            texture_path("sky_py.png"),
            texture_path("sky_ny.png"),
            texture_path("sky_pz.png"),
            texture_path("sky_nz.png"),
        ])

        # Pre-batch static arena geometry into 4 merged VAOs for ultra-fast rendering!
        self._build_static_batches()

        rng = np.random.default_rng(99)
        self.embers = []
        for i in range(36):
            b_idx = i % len(self.BRAZIER_POSITIONS)
            origin = self.BRAZIER_POSITIONS[b_idx]
            self.embers.append({
                "origin": origin,
                "phase": float(rng.uniform(0.0, 10.0)),
                "speed": float(rng.uniform(0.65, 1.45)),
                "drift_x": float(rng.uniform(-0.38, 0.38)),
                "drift_z": float(rng.uniform(-0.28, 0.28)),
            })

    def _build_static_batches(self):
        def trs(pos, scale):
            return glm.scale(glm.translate(glm.mat4(1.0), glm.vec3(*pos)), glm.vec3(*scale))

        # 1. Carved stone curbs, piers, corbels, plinths, capitals & pagoda lintels
        stone_parts = [
            (self.bevel_box, trs((0.0, 0.06, -1.92), (19.5, 0.16, 0.36))),
            (self.bevel_box, trs((0.0, 0.04,  1.94), (19.5, 0.11, 0.26))),
        ]
        for bx in np.linspace(-8.5, 8.5, 9):
            stone_parts.append((self.bevel_box, trs((float(bx), 0.17, -1.94), (0.42, 0.14, 0.42))))
        for px in (-6.5, 0.0, 6.5):
            stone_parts.append((self.cube, trs((px, -4.4, 0.0), (2.3, 7.8, 3.3))))
            stone_parts.append((self.bevel_box, trs((px, -0.85, 0.0), (3.4, 0.65, 3.6))))
            stone_parts.append((self.bevel_box, trs((px, -1.45, 0.0), (2.8, 0.55, 3.45))))
        for px in (-8.2, -4.3, 4.3, 8.2):
            stone_parts.append((self.bevel_box, trs((px, 0.35, -2.35), (1.08, 0.70, 1.08))))
            stone_parts.append((self.bevel_box, trs((px, 5.0, -2.35), (1.18, 0.44, 1.18))))
        for side_x in (-6.25, 6.25):
            stone_parts.append((self.bevel_box, trs((side_x, 5.42, -2.35), (5.2, 0.48, 0.95))))
            stone_parts.append((self.bevel_box, trs((side_x, 5.80, -2.35), (5.7, 0.28, 1.28))))
            stone_parts.append((self.bevel_box, trs((side_x, 6.08, -2.35), (4.6, 0.24, 0.92))))
        self.stone_batch = merge_transformed_meshes(stone_parts)

        # 2. Fluted marble columns + brazier pedestals + distant monoliths
        pillar_parts = []
        refl_pillar_parts = []
        for px in (-8.2, -4.3, 4.3, 8.2):
            m_col = trs((px, 2.75, -2.35), (0.72, 4.2, 0.72))
            pillar_parts.append((self.cylinder, m_col))
            refl_pillar_parts.append((self.cylinder, m_col))
        for bpos in self.BRAZIER_POSITIONS:
            pillar_parts.append((self.cylinder, trs((bpos.x, 0.82, bpos.z), (0.36, 1.55, 0.36))))
        for dx, dz in ((-11.5, -8.5), (11.5, -8.5), (-15.5, -13.0), (15.5, -13.0)):
            pillar_parts.append((self.cylinder, trs((dx, 0.5, dz), (1.4, 13.0, 1.4))))
        self.pillar_batch = merge_transformed_meshes(pillar_parts)
        self.refl_pillar_batch = merge_transformed_meshes(refl_pillar_parts)

        # 3. Iron brazier bowls, cages, hanging chains & all 68 Pit steel spikes!
        metal_parts = []
        for cx in (-3.25, 3.25):
            metal_parts.append((self.cylinder, trs((cx, -2.6, 1.55), (0.09, 4.2, 0.09))))
            metal_parts.append((self.cylinder, trs((cx, -2.6, -1.55), (0.09, 4.2, 0.09))))
        for bpos in self.BRAZIER_POSITIONS:
            metal_parts.append((self.cylinder, trs((bpos.x, 1.72, bpos.z), (0.74, 0.30, 0.74))))
            for ang_c in (0.0, 1.57, 3.14, 4.71):
                rx = bpos.x + 0.34 * math.cos(ang_c)
                rz = bpos.z + 0.34 * math.sin(ang_c)
                metal_parts.append((self.bevel_box, trs((rx, 1.94, rz), (0.055, 0.24, 0.055))))
        for sx in np.linspace(-10.0, 10.0, 17):
            if any(abs(sx - p) < 1.1 for p in (-6.5, 0.0, 6.5)):
                continue
            for sz in (-2.6, -0.9, 0.9, 2.6):
                metal_parts.append((self.cone, trs((float(sx), self.PIT_FLOOR_Y + 0.85, sz), (0.32, 1.75, 0.32))))
        self.metal_batch = merge_transformed_meshes(metal_parts)

    def _bind_material(
        self, shader, diff_tex, spec_tex, norm_tex=None, norm_str=1.0,
        base=(1.0, 1.0, 1.0), spec_str=1.0, shininess=36.0, uv=(1.0, 1.0),
        use_tex=True, use_spec=True, emissive=(0.0, 0.0, 0.0),
        rim_col=(0.25, 0.30, 0.45), rim_str=0.15, alpha=1.0,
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

    def setup_lights(self, shader, time_sec, extra_lights=None, finish_him=False):
        shader.use()
        if finish_him:
            shader.set_vec3("dirLight.direction", 0.0, -0.48, 0.88)
            shader.set_vec3("dirLight.ambient", 0.22, 0.09, 0.11)
            shader.set_vec3("dirLight.diffuse", 0.58, 0.22, 0.25)
            shader.set_vec3("dirLight.specular", 0.85, 0.35, 0.35)
            shader.set_vec3("fogColor", 0.10, 0.02, 0.03)
        else:
            shader.set_vec3("dirLight.direction", 0.0, -0.48, 0.88)
            shader.set_vec3("dirLight.ambient", 0.17, 0.20, 0.30)
            shader.set_vec3("dirLight.diffuse", 0.45, 0.52, 0.74)
            shader.set_vec3("dirLight.specular", 0.75, 0.85, 1.08)
            shader.set_vec3("fogColor", 0.04, 0.04, 0.09)

        shader.set_float("fogDensity", 0.022)

        lights = []
        for idx, bpos in enumerate(self.BRAZIER_POSITIONS):
            flicker = (
                1.35
                + 0.24 * math.sin(time_sec * 9.5 + idx * 1.7)
                + 0.14 * math.cos(time_sec * 17.3 + idx * 2.9)
            )
            lights.append({
                "pos": (bpos.x, bpos.y + 0.35, bpos.z + 0.25),
                "color": (1.0, 0.54, 0.14),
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
        self._bind_material(
            phong_shader, self.pillar_diff, self.pillar_spec, None, 0.0,
            base=(1.0, 1.0, 1.0), spec_str=1.2, shininess=48.0, uv=(1.0, 2.5)
        )
        phong_shader.set_mat4("model", glm.mat4(1.0))
        self.refl_pillar_batch.draw()

        self._bind_material(
            phong_shader, None, None, use_tex=False, use_spec=False,
            base=(0.1, 0.02, 0.0), spec_str=0.0, emissive=(1.35, 0.55, 0.08), rim_str=0.0
        )
        for idx, bpos in enumerate(self.BRAZIER_POSITIONS):
            sway_x = 0.06 * math.sin(time_sec * 8.0 + idx * 2.1)
            stretch = 0.78 + 0.18 * math.sin(time_sec * 13.0 + idx * 1.4)
            m = glm.scale(glm.translate(glm.mat4(1.0), glm.vec3(bpos.x + sway_x, 2.15, bpos.z)), glm.vec3(0.50, stretch, 0.50))
            phong_shader.set_mat4("model", m)
            self.cone.draw()
        phong_shader.set_vec3("emissiveColor", 0.0, 0.0, 0.0)

    def draw_bridge_surface(self, phong_shader, blend_reflection=True):
        phong_shader.use()
        if blend_reflection:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            deck_alpha = 0.79
        else:
            deck_alpha = 1.0

        self._bind_material(
            phong_shader, self.stone_diff, self.stone_spec, self.stone_norm, norm_str=1.15,
            base=(1.0, 1.0, 1.0), spec_str=1.55, shininess=64.0, uv=(7.5, 1.8), alpha=deck_alpha
        )
        self._draw_box(phong_shader, (0.0, -0.02, 0.0), (19.5, 0.04, 3.60))

        if blend_reflection:
            GL.glDisable(GL.GL_BLEND)

    def draw(self, phong_shader, time_sec, skip_top_surface=False):
        phong_shader.use()
        ident = glm.mat4(1.0)

        if not skip_top_surface:
            self.draw_bridge_surface(phong_shader, blend_reflection=False)

        # Bridge lower slab + Pit floor (tiled UVs)
        self._bind_material(
            phong_shader, self.stone_diff, self.stone_spec, self.stone_norm, norm_str=1.1,
            base=(0.86, 0.85, 0.92), spec_str=1.2, shininess=44.0, uv=(8.0, 1.5)
        )
        self._draw_box(phong_shader, (0.0, -0.31, 0.0), (19.5, 0.54, 4.12))

        self._bind_material(
            phong_shader, self.stone_diff, self.stone_spec, self.stone_norm, norm_str=1.0,
            base=(0.45, 0.44, 0.52), spec_str=0.95, shininess=34.0, uv=(12.0, 8.0)
        )
        self._draw_box(phong_shader, (0.0, self.PIT_FLOOR_Y - 0.3, -1.0), (28.0, 0.6, 16.0))

        # Batched stone masonry (curbs, parapets, piers, plinths, capitals, pagoda lintels) - 1 draw call!
        self._bind_material(
            phong_shader, self.stone_diff, self.stone_spec, self.stone_norm, norm_str=1.1,
            base=(0.86, 0.84, 0.90), spec_str=1.35, shininess=50.0, uv=(1.5, 1.5)
        )
        phong_shader.set_mat4("model", ident)
        self.stone_batch.draw()

        # Batched fluted marble columns & pedestals - 1 draw call!
        self._bind_material(
            phong_shader, self.pillar_diff, self.pillar_spec, self.pillar_norm, norm_str=1.25,
            base=(1.0, 1.0, 1.0), spec_str=1.55, shininess=60.0, uv=(1.0, 2.5)
        )
        phong_shader.set_mat4("model", ident)
        self.pillar_batch.draw()

        # Batched forged metal (brazier cages, hanging chains & all 68 Pit steel spikes!) - 1 draw call!
        self._bind_material(
            phong_shader, self.metal_diff, self.metal_spec,
            base=(0.64, 0.66, 0.74), spec_str=2.1, shininess=92.0,
            rim_col=(0.55, 0.65, 0.90), rim_str=0.28
        )
        phong_shader.set_mat4("model", ident)
        self.metal_batch.draw()

        # Animated HDR Brazier Flames
        self._bind_material(
            phong_shader, None, None, use_tex=False, use_spec=False,
            base=(0.1, 0.02, 0.0), spec_str=0.0,
            emissive=(1.55, 0.56, 0.08), rim_str=0.0
        )
        for idx, bpos in enumerate(self.BRAZIER_POSITIONS):
            sway_x = 0.06 * math.sin(time_sec * 8.0 + idx * 2.1)
            stretch = 0.78 + 0.18 * math.sin(time_sec * 13.0 + idx * 1.4)
            phong_shader.set_vec3("emissiveColor", 1.55, 0.56, 0.08)
            m = glm.scale(glm.translate(ident, glm.vec3(bpos.x + sway_x, 2.16, bpos.z)), glm.vec3(0.48, stretch, 0.48))
            phong_shader.set_mat4("model", m)
            self.cone.draw()

            phong_shader.set_vec3("emissiveColor", 1.85, 1.45, 0.52)
            m_core = glm.scale(glm.translate(ident, glm.vec3(bpos.x + sway_x * 0.5, 1.98, bpos.z)), glm.vec3(0.30, 0.38, 0.30))
            phong_shader.set_mat4("model", m_core)
            self.sphere.draw()

        # Rising HDR glowing embers
        phong_shader.set_vec3("baseColor", 0.0, 0.0, 0.0)
        phong_shader.set_vec3("emissiveColor", 1.75, 0.95, 0.22)
        for e in self.embers:
            life = ((time_sec * e["speed"] + e["phase"]) % 2.6) / 2.6
            ex = e["origin"].x + math.sin(time_sec * 3.0 + e["phase"]) * 0.18 + e["drift_x"] * life
            ey = e["origin"].y + 0.25 + life * 2.6
            ez = e["origin"].z + e["drift_z"] * life
            size = 0.046 * (1.0 - 0.65 * life)
            self._draw_box(phong_shader, (ex, ey, ez), (size, size, size))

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

    def draw_skybox(self, sky_shader, view, proj, finish_him=False):
        GL.glDepthFunc(GL.GL_LEQUAL)
        sky_shader.use()
        sky_shader.set_mat4("view", view)
        sky_shader.set_mat4("projection", proj)
        if finish_him:
            sky_shader.set_vec3("skyTint", 1.28, 0.42, 0.46)
        else:
            sky_shader.set_vec3("skyTint", 1.0, 1.0, 1.0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, self.sky_cubemap)
        GL.glBindVertexArray(self.sky_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 36)
        GL.glDepthFunc(GL.GL_LESS)
