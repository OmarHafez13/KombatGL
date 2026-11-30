"""arena.py - 3D Mortal Kombat "The Pit" Moonlit Temple Bridge Arena.

Builds and renders the 3D stage using our procedural VAOs, textures, and
multi-light Blinn-Phong shader:
  - Stone Bridge Deck (y = 0.0 top surface, x in [-9.5, +9.5], z in [-2.0, +2.0])
  - Massive Underground Support Piers plunging into the chasm
  - Deadly Pit Floor (y = -8.0) bristling with gleaming 3D steel spikes
  - Fluted Temple Columns, Side Watchtowers, and Stone Railings
  - 4 Animated Fire Braziers casting real flickering OpenGL Point Lights + rising embers
  - 6-Face Moonlit Pit Cubemap Skybox
"""
import math

import glm
import numpy as np
from OpenGL import GL

from glutils import (
    load_cubemap,
    load_texture,
    make_cone_mesh,
    make_cube_mesh,
    make_cylinder_mesh,
    make_skybox_vao,
    make_sphere_mesh,
    texture_path,
)


class PitArena:
    """Encapsulates all 3D geometry, textures, lights, and embers for 'The Pit'."""

    # Playable X boundaries on the stone bridge for fighters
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
        # Reusable 3D primitive VAOs
        self.cube = make_cube_mesh()
        self.cylinder = make_cylinder_mesh(segments=20)
        self.cone = make_cone_mesh(segments=14)
        self.sphere = make_sphere_mesh(rings=12, sectors=18)
        self.sky_vao = make_skybox_vao()

        # Procedural diffuse + specular textures
        self.stone_diff = load_texture(texture_path("pit_stone_diffuse.png"))
        self.stone_spec = load_texture(texture_path("pit_stone_specular.png"))
        self.pillar_diff = load_texture(texture_path("pillar_diffuse.png"))
        self.pillar_spec = load_texture(texture_path("pillar_specular.png"))

        self.sky_cubemap = load_cubemap([
            texture_path("sky_px.png"),
            texture_path("sky_nx.png"),
            texture_path("sky_py.png"),
            texture_path("sky_ny.png"),
            texture_path("sky_pz.png"),
            texture_path("sky_nz.png"),
        ])

        # Pre-generate deterministic floating fire embers rising from the 4 braziers
        rng = np.random.default_rng(99)
        self.embers = []
        for i in range(32):
            b_idx = i % len(self.BRAZIER_POSITIONS)
            origin = self.BRAZIER_POSITIONS[b_idx]
            self.embers.append({
                "origin": origin,
                "phase": float(rng.uniform(0.0, 10.0)),
                "speed": float(rng.uniform(0.65, 1.35)),
                "drift_x": float(rng.uniform(-0.35, 0.35)),
                "drift_z": float(rng.uniform(-0.25, 0.25)),
            })

    def _bind_material(self, shader, diff_tex, spec_tex, base=(1.0, 1.0, 1.0),
                       spec_str=1.0, shininess=36.0, uv=(1.0, 1.0),
                       use_tex=True, use_spec=True, emissive=(0.0, 0.0, 0.0),
                       rim_col=(0.25, 0.30, 0.45), rim_str=0.15):
        if use_tex and diff_tex is not None:
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, diff_tex)
        if use_spec and spec_tex is not None:
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, spec_tex)

        shader.set_bool("useTexture", use_tex)
        shader.set_bool("useSpecularMap", use_spec)
        shader.set_vec3("baseColor", *base)
        shader.set_float("specStrength", spec_str)
        shader.set_float("shininess", shininess)
        shader.set_vec2("uvScale", uv[0], uv[1])
        shader.set_vec3("emissiveColor", *emissive)
        shader.set_vec3("rimColor", *rim_col)
        shader.set_float("rimStrength", rim_str)
        shader.set_float("alpha", 1.0)

    def _draw_box(self, shader, pos, scale, rot_y=0.0):
        m = glm.translate(glm.mat4(1.0), glm.vec3(*pos))
        if rot_y != 0.0:
            m = glm.rotate(m, rot_y, glm.vec3(0.0, 1.0, 0.0))
        m = glm.scale(m, glm.vec3(*scale))
        shader.set_mat4("model", m)
        self.cube.draw()

    def _draw_cyl(self, shader, pos, scale):
        m = glm.translate(glm.mat4(1.0), glm.vec3(*pos))
        m = glm.scale(m, glm.vec3(*scale))
        shader.set_mat4("model", m)
        self.cylinder.draw()

    def setup_lights(self, shader, time_sec, extra_lights=None, finish_him=False):
        """Configure Directional Moonlight + 4 Flickering Brazier Point Lights + Projectiles."""
        shader.use()

        # Silver-blue directional moonlight from the giant moon in -Z sky
        if finish_him:
            shader.set_vec3("dirLight.direction", 0.0, -0.48, 0.88)
            shader.set_vec3("dirLight.ambient", 0.22, 0.09, 0.11)
            shader.set_vec3("dirLight.diffuse", 0.55, 0.22, 0.25)
            shader.set_vec3("dirLight.specular", 0.75, 0.35, 0.35)
            shader.set_vec3("fogColor", 0.10, 0.02, 0.03)
        else:
            shader.set_vec3("dirLight.direction", 0.0, -0.48, 0.88)
            shader.set_vec3("dirLight.ambient", 0.17, 0.19, 0.28)
            shader.set_vec3("dirLight.diffuse", 0.42, 0.48, 0.68)
            shader.set_vec3("dirLight.specular", 0.65, 0.74, 0.95)
            shader.set_vec3("fogColor", 0.04, 0.04, 0.09)

        shader.set_float("fogDensity", 0.024)

        lights = []
        # 4 flickering fire braziers along the bridge
        for idx, bpos in enumerate(self.BRAZIER_POSITIONS):
            flicker = (
                1.25
                + 0.22 * math.sin(time_sec * 9.5 + idx * 1.7)
                + 0.12 * math.cos(time_sec * 17.3 + idx * 2.9)
            )
            lights.append({
                "pos": (bpos.x, bpos.y + 0.35, bpos.z + 0.25),
                "color": (1.0, 0.54, 0.14),
                "intensity": flicker,
                "linear": 0.16,
                "quadratic": 0.065,
            })

        # Up to 2 dynamic projectile/impact point lights (Fireball / Iceball)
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

    def draw(self, phong_shader, time_sec):
        """Render the complete 3D Pit stage geometry."""
        phong_shader.use()

        # ------------------------------------------------------------------
        # 1. Main Fighting Bridge Deck & Stone Curbs (y = 0.0 surface)
        # ------------------------------------------------------------------
        self._bind_material(
            phong_shader, self.stone_diff, self.stone_spec,
            base=(1.0, 1.0, 1.0), spec_str=1.35, shininess=48.0, uv=(8.0, 2.0)
        )
        self._draw_box(phong_shader, (0.0, -0.28, 0.0), (19.5, 0.56, 4.1))

        # Front & back carved stone ledges along the bridge
        self._bind_material(
            phong_shader, self.stone_diff, self.stone_spec,
            base=(0.88, 0.85, 0.90), spec_str=1.5, shininess=56.0, uv=(9.0, 0.5)
        )
        self._draw_box(phong_shader, (0.0, 0.06, -1.92), (19.5, 0.16, 0.34))
        self._draw_box(phong_shader, (0.0, 0.04,  1.94), (19.5, 0.10, 0.24))

        # Massive stone support piers plunging down into the Pit chasm
        self._bind_material(
            phong_shader, self.stone_diff, self.stone_spec,
            base=(0.72, 0.72, 0.80), spec_str=0.8, shininess=28.0, uv=(2.0, 4.0)
        )
        for px in (-6.5, 0.0, 6.5):
            self._draw_box(phong_shader, (px, -4.4, 0.0), (2.3, 7.8, 3.3))
            # Stepped arch corbels under bridge
            self._draw_box(phong_shader, (px, -0.85, 0.0), (3.4, 0.65, 3.6))

        # ------------------------------------------------------------------
        # 2. Fluted Temple Pillars & Outer Gate Towers (framing the Full Moon!)
        # ------------------------------------------------------------------
        pillar_xs = (-8.2, -4.3, 4.3, 8.2)
        for px in pillar_xs:
            # Stone plinth base
            self._bind_material(
                phong_shader, self.stone_diff, self.stone_spec,
                base=(0.85, 0.84, 0.90), spec_str=1.1, shininess=40.0, uv=(1.0, 1.0)
            )
            self._draw_box(phong_shader, (px, 0.35, -2.35), (1.05, 0.70, 1.05))

            # Tall fluted column shaft
            self._bind_material(
                phong_shader, self.pillar_diff, self.pillar_spec,
                base=(1.0, 1.0, 1.0), spec_str=1.4, shininess=52.0, uv=(1.0, 2.5)
            )
            self._draw_cyl(phong_shader, (px, 2.75, -2.35), (0.72, 4.2, 0.72))

            # Ornate column capital
            self._bind_material(
                phong_shader, self.stone_diff, self.stone_spec,
                base=(0.95, 0.88, 0.78), spec_str=1.5, shininess=56.0, uv=(1.0, 1.0)
            )
            self._draw_box(phong_shader, (px, 5.0, -2.35), (1.15, 0.42, 1.15))

        # Side temple lintel beams connecting outer & inner pillars (leaves center open for Moon!)
        self._bind_material(
            phong_shader, self.stone_diff, self.stone_spec,
            base=(0.86, 0.84, 0.90), spec_str=1.2, shininess=42.0, uv=(3.0, 0.7)
        )
        for side_x in (-6.25, 6.25):
            self._draw_box(phong_shader, (side_x, 5.42, -2.35), (5.2, 0.48, 0.95))
            # Pagoda-style upper ridge cap
            self._draw_box(phong_shader, (side_x, 5.80, -2.35), (5.6, 0.28, 1.25))

        # Distant silhouette temple monoliths in the chasm mist
        self._bind_material(
            phong_shader, self.pillar_diff, self.pillar_spec,
            base=(0.55, 0.55, 0.68), spec_str=0.5, shininess=24.0, uv=(1.0, 3.0)
        )
        for dx, dz in ((-11.5, -8.5), (11.5, -8.5)):
            self._draw_cyl(phong_shader, (dx, 0.5, dz), (1.4, 12.0, 1.4))

        # ------------------------------------------------------------------
        # 3. The Deadly Pit Floor & Rows of Gleaming Steel Spikes Below!
        # ------------------------------------------------------------------
        self._bind_material(
            phong_shader, self.stone_diff, self.stone_spec,
            base=(0.45, 0.44, 0.52), spec_str=0.9, shininess=32.0, uv=(12.0, 8.0)
        )
        self._draw_box(phong_shader, (0.0, self.PIT_FLOOR_Y - 0.3, -1.0), (28.0, 0.6, 16.0))

        # Steel spikes (high specular shine, untextured dark steel + crimson tips)
        self._bind_material(
            phong_shader, None, None,
            base=(0.52, 0.56, 0.66), spec_str=2.2, shininess=96.0,
            use_tex=False, use_spec=False, rim_col=(0.6, 0.7, 0.95), rim_str=0.35
        )
        for sx in np.linspace(-10.0, 10.0, 17):
            # Skip directly inside the solid stone piers
            if any(abs(sx - p) < 1.1 for p in (-6.5, 0.0, 6.5)):
                continue
            for sz in (-2.6, -0.9, 0.9, 2.6):
                m = glm.translate(glm.mat4(1.0), glm.vec3(float(sx), self.PIT_FLOOR_Y + 0.85, sz))
                m = glm.scale(m, glm.vec3(0.32, 1.75, 0.32))
                phong_shader.set_mat4("model", m)
                self.cone.draw()

        # ------------------------------------------------------------------
        # 4. Four Flickering Fire Braziers + Animated 3D Flames & Embers
        # ------------------------------------------------------------------
        for idx, bpos in enumerate(self.BRAZIER_POSITIONS):
            # Stone pedestal + dark bronze bowl
            self._bind_material(
                phong_shader, self.pillar_diff, self.pillar_spec,
                base=(0.82, 0.78, 0.75), spec_str=1.1, shininess=40.0, uv=(1.0, 1.0)
            )
            self._draw_cyl(phong_shader, (bpos.x, 0.82, bpos.z), (0.36, 1.55, 0.36))

            self._bind_material(
                phong_shader, None, None,
                base=(0.24, 0.18, 0.12), spec_str=1.8, shininess=64.0,
                use_tex=False, use_spec=False
            )
            self._draw_cyl(phong_shader, (bpos.x, 1.72, bpos.z), (0.72, 0.30, 0.72))

            # Animated outer orange flame cone + hot yellow inner flame core
            sway_x = 0.06 * math.sin(time_sec * 8.0 + idx * 2.1)
            stretch = 0.75 + 0.18 * math.sin(time_sec * 13.0 + idx * 1.4)

            self._bind_material(
                phong_shader, None, None,
                base=(0.1, 0.02, 0.0), spec_str=0.0,
                use_tex=False, use_spec=False,
                emissive=(1.0, 0.42, 0.06), rim_str=0.0
            )
            m = glm.translate(glm.mat4(1.0), glm.vec3(bpos.x + sway_x, 2.15, bpos.z))
            m = glm.scale(m, glm.vec3(0.48, stretch, 0.48))
            phong_shader.set_mat4("model", m)
            self.cone.draw()

            # Bright white-gold inner core
            phong_shader.set_vec3("emissiveColor", 1.0, 0.88, 0.35)
            m_core = glm.translate(glm.mat4(1.0), glm.vec3(bpos.x + sway_x * 0.5, 1.98, bpos.z))
            m_core = glm.scale(m_core, glm.vec3(0.30, 0.36, 0.30))
            phong_shader.set_mat4("model", m_core)
            self.sphere.draw()

        # Rising glowing embers
        self._bind_material(
            phong_shader, None, None,
            base=(0.0, 0.0, 0.0), spec_str=0.0,
            use_tex=False, use_spec=False,
            emissive=(1.0, 0.62, 0.15), rim_str=0.0
        )
        for e in self.embers:
            life = ((time_sec * e["speed"] + e["phase"]) % 2.6) / 2.6  # 0..1
            ex = e["origin"].x + math.sin(time_sec * 3.0 + e["phase"]) * 0.18 + e["drift_x"] * life
            ey = e["origin"].y + 0.25 + life * 2.4
            ez = e["origin"].z + e["drift_z"] * life
            size = 0.045 * (1.0 - 0.65 * life)
            self._draw_box(phong_shader, (ex, ey, ez), (size, size, size))

        # Reset emissive so subsequent draws aren't glowing by accident
        phong_shader.set_vec3("emissiveColor", 0.0, 0.0, 0.0)

    def draw_skybox(self, sky_shader, view, proj, finish_him=False):
        """Render the 6-face Moonlit Pit Skybox at depth = 1.0."""
        GL.glDepthFunc(GL.GL_LEQUAL)
        sky_shader.use()
        sky_shader.set_mat4("view", view)
        sky_shader.set_mat4("projection", proj)
        if finish_him:
            sky_shader.set_vec3("skyTint", 1.25, 0.45, 0.48)
        else:
            sky_shader.set_vec3("skyTint", 1.0, 1.0, 1.0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, self.sky_cubemap)
        GL.glBindVertexArray(self.sky_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 36)
        GL.glDepthFunc(GL.GL_LESS)
