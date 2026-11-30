"""fighter.py - Hierarchical 3D Articulated Mortal Kombat Ninjas & Combat Engine.

Playable 4-Ninja Roster:
  1. SCORPION (Gold)    : [H] Hellfire Orb (Burn)     | [E] 'GET OVER HERE!' 3D Chained Spear Pull!
  2. SUB-ZERO (Cyan)    : [H] Ice Freeze Orb (Freeze) | [E] Glacial Low Ice Slide (ducks projectiles!)
  3. REPTILE  (Emerald) : [H] Venom Acid Orb (Poison) | [E] Chameleon Dash + Stealth Invisibility!
  4. ERMAC    (Crimson) : [H] Soul Blast Orb          | [E] Mystic Telekinetic Lift & Slam!

Demonstrates CS352 Hierarchical 4x4 Matrix Transformations (Lab 06 extended to 3D),
dynamic PointLight projectiles, 3D chained harpoon matrix stretching, GL_BLEND
alpha stealth/ice/X-Ray skeleton rendering, and exact 3D joint-derived hitboxes!
"""
import math
from dataclasses import dataclass

import glm
import numpy as np
from OpenGL import GL

from arena import PitArena
from glutils import (
    load_texture,
    make_cone_mesh,
    make_cube_mesh,
    make_cylinder_mesh,
    make_sphere_mesh,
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
        "armor": (0.86, 0.14, 0.18),
        "suit": (0.14, 0.11, 0.13),
        "eyes": (0.35, 1.00, 0.55),
        "rim": (0.95, 0.20, 0.28),
        "proj": "soul",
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
        name="PUNCH", startup=0.07, active=0.11, recovery=0.14,
        damage=8.0, chip_damage=1.5, knockback_x=1.6, launch_y=0.0,
        hit_stun=0.26, hit_level="high", limb="lead_fist",
        hitbox_radius=0.38, meter_gain=9.0
    ),
    "COMBO_PUNCH": MoveSpec(
        name="COMBO_PUNCH", startup=0.06, active=0.12, recovery=0.18,
        damage=11.0, chip_damage=2.0, knockback_x=3.2, launch_y=1.8,
        hit_stun=0.34, hit_level="mid", limb="rear_fist",
        hitbox_radius=0.42, meter_gain=12.0
    ),
    "KICK": MoveSpec(
        name="KICK", startup=0.13, active=0.14, recovery=0.22,
        damage=14.0, chip_damage=2.5, knockback_x=4.8, launch_y=2.2,
        hit_stun=0.38, hit_level="mid", limb="rear_foot",
        hitbox_radius=0.46, meter_gain=14.0
    ),
    "UPPERCUT": MoveSpec(
        name="UPPERCUT", startup=0.11, active=0.15, recovery=0.28,
        damage=19.0, chip_damage=3.5, knockback_x=3.6, launch_y=9.4,
        hit_stun=0.55, hit_level="mid", limb="rear_fist",
        hitbox_radius=0.48, meter_gain=18.0
    ),
    "SWEEP": MoveSpec(
        name="SWEEP", startup=0.12, active=0.14, recovery=0.25,
        damage=12.0, chip_damage=2.0, knockback_x=1.8, launch_y=4.2,
        hit_stun=0.50, hit_level="low", limb="rear_foot",
        hitbox_radius=0.48, meter_gain=12.0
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
        hitbox_radius=0.48, meter_gain=0.0, meter_cost=25.0
    ),
    "XRAY": MoveSpec(
        name="XRAY", startup=0.14, active=0.18, recovery=0.30,
        damage=28.0, chip_damage=6.0, knockback_x=5.8, launch_y=7.2,
        hit_stun=0.75, hit_level="mid", limb="rear_fist",
        hitbox_radius=0.56, meter_gain=0.0, meter_cost=75.0, triggers_xray=True
    ),
}


# ---------------------------------------------------------------------------
# Shared GPU Resources for Fighters, Projectiles, Spear Chain & Particles
# ---------------------------------------------------------------------------
class FighterAssets:
    def __init__(self):
        self.cube = make_cube_mesh()
        self.cylinder = make_cylinder_mesh(segments=16)
        self.sphere = make_sphere_mesh(rings=12, sectors=16)
        self.cone = make_cone_mesh(segments=12)
        self.armor_diff = load_texture(texture_path("ninja_armor_diffuse.png"))
        self.armor_spec = load_texture(texture_path("ninja_armor_specular.png"))


# ---------------------------------------------------------------------------
# Projectiles, Scorpion's 3D Chained Harpoon Spear & Particle System
# ---------------------------------------------------------------------------
PROJ_COLORS = {
    "fire": ((1.0, 0.92, 0.55), (1.0, 0.36, 0.04), (1.0, 0.48, 0.08)),
    "ice":  ((0.80, 0.98, 1.0), (0.12, 0.72, 1.0), (0.18, 0.85, 1.0)),
    "acid": ((0.82, 1.0, 0.55), (0.15, 0.92, 0.18), (0.25, 1.0, 0.25)),
    "soul": ((0.75, 1.0, 0.82), (0.92, 0.12, 0.28), (0.95, 0.22, 0.38)),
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
        self.speed = 10.4 if kind in ("fire", "soul") else 9.5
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

            # Check hit against opponent!
            x0, x1, y0, y1 = self.target.hurtbox_bounds()
            if x0 <= self.tip_x <= x1 and y0 <= self.tip_y <= y1 and self.target.state != "KO":
                if self.target.blocking:
                    sfx_out.append("block")
                    fx.spawn_burst(self.tip_x, self.tip_y, 0.0, (0.8, 0.9, 1.0), count=12, speed=4.0)
                    self.state = "RETRACT"
                else:
                    # IMPALED! "GET OVER HERE!!"
                    self.state = "REELING"
                    self.target.hp = max(1.0, self.target.hp - 9.0)
                    self.target.freeze_timer = 0.0
                    self.target.current_move = None
                    self.target.state = "REELING"
                    self.target.state_time = 0.0
                    sfx_out.append("spear_pull")
                    callout_out.append("GET OVER HERE!")
                    fx.spawn_burst(self.tip_x, self.tip_y, 0.0, (1.0, 0.65, 0.12), count=22, speed=5.5)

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


class CombatFXSystem:
    """Manages active projectiles, Scorpion harpoon spears, and 3D particle bursts."""

    def __init__(self):
        self.projectiles: list[Projectile] = []
        self.spears: list[HarpoonSpear] = []
        self.particles: list[dict] = []
        self.rng = np.random.default_rng(7)

    def clear(self):
        self.projectiles.clear()
        self.spears.clear()
        self.particles.clear()

    def spawn_burst(self, x, y, z, color, count=18, speed=5.5, gravity=14.0, size=0.08):
        for _ in range(count):
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            elev = float(self.rng.uniform(-0.35, 0.95))
            spd = float(self.rng.uniform(0.35, 1.0)) * speed
            self.particles.append({
                "x": x, "y": y, "z": z,
                "vx": math.cos(ang) * spd,
                "vy": elev * spd + 1.8,
                "vz": math.sin(ang) * spd * 0.65,
                "color": color,
                "life": float(self.rng.uniform(0.22, 0.52)),
                "max_life": 0.52,
                "gravity": gravity,
                "size": size,
            })

    def update(self, dt: float, sfx_out: list[str] | None = None, callout_out: list[str] | None = None):
        sfx_out = sfx_out if sfx_out is not None else []
        callout_out = callout_out if callout_out is not None else []

        for p in self.projectiles:
            p.update(dt)
            if p.alive and self.rng.random() < 0.65:
                _, outer_col, _ = PROJ_COLORS.get(p.kind, PROJ_COLORS["fire"])
                self.particles.append({
                    "x": p.x - p.direction * 0.22,
                    "y": p.y + float(self.rng.uniform(-0.12, 0.12)),
                    "z": float(self.rng.uniform(-0.12, 0.12)),
                    "vx": -p.direction * 1.4,
                    "vy": float(self.rng.uniform(-0.4, 0.8)),
                    "vz": float(self.rng.uniform(-0.4, 0.4)),
                    "color": outer_col,
                    "life": 0.18, "max_life": 0.18, "gravity": 0.0, "size": 0.075,
                })
        self.projectiles = [p for p in self.projectiles if p.alive]

        for sp in self.spears:
            sp.update(dt, self, sfx_out, callout_out)
        self.spears = [sp for sp in self.spears if sp.alive]

        alive_parts = []
        for pt in self.particles:
            pt["life"] -= dt
            if pt["life"] > 0.0:
                pt["vy"] -= pt["gravity"] * dt
                pt["x"] += pt["vx"] * dt
                pt["y"] += pt["vy"] * dt
                pt["z"] += pt["vz"] * dt
                if 0.03 > pt["y"] > -0.5:
                    pt["y"] = 0.03
                    pt["vy"] *= -0.3
                    pt["vx"] *= 0.7
                alive_parts.append(pt)
        self.particles = alive_parts

    def active_point_lights(self):
        return [p.point_light() for p in self.projectiles if p.alive]

    def draw(self, shader, assets: FighterAssets):
        shader.use()
        shader.set_bool("useTexture", False)
        shader.set_bool("useSpecularMap", False)
        shader.set_float("specStrength", 0.0)
        shader.set_float("rimStrength", 0.0)
        shader.set_vec3("baseColor", 0.05, 0.05, 0.05)

        # 1. Draw glowing 3D Elemental Projectiles
        for p in self.projectiles:
            core_col, outer_col, _ = PROJ_COLORS.get(p.kind, PROJ_COLORS["fire"])
            shader.set_float("alpha", 1.0)
            shader.set_vec3("emissiveColor", *core_col)
            m = glm.translate(glm.mat4(1.0), glm.vec3(p.x, p.y, p.z))
            m = glm.scale(m, glm.vec3(0.34, 0.34, 0.34))
            shader.set_mat4("model", m)
            assets.sphere.draw()

            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            shader.set_float("alpha", 0.48)
            shader.set_vec3("emissiveColor", *outer_col)
            pulse = 1.0 + 0.14 * math.sin(p.age * 24.0)
            m2 = glm.translate(glm.mat4(1.0), glm.vec3(p.x - p.direction * 0.08, p.y, p.z))
            m2 = glm.scale(m2, glm.vec3(0.62 * pulse, 0.46 * pulse, 0.46 * pulse))
            shader.set_mat4("model", m2)
            assets.sphere.draw()
            GL.glDisable(GL.GL_BLEND)

        # 2. Draw Scorpion's 3D Harpoon Chain + Glowing Kunai Spearhead!
        for sp in self.spears:
            hx, hy = sp.hand_pos()
            dx, dy = sp.tip_x - hx, sp.tip_y - hy
            length = max(0.05, math.hypot(dx, dy))
            ang = math.atan2(dy, dx)
            mid_x, mid_y = 0.5 * (hx + sp.tip_x), 0.5 * (hy + sp.tip_y)

            # Taut fiery-gold & iron chain cylinder connecting hand -> spear tip
            shader.set_float("alpha", 1.0)
            shader.set_vec3("baseColor", 0.55, 0.52, 0.48)
            shader.set_vec3("emissiveColor", 0.55, 0.34, 0.06)
            mc = glm.translate(glm.mat4(1.0), glm.vec3(mid_x, mid_y, 0.0))
            mc = glm.rotate(mc, ang - math.pi * 0.5, glm.vec3(0.0, 0.0, 1.0))
            mc = glm.scale(mc, glm.vec3(0.055, length, 0.055))
            shader.set_mat4("model", mc)
            assets.cylinder.draw()

            # Sharp gleaming steel Kunai Spearhead at the tip!
            shader.set_vec3("emissiveColor", 1.0, 0.72, 0.20)
            mt = glm.translate(glm.mat4(1.0), glm.vec3(sp.tip_x, sp.tip_y, 0.0))
            mt = glm.rotate(mt, -math.pi * 0.5 if sp.direction > 0 else math.pi * 0.5, glm.vec3(0.0, 0.0, 1.0))
            mt = glm.scale(mt, glm.vec3(0.18, 0.42, 0.18))
            shader.set_mat4("model", mt)
            assets.cone.draw()

        # 3. Draw 3D Sparks / Blood / Frost / Acid / Soul Particles
        shader.set_float("alpha", 1.0)
        shader.set_vec3("baseColor", 0.05, 0.05, 0.05)
        for pt in self.particles:
            ratio = max(0.0, pt["life"] / pt["max_life"])
            s = pt["size"] * (0.4 + 0.6 * ratio)
            c = pt["color"]
            shader.set_vec3("emissiveColor", c[0] * ratio, c[1] * ratio, c[2] * ratio)
            m = glm.translate(glm.mat4(1.0), glm.vec3(pt["x"], pt["y"], pt["z"]))
            m = glm.scale(m, glm.vec3(s, s, s))
            shader.set_mat4("model", m)
            assets.cube.draw()

        shader.set_vec3("emissiveColor", 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Hierarchical 3D Ninja Fighter
# ---------------------------------------------------------------------------
class Fighter:
    MAX_HP = 100.0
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
        self.meter = 40.0                   # Start ready to throw a Spear/Special!

        self.state = "IDLE"
        self.state_time = 0.0
        self.anim_clock = 0.0

        self.current_move: MoveSpec | None = None
        self.move_has_hit = False
        self.projectile_spawned = False
        self.signature_triggered = False
        self.combo_queued = False
        self.combo_count = 0
        self.combo_timer = 0.0

        self.crouching = False
        self.blocking = False
        self.freeze_timer = 0.0
        self.burn_timer = 0.0
        self.poison_timer = 0.0             # Reptile corrosive acid DoT!
        self.stealth_timer = 0.0            # Reptile optical invisibility!
        self.tk_lift_timer = 0.0            # Ermac telekinetic levitation!
        self.pit_falling = False

        self.limb_world_pos = {
            "lead_fist": glm.vec3(self.x, 1.25, 0.0),
            "rear_fist": glm.vec3(self.x, 1.25, 0.0),
            "lead_foot": glm.vec3(self.x, 0.20, 0.0),
            "rear_foot": glm.vec3(self.x, 0.20, 0.0),
            "head": glm.vec3(self.x, 1.65, 0.0),
            "chest": glm.vec3(self.x, 1.15, 0.0),
        }

    @property
    def on_ground(self) -> bool:
        return (not self.pit_falling) and (self.tk_lift_timer <= 0.0) and (self.y <= PitArena.GROUND_Y + 0.001)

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
        # Scorpion & Ermac handle SIGNATURE via HarpoonSpear / Telekinesis rather than foot hitbox
        if mv.name == "SIGNATURE" and self.archetype in ("scorpion", "ermac"):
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

        if self.state == "ATTACK" and self.current_move and self.current_move.name == "PUNCH":
            if cmd.get("punch") and self.state_time > 0.06:
                self.combo_queued = True
            return

        if self.state == "ATTACK":
            return

        want_down = bool(cmd.get("down")) and self.on_ground
        want_block = bool(cmd.get("block")) and self.on_ground

        if cmd.get("xray") and self.meter >= MOVES["XRAY"].meter_cost:
            self._start_move("XRAY", sfx_out)
            return
        if cmd.get("signature") and self.meter >= MOVES["SIGNATURE"].meter_cost:
            self._start_move("SIGNATURE", sfx_out)
            return
        if cmd.get("special") and self.meter >= MOVES["SPECIAL"].meter_cost:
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

    def _start_move(self, move_key: str, sfx_out: list[str]):
        mv = MOVES[move_key]
        self.meter = max(0.0, self.meter - mv.meter_cost)
        self.current_move = mv
        self.state = "ATTACK"
        self.state_time = 0.0
        self.move_has_hit = False
        self.projectile_spawned = False
        self.signature_triggered = False
        self.combo_queued = False
        self.blocking = False

        if move_key in ("PUNCH", "COMBO_PUNCH", "KICK", "UPPERCUT", "SWEEP", "XRAY"):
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
                else:
                    self.vx = 0.0
            else:
                lunge = {"PUNCH": 1.2, "COMBO_PUNCH": 2.2, "KICK": 2.0, "UPPERCUT": 1.6, "XRAY": 5.5}.get(move_key, 0.0)
                self.vx = self.facing * lunge

    def update(self, dt: float, opponent: "Fighter", fx: CombatFXSystem,
               sfx_out: list[str] | None = None, callout_out: list[str] | None = None):
        sfx_out = sfx_out if sfx_out is not None else []
        callout_out = callout_out if callout_out is not None else []

        self.anim_clock += dt
        self.state_time += dt

        if self.display_hp > self.hp:
            self.display_hp = max(self.hp, self.display_hp - 28.0 * dt)
        else:
            self.display_hp = self.hp

        if self.state not in ("KO", "DIZZY"):
            self.meter = min(self.MAX_METER, self.meter + 3.5 * dt)

        if self.combo_timer > 0.0:
            self.combo_timer = max(0.0, self.combo_timer - dt)
            if self.combo_timer <= 0.0:
                self.combo_count = 0

        if self.burn_timer > 0.0:
            self.burn_timer = max(0.0, self.burn_timer - dt)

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
                sfx_out.append("hit_heavy")
                fx.spawn_burst(self.x, 0.2, 0.0, (0.95, 0.18, 0.30), count=24, speed=6.5)
            self._update_joint_matrices()
            return

        if self.freeze_timer > 0.0:
            self.freeze_timer = max(0.0, self.freeze_timer - dt)
            self.vx *= 0.85
            self._update_joint_matrices()
            return

        if self.state == "REELING":
            self._update_joint_matrices()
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
                snd_map = {"fire": "fireball", "ice": "iceball", "acid": "acid", "soul": "telekinesis"}
                sfx_out.append(snd_map.get(self.proj_kind, "fireball"))

        # Trigger Archetype Signature Power on SIGNATURE (`E` key)!
        if self.state == "ATTACK" and self.current_move and self.current_move.name == "SIGNATURE":
            if self.archetype == "subzero" and fx.rng.random() < 0.65:
                fx.spawn_burst(self.x, 0.08, 0.0, (0.3, 0.9, 1.0), count=2, speed=2.2, gravity=4.0, size=0.07)

            if (not self.signature_triggered) and self.state_time >= self.current_move.startup:
                self.signature_triggered = True
                if self.archetype == "scorpion":
                    fx.spears.append(HarpoonSpear(self, opponent))
                    sfx_out.append("spear_throw")
                    sfx_out.append("get_over_here")
                    callout_out.append("GET OVER HERE!")
                elif self.archetype == "ermac":
                    sfx_out.append("telekinesis")
                    if abs(opponent.x - self.x) < 5.2 and opponent.state != "KO":
                        if opponent.blocking:
                            sfx_out.append("block")
                            fx.spawn_burst(opponent.x, 1.1, 0.0, (0.5, 1.0, 0.7), count=12)
                        else:
                            opponent.tk_lift_timer = 0.42
                            opponent.freeze_timer = 0.0
                            opponent.current_move = None
                            callout_out.append("TELEKINETIC SLAM!")

        # Complete Attack / Combo Chain
        if self.state == "ATTACK" and self.current_move is not None:
            is_slide = (self.current_move.name == "SIGNATURE" and self.archetype in ("subzero", "reptile"))
            if self.on_ground and not is_slide:
                self.vx *= max(0.0, 1.0 - 9.0 * dt)
            elif is_slide and self.state_time > self.current_move.startup + self.current_move.active:
                self.vx *= max(0.0, 1.0 - 12.0 * dt)

            if self.state_time >= self.current_move.total_time:
                if self.combo_queued and self.current_move.name == "PUNCH":
                    self._start_move("COMBO_PUNCH", sfx_out)
                else:
                    self.current_move = None
                    self.state = "IDLE" if self.on_ground else "JUMP"
                    self.state_time = 0.0

        elif self.state == "HIT_STUN":
            self.vx *= max(0.0, 1.0 - 6.5 * dt)
            if self.state_time >= getattr(self, "_stun_duration", 0.3) and self.on_ground:
                self.state = "IDLE"
                self.state_time = 0.0

        elif self.state == "KNOCKDOWN":
            self.vx *= max(0.0, 1.0 - 5.5 * dt)
            if self.state_time >= 0.78 and self.on_ground:
                self.state = "IDLE"
                self.state_time = 0.0

        # Gravity & Bridge Bounds
        if self.pit_falling:
            self.vy -= 25.0 * dt
            self.y += self.vy * dt
            self.x += self.vx * dt
            if self.y <= PitArena.PIT_FLOOR_Y + 0.95:
                self.y = PitArena.PIT_FLOOR_Y + 0.95
                if abs(self.vy) > 2.0:
                    sfx_out.append("hit_heavy")
                    fx.spawn_burst(self.x, self.y + 0.3, 0.0, (0.9, 0.08, 0.08), count=32, speed=7.0)
                self.vy = 0.0
                self.vx = 0.0
        else:
            if not self.on_ground or self.vy > 0.0:
                self.vy -= 24.5 * dt
                self.y += self.vy * dt
                if self.y <= PitArena.GROUND_Y:
                    self.y = PitArena.GROUND_Y
                    self.vy = 0.0
                    if self.state == "JUMP":
                        self.state = "IDLE"
                        self.vx = 0.0

            self.x += self.vx * dt
            self.x = max(PitArena.STAGE_LEFT, min(PitArena.STAGE_RIGHT, self.x))

        if self.on_ground and self.state in ("IDLE", "WALK_FWD", "WALK_BACK", "CROUCH", "BLOCK"):
            if abs(opponent.x - self.x) > 0.08:
                self.facing = 1 if opponent.x > self.x else -1

        self._update_joint_matrices()

    # ------------------------------------------------------------------
    # Keyframe Martial-Arts Pose Solver
    # ------------------------------------------------------------------
    def _compute_pose(self) -> dict:
        t = self.anim_clock
        st = self.state_time

        pose = {
            "pelvis_y": 0.90, "pelvis_lean": 4.0, "body_yaw": 22.0,
            "torso_pitch": 6.0, "torso_yaw": -10.0,
            "head_pitch": -4.0, "head_yaw": -14.0,
            "l_sh_pitch": 42.0, "l_sh_roll": 14.0, "l_elb": 78.0,
            "r_sh_pitch": 24.0, "r_sh_roll": -16.0, "r_elb": 98.0,
            "l_hip": 16.0, "l_knee": -20.0,
            "r_hip": -18.0, "r_knee": -16.0,
        }

        if self.tk_lift_timer > 0.0:
            # Flailing in mid-air during Ermac's Telekinetic Lift!
            w = math.sin(t * 22.0)
            pose.update({
                "torso_pitch": -20.0, "l_sh_pitch": 125.0 + 20 * w, "r_sh_pitch": 125.0 - 20 * w,
                "l_hip": 25.0 * w, "r_hip": -25.0 * w,
            })
            return pose

        if self.state == "REELING":
            # Impaled & pulled forward by Scorpion's Spear!
            pose.update({"torso_pitch": 28.0, "l_sh_pitch": -20.0, "r_sh_pitch": -20.0})
            return pose

        if self.state == "IDLE":
            bob = math.sin(t * 4.5)
            pose["pelvis_y"] += 0.025 * bob
            pose["l_sh_pitch"] += 5.0 * bob
            pose["r_sh_pitch"] -= 4.0 * bob

        elif self.state in ("WALK_FWD", "WALK_BACK"):
            d = 1.0 if self.state == "WALK_FWD" else -1.0
            cyc = math.sin(t * 10.5 * d)
            pose["pelvis_y"] = 0.88 + 0.03 * abs(cyc)
            pose["l_hip"] = 28.0 * cyc
            pose["r_hip"] = -28.0 * cyc
            pose["l_knee"] = -22.0 - 18.0 * max(0.0, -cyc)
            pose["r_knee"] = -22.0 - 18.0 * max(0.0, cyc)
            pose["l_sh_pitch"] = 38.0 - 16.0 * cyc
            pose["r_sh_pitch"] = 28.0 + 16.0 * cyc

        elif self.state == "CROUCH":
            pose.update({
                "pelvis_y": 0.56, "torso_pitch": 18.0,
                "l_hip": 58.0, "l_knee": -92.0, "r_hip": 42.0, "r_knee": -88.0,
                "l_sh_pitch": 48.0, "l_elb": 92.0,
            })

        elif self.state == "BLOCK":
            if self.crouching:
                pose.update({"pelvis_y": 0.56, "l_hip": 56.0, "l_knee": -90.0, "r_hip": 40.0, "r_knee": -86.0})
            pose.update({
                "body_yaw": 12.0, "torso_pitch": 10.0,
                "l_sh_pitch": 72.0, "l_sh_roll": -18.0, "l_elb": 105.0,
                "r_sh_pitch": 68.0, "r_sh_roll": 18.0, "r_elb": 105.0,
            })

        elif self.state == "JUMP":
            pose.update({
                "pelvis_y": 0.92, "torso_pitch": 14.0,
                "l_hip": 48.0, "l_knee": -68.0, "r_hip": 22.0, "r_knee": -52.0,
                "l_sh_pitch": 58.0, "r_sh_pitch": 36.0,
            })

        elif self.state == "ATTACK" and self.current_move is not None:
            mv = self.current_move
            if st < mv.startup:
                ext = 0.5 - 0.5 * math.cos(math.pi * (st / max(mv.startup, 0.001)))
            elif st <= mv.startup + mv.active:
                ext = 1.0
            else:
                rec_t = (st - mv.startup - mv.active) / max(mv.recovery, 0.001)
                ext = max(0.0, 0.5 + 0.5 * math.cos(math.pi * min(rec_t, 1.0)))

            if mv.name == "PUNCH":
                pose["torso_yaw"] = -10.0 - 22.0 * ext
                pose["l_sh_pitch"] = 42.0 + 48.0 * ext
                pose["l_sh_roll"] = 14.0 * (1.0 - ext)
                pose["l_elb"] = 78.0 * (1.0 - 0.92 * ext)
            elif mv.name == "COMBO_PUNCH":
                pose["body_yaw"] = 22.0 - 38.0 * ext
                pose["torso_yaw"] = -10.0 + 36.0 * ext
                pose["r_sh_pitch"] = 24.0 + 68.0 * ext
                pose["r_sh_roll"] = -16.0 * (1.0 - ext)
                pose["r_elb"] = 98.0 * (1.0 - 0.94 * ext)
            elif mv.name == "KICK":
                pose["pelvis_lean"] = -22.0 * ext
                pose["torso_pitch"] = -12.0 * ext
                pose["body_yaw"] = 22.0 - 35.0 * ext
                pose["r_hip"] = -18.0 + 114.0 * ext
                pose["r_knee"] = -16.0 * (1.0 - 0.90 * ext)
            elif mv.name == "UPPERCUT":
                pose["pelvis_y"] = 0.72 + 0.28 * ext
                pose["torso_pitch"] = 22.0 - 34.0 * ext
                pose["body_yaw"] = 22.0 - 40.0 * ext
                pose["r_sh_pitch"] = -15.0 + 162.0 * ext
                pose["r_elb"] = 95.0 - 65.0 * ext
            elif mv.name == "SWEEP":
                pose["pelvis_y"] = 0.50
                pose["torso_pitch"] = 24.0 * ext
                pose["body_yaw"] = 22.0 - 45.0 * ext
                pose["l_hip"] = 62.0; pose["l_knee"] = -98.0
                pose["r_hip"] = -10.0 + 96.0 * ext; pose["r_knee"] = -5.0
            elif mv.name == "SPECIAL":
                pose["body_yaw"] = 8.0 * (1.0 - ext)
                pose["torso_pitch"] = 14.0 * ext
                pose["l_sh_pitch"] = 42.0 + 48.0 * ext
                pose["r_sh_pitch"] = 24.0 + 66.0 * ext
                pose["l_elb"] = 78.0 * (1.0 - 0.85 * ext)
                pose["r_elb"] = 98.0 * (1.0 - 0.88 * ext)
            elif mv.name == "SIGNATURE":
                if self.archetype == "subzero":
                    # Classic Mortal Kombat low Glacial Slide pose!
                    pose["pelvis_y"] = 0.34
                    pose["pelvis_lean"] = -42.0 * ext
                    pose["l_hip"] = 82.0 * ext; pose["l_knee"] = -8.0
                    pose["r_hip"] = 45.0; pose["r_knee"] = -95.0
                elif self.archetype == "scorpion":
                    # Iconic outstretched Harpoon Spear throw & yank stance!
                    pose["body_yaw"] = -12.0 * ext
                    pose["r_sh_pitch"] = 92.0 * ext
                    pose["r_elb"] = 12.0
                    pose["l_sh_pitch"] = 25.0 - 35.0 * ext
                elif self.archetype == "ermac":
                    # Mystic rising two-hand Telekinetic Lift!
                    pose["r_sh_pitch"] = 132.0 * ext; pose["r_elb"] = 28.0
                    pose["l_sh_pitch"] = 128.0 * ext; pose["l_elb"] = 28.0
                else:
                    # Reptile lunging Stealth Strike!
                    pose["pelvis_y"] = 0.68
                    pose["torso_pitch"] = 24.0 * ext
                    pose["l_hip"] = 72.0 * ext; pose["l_knee"] = -12.0
            elif mv.name == "XRAY":
                pose["pelvis_y"] = 0.86
                pose["torso_pitch"] = 18.0 * ext
                pose["body_yaw"] = 22.0 - 44.0 * ext
                pose["r_sh_pitch"] = 20.0 + 82.0 * ext
                pose["r_elb"] = 95.0 * (1.0 - 0.90 * ext)
                pose["l_sh_pitch"] = 30.0 - 45.0 * ext

        elif self.state == "HIT_STUN":
            dur = getattr(self, "_stun_duration", 0.3)
            if dur > 0.7:
                # Staggered dizzy wobble after Scorpion's "GET OVER HERE!" pull!
                wob = math.sin(t * 9.0)
                pose["torso_pitch"] = 16.0 + 10.0 * wob
                pose["head_pitch"] = 18.0
            else:
                recoil = max(0.0, 1.0 - st / max(dur, 0.1))
                pose["torso_pitch"] = -26.0 * recoil
                pose["head_pitch"] = -22.0 * recoil

        elif self.state == "DIZZY":
            wob = math.sin(t * 5.0)
            pose.update({
                "pelvis_y": 0.85, "torso_pitch": 14.0 + 10.0 * wob,
                "body_yaw": 20.0 + 18.0 * math.cos(t * 4.0), "head_pitch": 18.0,
                "l_sh_pitch": 12.0 + 14.0 * wob, "r_sh_pitch": 12.0 - 14.0 * wob,
            })

        elif self.state in ("KNOCKDOWN", "KO"):
            fall = min(1.0, st / 0.24)
            pose.update({
                "pelvis_y": 0.90 * (1.0 - fall) + 0.18 * fall,
                "pelvis_lean": -86.0 * fall,
                "l_sh_pitch": -25.0 * fall, "r_sh_pitch": -15.0 * fall,
                "l_hip": 12.0 * (1.0 - fall), "r_hip": -8.0 * (1.0 - fall),
                "l_knee": -12.0, "r_knee": -10.0,
            })

        elif self.state == "VICTORY":
            pose.update({
                "body_yaw": 68.0, "torso_pitch": -8.0,
                "r_sh_pitch": 158.0, "r_elb": 18.0,
                "l_sh_pitch": 28.0, "l_elb": 85.0,
            })

        return pose

    def _update_joint_matrices(self):
        p = self._compute_pose()
        base_yaw = 0.0 if self.facing > 0 else 180.0
        yaw_rad = math.radians(base_yaw - self.facing * p["body_yaw"])

        m_root = glm.translate(glm.mat4(1.0), glm.vec3(self.x, self.y + p["pelvis_y"], self.z))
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
            return m_ua, m_fa, m_fi

        l_ua, l_fa, l_fi = build_arm(0.26, p["l_sh_pitch"], p["l_sh_roll"], p["l_elb"])
        r_ua, r_fa, r_fi = build_arm(-0.26, p["r_sh_pitch"], p["r_sh_roll"], p["r_elb"])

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
            "pelvis": m_pelvis, "torso": m_torso, "head": m_head,
            "l_ua": l_ua, "l_fa": l_fa, "l_fi": l_fi,
            "r_ua": r_ua, "r_fa": r_fa, "r_fi": r_fi,
            "l_th": l_th, "l_shn": l_shn, "l_bt": l_bt,
            "r_th": r_th, "r_shn": r_shn, "r_bt": r_bt,
        }

        origin = glm.vec4(0.0, 0.0, 0.0, 1.0)
        self.limb_world_pos["lead_fist"] = glm.vec3(l_fi * origin)
        self.limb_world_pos["rear_fist"] = glm.vec3(r_fi * origin)
        self.limb_world_pos["lead_foot"] = glm.vec3(l_bt * origin)
        self.limb_world_pos["rear_foot"] = glm.vec3(r_bt * origin)
        self.limb_world_pos["head"] = glm.vec3(m_head * glm.vec4(0.0, 0.12, 0.0, 1.0))
        self.limb_world_pos["chest"] = glm.vec3(m_torso * glm.vec4(0.0, 0.26, 0.0, 1.0))

    def draw(self, shader, assets: FighterAssets, xray_active: bool = False):
        shader.use()
        J = self._joints

        def part(mesh, parent_m, offset, scale, color, textured=False, spec=0.6,
                 shiny=32.0, emissive=(0.0, 0.0, 0.0), alpha=1.0, rot_z=0.0):
            m = glm.translate(parent_m, glm.vec3(*offset))
            if rot_z != 0.0:
                m = glm.rotate(m, math.radians(rot_z), glm.vec3(0.0, 0.0, 1.0))
            m = glm.scale(m, glm.vec3(*scale))
            shader.set_mat4("model", m)
            shader.set_bool("useTexture", textured)
            shader.set_bool("useSpecularMap", textured)
            shader.set_vec3("baseColor", *color)
            shader.set_float("specStrength", spec)
            shader.set_float("shininess", shiny)
            shader.set_vec3("emissiveColor", *emissive)
            shader.set_float("alpha", alpha)
            shader.set_vec2("uvScale", 1.0, 1.0)
            mesh.draw()

        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, assets.armor_diff)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, assets.armor_spec)

        status_em = (0.0, 0.0, 0.0)
        if self.burn_timer > 0.0:
            status_em = (0.45, 0.14, 0.0)
        elif self.poison_timer > 0.0:
            status_em = (0.06, 0.38, 0.08)
        elif self.tk_lift_timer > 0.0:
            status_em = (0.12, 0.48, 0.25)

        stealth_on = self.stealth_timer > 0.0
        body_alpha = 0.28 if xray_active else (0.20 if stealth_on else 1.0)
        if xray_active or stealth_on:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

        shader.set_vec3("rimColor", *self.rim_color)
        shader.set_float("rimStrength", 0.42)

        suit, armor, skin = self.suit_color, self.armor_color, (0.82, 0.64, 0.50)

        # Pelvis & Sash
        part(assets.cube, J["pelvis"], (0.0, 0.0, 0.0), (0.28, 0.20, 0.38), suit, alpha=body_alpha)
        part(assets.cube, J["pelvis"], (0.0, 0.04, 0.0), (0.31, 0.09, 0.41), armor, textured=True, spec=1.5, shiny=64.0, emissive=status_em, alpha=body_alpha)
        part(assets.cube, J["pelvis"], (0.14, -0.18, 0.0), (0.05, 0.34, 0.18), armor, textured=True, spec=1.1, emissive=status_em, alpha=body_alpha)

        # Torso & V-Vest
        part(assets.cube, J["torso"], (0.0, 0.27, 0.0), (0.28, 0.50, 0.44), suit, emissive=status_em, alpha=body_alpha)
        part(assets.cube, J["torso"], (0.02, 0.30, 0.12), (0.31, 0.46, 0.16), armor, textured=True, spec=1.4, shiny=56.0, emissive=status_em, alpha=body_alpha)
        part(assets.cube, J["torso"], (0.02, 0.30, -0.12), (0.31, 0.46, 0.16), armor, textured=True, spec=1.4, shiny=56.0, emissive=status_em, alpha=body_alpha)
        part(assets.sphere, J["torso"], (0.0, 0.47, 0.27), (0.20, 0.16, 0.20), armor, textured=True, spec=1.6, alpha=body_alpha)
        part(assets.sphere, J["torso"], (0.0, 0.47, -0.27), (0.20, 0.16, 0.20), armor, textured=True, spec=1.6, alpha=body_alpha)

        # Hood, Mask, Glowing Eyes & Headband
        part(assets.sphere, J["head"], (0.0, 0.12, 0.0), (0.27, 0.30, 0.26), suit, alpha=body_alpha)
        part(assets.cube, J["head"], (0.09, 0.13, 0.0), (0.12, 0.08, 0.20), skin, alpha=body_alpha)
        part(assets.cube, J["head"], (0.08, 0.06, 0.0), (0.16, 0.13, 0.22), armor, textured=True, spec=1.6, shiny=64.0, alpha=body_alpha)
        part(assets.cube, J["head"], (0.145, 0.14, 0.055), (0.03, 0.028, 0.055), (1.0, 1.0, 1.0), emissive=self.eye_glow, alpha=body_alpha)
        part(assets.cube, J["head"], (0.145, 0.14, -0.055), (0.03, 0.028, 0.055), (1.0, 1.0, 1.0), emissive=self.eye_glow, alpha=body_alpha)
        sway = 14.0 * math.sin(self.anim_clock * 7.0)
        part(assets.cube, J["head"], (-0.20, 0.14, 0.04), (0.26, 0.045, 0.04), armor, rot_z=-18.0 + sway, alpha=body_alpha)
        part(assets.cube, J["head"], (-0.19, 0.10, -0.04), (0.24, 0.045, 0.04), armor, rot_z=-28.0 - sway, alpha=body_alpha)

        # Arms & Legs
        for ua, fa, fi in ((J["l_ua"], J["l_fa"], J["l_fi"]), (J["r_ua"], J["r_fa"], J["r_fi"])):
            part(assets.cylinder, ua, (0.14, 0.0, 0.0), (0.13, 0.28, 0.13), skin, rot_z=90.0, alpha=body_alpha)
            part(assets.cylinder, fa, (0.13, 0.0, 0.0), (0.125, 0.26, 0.125), armor, textured=True, spec=1.6, rot_z=90.0, alpha=body_alpha)
            part(assets.sphere, fi, (0.0, 0.0, 0.0), (0.14, 0.14, 0.14), suit, spec=0.9, alpha=body_alpha)

        for th, shn, bt in ((J["l_th"], J["l_shn"], J["l_bt"]), (J["r_th"], J["r_shn"], J["r_bt"])):
            part(assets.cylinder, th, (0.0, -0.20, 0.0), (0.165, 0.40, 0.165), suit, alpha=body_alpha)
            part(assets.cylinder, shn, (0.0, -0.20, 0.0), (0.145, 0.40, 0.145), armor, textured=True, spec=1.6, alpha=body_alpha)
            part(assets.cube, bt, (0.04, 0.02, 0.0), (0.26, 0.11, 0.15), suit, spec=1.1, alpha=body_alpha)

        if xray_active:
            GL.glDisable(GL.GL_DEPTH_TEST)
            bone_col, bone_em = (0.95, 0.98, 1.0), (0.72, 0.92, 1.0)
            part(assets.sphere, J["head"], (0.02, 0.14, 0.0), (0.20, 0.22, 0.19), bone_col, emissive=bone_em)
            part(assets.cube, J["head"], (0.07, 0.04, 0.0), (0.11, 0.08, 0.12), bone_col, emissive=bone_em)
            part(assets.cylinder, J["torso"], (0.0, 0.26, 0.0), (0.06, 0.52, 0.06), bone_col, emissive=bone_em)
            for ry in (0.18, 0.29, 0.40):
                part(assets.cube, J["torso"], (0.02, ry, 0.0), (0.18, 0.04, 0.30), bone_col, emissive=bone_em)
            for ua, fa in ((J["l_ua"], J["l_fa"]), (J["r_ua"], J["r_fa"])):
                part(assets.cylinder, ua, (0.14, 0.0, 0.0), (0.05, 0.26, 0.05), bone_col, emissive=bone_em, rot_z=90.0)
                part(assets.cylinder, fa, (0.13, 0.0, 0.0), (0.045, 0.24, 0.045), bone_col, emissive=bone_em, rot_z=90.0)
            for th, shn in ((J["l_th"], J["l_shn"]), (J["r_th"], J["r_shn"])):
                part(assets.cylinder, th, (0.0, -0.20, 0.0), (0.06, 0.38, 0.06), bone_col, emissive=bone_em)
                part(assets.cylinder, shn, (0.0, -0.20, 0.0), (0.05, 0.38, 0.05), bone_col, emissive=bone_em)
            GL.glEnable(GL.GL_DEPTH_TEST)

        if xray_active or stealth_on:
            GL.glDisable(GL.GL_BLEND)

        if self.freeze_timer > 0.0:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            part(
                assets.cube,
                glm.translate(glm.mat4(1.0), glm.vec3(self.x, self.y + 0.92, self.z)),
                (0.0, 0.0, 0.0), (0.92, 1.90, 0.78),
                (0.35, 0.90, 1.0), spec=2.0, shiny=96.0,
                emissive=(0.12, 0.50, 0.75), alpha=0.42
            )
            GL.glDisable(GL.GL_BLEND)

        shader.set_vec3("emissiveColor", 0.0, 0.0, 0.0)
        shader.set_float("alpha", 1.0)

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
    events = {"hit_stop": 0.0, "shake": 0.0, "flash": 0.0, "xray_trigger": False, "finisher_landed": False}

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
        if hb is None or defender.state in ("KO",):
            continue
        center, rad, mv = hb
        x0, x1, y0, y1 = defender.hurtbox_bounds()
        cx = max(x0, min(center.x, x1))
        cy = max(y0, min(center.y, y1))

        if mv.hit_level == "high" and defender.crouching and defender.on_ground:
            continue

        if (center.x - cx) ** 2 + (center.y - cy) ** 2 <= rad * rad:
            attacker.move_has_hit = True
            _apply_hit(attacker, defender, mv, center.x, center.y, fx, events, finish_him_window, sfx_out)

    for p in fx.projectiles:
        if not p.alive:
            continue
        defender = f2 if p.owner_id == f1.player_id else f1
        attacker = f1 if p.owner_id == f1.player_id else f2
        if defender.state == "KO":
            continue

        x0, x1, y0, y1 = defender.hurtbox_bounds()
        if (y1 - y0) < 1.25 and defender.on_ground and p.y > y1 + 0.05:
            continue

        cx = max(x0, min(p.x, x1))
        cy = max(y0, min(p.y, y1))
        if (p.x - cx) ** 2 + (p.y - cy) ** 2 <= p.radius ** 2:
            p.alive = False
            if defender.blocking:
                defender.hp = max(1.0, defender.hp - 2.5)
                defender.vx = p.direction * 2.2
                sfx_out.append("block")
                fx.spawn_burst(p.x, p.y, 0.0, (0.85, 0.9, 1.0), count=14, speed=4.5)
                events["shake"] = max(events["shake"], 0.12)
            else:
                dmg_map = {"fire": 14.0, "ice": 10.0, "acid": 9.0, "soul": 15.0}
                defender.hp = max(0.0, defender.hp - dmg_map.get(p.kind, 12.0))
                attacker.meter = min(Fighter.MAX_METER, attacker.meter + 10.0)

                if p.kind == "ice" and defender.hp > 0.0 and not finish_him_window:
                    defender.freeze_timer = 1.25
                    defender.state = "IDLE"
                    defender.current_move = None
                    sfx_out.append("iceball")
                    fx.spawn_burst(p.x, p.y, 0.0, (0.30, 0.92, 1.0), count=26, speed=5.5)
                elif p.kind == "acid" and defender.hp > 0.0 and not finish_him_window:
                    defender.poison_timer = 2.6
                    defender.vx = p.direction * 3.0
                    defender.state = "HIT_STUN"
                    defender.state_time = 0.0
                    defender._stun_duration = 0.28
                    sfx_out.append("acid")
                    fx.spawn_burst(p.x, p.y, 0.0, (0.22, 1.0, 0.28), count=24, speed=5.5)
                else:
                    defender.burn_timer = 1.2 if p.kind == "fire" else 0.0
                    defender.vx = p.direction * 4.8
                    defender.vy = 3.2
                    defender.y += 0.02
                    defender.state = "HIT_STUN"
                    defender.state_time = 0.0
                    defender._stun_duration = 0.36
                    sfx_out.append("hit_heavy")
                    _, outer_c, _ = PROJ_COLORS.get(p.kind, PROJ_COLORS["fire"])
                    fx.spawn_burst(p.x, p.y, 0.0, outer_c, count=28, speed=6.2)

                events["hit_stop"] = max(events["hit_stop"], 0.05)
                events["shake"] = max(events["shake"], 0.22)
                events["flash"] = max(events["flash"], 0.35)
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
        attacker.meter = min(Fighter.MAX_METER, attacker.meter + mv.meter_gain * 0.4)
        sfx_out.append("block")
        fx.spawn_burst(hx, hy, 0.0, (0.75, 0.88, 1.0), count=12, speed=4.2)
        events["hit_stop"] = max(events["hit_stop"], 0.03)
        events["shake"] = max(events["shake"], 0.08)
        return

    defender.hp = max(0.0, defender.hp - mv.damage)
    defender.freeze_timer = 0.0
    defender.stealth_timer = 0.0    # Getting hit breaks Reptile's invisibility!
    attacker.meter = min(Fighter.MAX_METER, attacker.meter + mv.meter_gain)
    defender.meter = min(Fighter.MAX_METER, defender.meter + mv.damage * 0.45)

    attacker.combo_count = attacker.combo_count + 1 if attacker.combo_timer > 0.0 else 1
    attacker.combo_timer = 1.35

    fx.spawn_burst(hx, hy, 0.0, (0.88, 0.06, 0.08), count=16, speed=5.8)
    fx.spawn_burst(hx, hy, 0.0, (1.0, 0.82, 0.25), count=10, speed=6.5)

    heavy = mv.name in ("UPPERCUT", "KICK", "XRAY", "SWEEP", "SIGNATURE")
    if mv.triggers_xray:
        sfx_out.append("xray_crunch")
        events["xray_trigger"] = True
    else:
        sfx_out.append("hit_heavy" if heavy else "hit_light")

    events["hit_stop"] = max(events["hit_stop"], 0.085 if heavy else 0.04)
    events["shake"] = max(events["shake"], 0.34 if heavy else 0.14)
    events["flash"] = max(events["flash"], 0.55 if heavy else 0.20)

    if finish_him_window or defender.hp <= 0.0:
        _handle_ko_or_finisher(
            attacker, defender,
            attacker.facing * max(mv.knockback_x, 5.5),
            max(mv.launch_y, 9.5),
            finish_him_window and mv.name in ("UPPERCUT", "XRAY", "KICK"),
            events,
        )
        return

    defender.current_move = None
    defender.vx = attacker.facing * mv.knockback_x
    if mv.launch_y > 0.5:
        defender.vy = mv.launch_y
        defender.y += 0.03
        defender.state = "KNOCKDOWN" if mv.name in ("UPPERCUT", "SWEEP", "XRAY", "SIGNATURE") else "HIT_STUN"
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
