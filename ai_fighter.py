"""ai_fighter.py - Pure-NumPy Neural Network + Anti-Spam Tactical Memory & Multi-Route Combo AI.

Architecture (Zero external ML dependencies - pure NumPy):
  12 Combat State Inputs  -->  Linear(12, 32) + ReLU  -->  Linear(32, 9) + Softmax
                                                            └── 9 Tactical Fighting Actions

Three Distinct Behavioral Difficulty Archetypes:
  - EASY   (NOVICE BRAWLER)       : Eager single-hit striker, telegraphed approaches, no crouch-block
                                    against low sweeps, no special cancels, natural whiff breathers.
  - MEDIUM (TACTICAL DUELIST)     : Fighter-specific martial-arts spacing, rotating 2-to-3 hit combos,
                                    occasional signature cancels, and balanced high/low guard reads.
  - HARD   (ADAPTIVE GRANDMASTER) : Hit-confirmed multi-route 3-to-6 hit combos (Jump-In links, Special/
                                    Signature/Arcane/X-Ray cancels, Spear & Freeze stun conversions,
                                    mid-string block mixups), Anti-Spam Move Freshness memory, okizeme
                                    wakeup spacing, and live 5-Habit Online Player Pattern Adaptation.
"""
import os

import numpy as np

from arena import PitArena
from fighter import Fighter, Projectile

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(HERE, "resources", "ai_weights")

ACTION_NAMES = [
    "IDLE",         # 0
    "ADVANCE",      # 1: Walk forward to close distance
    "RETREAT",      # 2: Footsie backstep / shimmy spacing
    "BLOCK",        # 3: Stand/crouch guard
    "JUMP_IN",      # 4: Aerial jump-kick approach / orb evasion
    "JAB_COMBO",    # 5: Hit-confirmed multi-route martial-arts combo
    "KICK_SWEEP",   # 6: Mid Roundhouse Kick or Low Leg Sweep
    "UPPERCUT",     # 7: Anti-air & heavy punish Rising Uppercut
    "SPECIAL",      # 8: Elemental Orb / Signature / L1 Arcane / X-Ray
]

HABIT_KEYS = ("JUMP", "HI-BLK", "CROUCH", "ZONER", "AGGRO")

MOVE_COOLDOWN_DURATIONS = {
    "PUNCH_CHAIN": 0.75,
    "KICK":        1.15,
    "SWEEP":       2.30,
    "UPPERCUT":    2.20,
    "JUMP_IN":     2.35,
    "SPECIAL":     3.60,
    "SIGNATURE":   5.10,
    "ARCANE":      7.60,
    "XRAY":       12.00,
}

DIFFICULTY_PROFILES = {
    "EASY": {
        "weights_file": "easy_ai.npz",
        "style_tag": "NOVICE BRAWLER",
        "decision_interval": 0.46,
        "temperature": 1.85,
        "hesitation": 0.38,
        "block_damp": 1.75,
        "crouch_guard_rate": 0.0,      # Novice never crouch-blocks low leg sweeps!
        "adapt_strength": 0.0,
        "max_combo_hits": 1,           # Single telegraphed strikes (rare 2-hit)
        "combo_follow_chance": 0.15,
        "archetype_mastery": 0.15,
    },
    "MEDIUM": {
        "weights_file": "medium_ai.npz",
        "style_tag": "TACTICAL DUELIST",
        "decision_interval": 0.25,
        "temperature": 0.98,
        "hesitation": 0.16,
        "block_damp": 0.55,
        "crouch_guard_rate": 0.55,     # Reads low sweeps ~55% of the time
        "adapt_strength": 0.45,        # Moderate tactical adjustments
        "max_combo_hits": 2,           # Rotating 2-hit combos + occasional 3-hit signature cancel
        "combo_follow_chance": 0.75,
        "archetype_mastery": 0.70,
    },
    "HARD": {
        "weights_file": "hard_ai.npz",
        "style_tag": "ADAPTIVE GRANDMASTER",
        "decision_interval": 0.11,
        "temperature": 0.56,           # Balanced sharpness: decisive yet allows anti-spam variety!
        "hesitation": 0.02,
        "block_damp": 0.0,
        "crouch_guard_rate": 0.92,     # Sharp high/low defensive reads
        "adapt_strength": 1.15,        # Full 5-Habit Online Counter-Adaptation with discharge!
        "max_combo_hits": 3,           # Multi-route 3-to-6 hit combos & special cancels!
        "combo_follow_chance": 0.96,
        "archetype_mastery": 1.0,
    },
}


# ---------------------------------------------------------------------------
# 1. Combat State Feature Extractor (12 Normalized Floats in [0, 1])
# ---------------------------------------------------------------------------
def extract_combat_state(me: Fighter, opp: Fighter, projectiles: list[Projectile]) -> np.ndarray:
    """Converts the live 3D arena state into a 12-float neural network input vector."""
    dist = abs(opp.x - me.x)
    norm_dist = min(1.0, dist / 9.0)

    opp_airborne = 1.0 if (opp.y > 0.22 and opp.state != "KNOCKDOWN") else 0.0
    opp_crouching = 1.0 if opp.crouching else 0.0
    opp_blocking = 1.0 if opp.blocking else 0.0

    opp_threatening = 0.0
    opp_vulnerable_whiff = 0.0
    if opp.state == "ATTACK" and opp.current_move is not None:
        mv = opp.current_move
        if opp.state_time <= mv.startup + mv.active:
            opp_threatening = 1.0
        else:
            opp_vulnerable_whiff = 1.0

    # Note: REELING is still flying across the chain; wait until HIT_STUN/FREEZE/DIZZY to strike!
    opp_helpless = 1.0 if (
        opp.freeze_timer > 0.08
        or opp.state == "DIZZY"
        or (opp.state == "HIT_STUN" and getattr(opp, "_stun_duration", 0.0) > 0.60)
    ) else 0.0

    proj_threat = 0.0
    for p in projectiles:
        if p.alive and p.owner_id != me.player_id:
            moving_at_me = (p.direction > 0 and me.x > p.x) or (p.direction < 0 and me.x < p.x)
            if moving_at_me:
                p_dist = abs(me.x - p.x)
                if p_dist < 6.5:
                    proj_threat = max(proj_threat, 1.0 - p_dist / 6.5)

    can_special = 1.0 if (
        me.can_use_ability("SPECIAL") or me.can_use_ability("SIGNATURE") or me.can_use_ability("ARCANE")
    ) else 0.0
    can_xray = 1.0 if me.can_use_ability("XRAY") else 0.0
    my_hp = max(0.0, min(1.0, me.hp / Fighter.MAX_HP))
    cornered = 1.0 if abs(me.x) > (PitArena.STAGE_RIGHT - 1.4) else 0.0

    return np.array([
        norm_dist,              # 0: Normalized distance
        opp_airborne,           # 1: Opponent airborne
        opp_crouching,          # 2: Opponent crouching (ducks highs!)
        opp_blocking,           # 3: Opponent guarding
        opp_threatening,        # 4: Opponent in active/startup attack frames
        opp_vulnerable_whiff,   # 5: Opponent stuck in whiff recovery frames
        opp_helpless,           # 6: Opponent frozen / dizzy / spear-groggy
        proj_threat,            # 7: Incoming enemy projectile proximity
        can_special,            # 8: Meter available for Special / Signature / Arcane
        can_xray,               # 9: Meter available for X-Ray Bone-Breaker
        my_hp,                  # 10: Own health ratio
        cornered,               # 11: Backed near stage hazard edge
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. Pure-NumPy 2-Layer Policy Network (Forward Pass)
# ---------------------------------------------------------------------------
class PolicyMLP:
    """2-layer MLP: h = ReLU(x @ W1 + b1), logits = h @ W2 + b2."""

    def __init__(self, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray):
        self.W1 = W1.astype(np.float32)
        self.b1 = b1.astype(np.float32)
        self.W2 = W2.astype(np.float32)
        self.b2 = b2.astype(np.float32)

    def logits(self, state: np.ndarray) -> np.ndarray:
        hidden = np.maximum(0.0, state @ self.W1 + self.b1)
        return hidden @ self.W2 + self.b2

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    @classmethod
    def load(cls, path: str) -> "PolicyMLP":
        data = np.load(path)
        return cls(data["W1"], data["b1"], data["W2"], data["b2"])


def softmax_with_temp(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(temperature, 0.05)
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


# ---------------------------------------------------------------------------
# 3. Runtime AI Fighter Controller (Anti-Spam Variety + Multi-Route Combos)
# ---------------------------------------------------------------------------
class AIFighterController:
    """Drives a Fighter using PolicyMLP + Anti-Spam Variety + Multi-Route Hit-Confirm Combos."""

    def __init__(self, difficulty: str = "MEDIUM", seed: int = 123):
        self.rng = np.random.default_rng(seed)
        self.models: dict[str, PolicyMLP] = {}
        self._load_all_models()
        self.set_difficulty(difficulty)

        # Live telemetry exposed for the On-Screen Neural & Habit-Radar HUD ([B] key)
        self.last_state = np.zeros(12, dtype=np.float32)
        self.last_probs = np.ones(len(ACTION_NAMES), dtype=np.float32) / len(ACTION_NAMES)
        self.chosen_action_idx = 0
        self.chosen_action_name = "IDLE"
        self.tactical_note = "NEUTRAL SPACING"
        self.adaptation_read = ""

        self.reset_habits()

    def _load_all_models(self):
        for diff, prof in DIFFICULTY_PROFILES.items():
            wpath = os.path.join(WEIGHTS_DIR, prof["weights_file"])
            if not os.path.exists(wpath):
                from train_ai import train_and_save_all
                train_and_save_all()
                break
        for diff, prof in DIFFICULTY_PROFILES.items():
            wpath = os.path.join(WEIGHTS_DIR, prof["weights_file"])
            self.models[diff] = PolicyMLP.load(wpath)

    def set_difficulty(self, difficulty: str):
        self.difficulty = difficulty.upper()
        self.profile = DIFFICULTY_PROFILES[self.difficulty]
        self._timer = 0.0

    @property
    def style_tag(self) -> str:
        return self.profile["style_tag"]

    def reset_habits(self):
        self.habits: dict[str, float] = {k: 0.0 for k in HABIT_KEYS}
        self._prev_opp_state = "IDLE"
        self._prev_opp_move = None
        self._prev_my_state = "IDLE"
        self._prev_my_move = None
        self._timer = 0.0
        self._held_action = 0
        self._pulse_attack = False

        # Anti-spam move freshness & tactical cooldown memory
        self.move_cooldowns: dict[str, float] = {k: 0.0 for k in MOVE_COOLDOWN_DURATIONS}
        self.recent_offense: list[str] = []

        # State-synchronized multi-route combo & jump-in sequencer
        self._combo_plan: list[str] = []
        self._combo_route_name: str = ""
        self._combo_fed_for_move: str | None = None
        self._last_combo_route: str = ""
        self._stun_extender_used: bool = False
        self._air_kick_done: bool = False
        self._landing_combo_queued: bool = False

        self._force_low_sweep = False
        self._prefer_evade_signature = False
        self._active_habit_counter: str = ""
        self.adaptation_read = ""

    def _record_my_move_execution(self, me: Fighter, opp: Fighter, dt: float):
        """Tracks actual moves executed by the AI to enforce cooldowns and prevent move spam."""
        for k in self.move_cooldowns:
            if self.move_cooldowns[k] > 0.0:
                self.move_cooldowns[k] = max(0.0, self.move_cooldowns[k] - dt)

        # Reset stun-extender lock once opponent recovers to neutral/active play
        if opp.freeze_timer <= 0.0 and opp.tk_lift_timer <= 0.0 and opp.state in (
            "IDLE", "WALK_FWD", "WALK_BACK", "CROUCH", "BLOCK", "JUMP", "ATTACK"
        ):
            self._stun_extender_used = False

        # Mark stun extender used whenever opponent gets frozen or spear-reeled so we finish cleanly!
        if opp.freeze_timer > 0.05 or opp.state == "REELING" or opp.tk_lift_timer > 0.05:
            self._stun_extender_used = True

        # Detect AI jump onset
        if me.state == "JUMP" and self._prev_my_state != "JUMP":
            self.move_cooldowns["JUMP_IN"] = MOVE_COOLDOWN_DURATIONS["JUMP_IN"]
            self._push_recent_offense("JUMP_IN")
            self._air_kick_done = False

        # Detect AI attack move onset
        cur_mv = me.current_move.name if (me.state == "ATTACK" and me.current_move) else None
        if cur_mv is not None and cur_mv != self._prev_my_move:
            tag = "PUNCH_CHAIN" if cur_mv in ("PUNCH", "COMBO_PUNCH", "COMBO_FINISHER") else cur_mv
            if tag in self.move_cooldowns:
                # Only stamp PUNCH_CHAIN cooldown on the starter PUNCH so hits 2 & 3 flow freely
                if cur_mv == "PUNCH" or tag != "PUNCH_CHAIN":
                    self.move_cooldowns[tag] = MOVE_COOLDOWN_DURATIONS[tag]
            if cur_mv not in ("COMBO_PUNCH", "COMBO_FINISHER"):
                self._push_recent_offense(tag)

            # Partially discharge the targeted player habit once we fire its counter-move
            # so we mix up our next exchange instead of repeating the same counter 5 times!
            if self._active_habit_counter:
                hk = self._active_habit_counter
                if (
                    (hk == "HI-BLK" and cur_mv in ("SWEEP", "SIGNATURE", "ARCANE"))
                    or (hk == "CROUCH" and cur_mv in ("KICK", "UPPERCUT", "ARCANE"))
                    or (hk == "JUMP" and cur_mv == "UPPERCUT")
                    or (hk == "ZONER" and cur_mv in ("SIGNATURE", "ARCANE", "SPECIAL"))
                    or (hk == "AGGRO" and cur_mv in ("PUNCH", "UPPERCUT", "KICK"))
                ):
                    self.habits[hk] *= 0.56
                    self._active_habit_counter = ""

        # Track whether an aerial jump-in strike landed so we link into a ground combo on touchdown!
        if not me.on_ground and me.state == "ATTACK" and me.move_has_hit:
            self._landing_combo_queued = True

        self._prev_my_state = me.state
        self._prev_my_move = cur_mv

    def _push_recent_offense(self, tag: str):
        self.recent_offense.append(tag)
        if len(self.recent_offense) > 6:
            self.recent_offense.pop(0)

    def _observe_opponent_habits(self, me: Fighter, opp: Fighter, dt: float):
        """Online 5-Habit Pattern Tracker combining continuous posture integration + discrete action spikes."""
        decay = min(1.0, dt * 0.25)
        for k in HABIT_KEYS:
            self.habits[k] = max(0.0, self.habits[k] * (1.0 - decay))

        dist = abs(opp.x - me.x)

        # Continuous posture habits (Standing Guard Turtle vs Crouch-Camper)
        if opp.blocking and not opp.crouching:
            self.habits["HI-BLK"] = min(1.0, self.habits["HI-BLK"] + dt * 0.95)
        if opp.crouching:
            self.habits["CROUCH"] = min(1.0, self.habits["CROUCH"] + dt * 0.95)

        # Discrete action-onset spikes (Jump-ins, Orb/Arcane Zoning, Close Button-Mashing!)
        if opp.state == "JUMP" and self._prev_opp_state != "JUMP":
            self.habits["JUMP"] = min(1.0, self.habits["JUMP"] + 0.30)

        cur_mv = opp.current_move.name if (opp.state == "ATTACK" and opp.current_move) else None
        if cur_mv is not None and cur_mv != self._prev_opp_move:
            if cur_mv in ("SPECIAL", "ARCANE", "SIGNATURE"):
                self.habits["ZONER"] = min(1.0, self.habits["ZONER"] + 0.34)
            elif cur_mv in ("PUNCH", "COMBO_PUNCH", "KICK", "UPPERCUT", "SWEEP") and dist < 2.6:
                self.habits["AGGRO"] = min(1.0, self.habits["AGGRO"] + 0.25)

        self._prev_opp_state = opp.state
        self._prev_opp_move = cur_mv

    # ------------------------------------------------------------------
    # Multi-Route Combo Planner & Live Hit-Confirm / Block-Mixup Sequencer
    # ------------------------------------------------------------------
    def _plan_combo_route(self, me: Fighter, opp: Fighter, from_stun_or_air: bool = False) -> list[str]:
        """Selects a varied, character-authentic combo chain without repeating the previous route."""
        if self.difficulty == "EASY":
            self._combo_route_name = "SINGLE_JAB"
            return ["COMBO_PUNCH"] if self.rng.random() < self.profile["combo_follow_chance"] else []

        cd = self.move_cooldowns
        arch = me.archetype
        candidates: list[tuple[str, list[str], float]] = []

        if self.difficulty == "MEDIUM":
            candidates.append(("JAB_CROSS", ["COMBO_PUNCH"], 1.3))
            candidates.append(("JAB_ROUNDHOUSE", ["KICK"], 1.1))
            if cd["SWEEP"] <= 0.3:
                candidates.append(("JAB_SWEEP_MIX", ["SWEEP"], 0.95))
            if me.can_use_ability("SIGNATURE") and cd["SIGNATURE"] <= 0.0 and not self._stun_extender_used:
                candidates.append(("MED_SIG_CANCEL", ["COMBO_PUNCH", "SIGNATURE"], 0.90))
            if from_stun_or_air:
                candidates.append(("MED_UPPER_FINISH", ["COMBO_PUNCH", "UPPERCUT"], 1.25))
        else:
            # HARD (Adaptive Grandmaster): Rich 6-Route Rotating Martial-Arts Combo Tree!
            candidates.append(("TORNADO_3HIT", ["COMBO_PUNCH", "COMBO_FINISHER"], 1.45))
            if cd["UPPERCUT"] <= 0.6 or from_stun_or_air:
                candidates.append(("DRAGON_UPPER", ["COMBO_PUNCH", "UPPERCUT"], 1.40))
            if cd["SWEEP"] <= 0.2 and not from_stun_or_air:
                candidates.append(("HIGH_MID_LOW", ["COMBO_PUNCH", "SWEEP"], 1.05))

            # Metered Special / Signature / Arcane / X-Ray Hit-Confirm Cancels (obeys real ability cooldowns!)
            if not self._stun_extender_used:
                if me.can_use_ability("SIGNATURE") and cd["SIGNATURE"] <= 0.0:
                    sig_w = 1.55 if arch in ("scorpion", "subzero", "raiden", "ermac") else 1.15
                    candidates.append(("SIGNATURE_CANCEL", ["COMBO_PUNCH", "SIGNATURE"], sig_w))
                if arch == "subzero" and me.can_use_ability("SPECIAL") and cd["SPECIAL"] <= 0.0:
                    candidates.append(("CRYO_FREEZE_LINK", ["COMBO_PUNCH", "SPECIAL"], 1.35))
                elif arch == "reptile" and me.can_use_ability("SPECIAL") and cd["SPECIAL"] <= 0.0:
                    candidates.append(("VENOM_KICK_CANCEL", ["KICK", "SPECIAL"], 1.20))

            if me.can_use_ability("ARCANE") and cd["ARCANE"] <= 0.0:
                candidates.append(("ARCANE_CANCEL", ["COMBO_PUNCH", "ARCANE"], 1.30))

            if me.can_use_ability("XRAY") and cd["XRAY"] <= 0.0 and (
                opp.hp <= Fighter.MAX_HP * 0.45 or me.hp <= Fighter.MAX_HP * 0.38 or from_stun_or_air
            ):
                candidates.append(("XRAY_FINISHER", ["COMBO_PUNCH", "XRAY"], 1.85))

        # Filter out the immediately previous combo route whenever alternatives exist so combos stay fresh!
        if len(candidates) > 1:
            fresh = [c for c in candidates if c[0] != self._last_combo_route]
            if fresh:
                candidates = fresh

        weights = np.array([c[2] for c in candidates], dtype=np.float64)
        weights /= weights.sum()
        pick_idx = int(self.rng.choice(len(candidates), p=weights))
        r_name, r_steps, _ = candidates[pick_idx]
        self._last_combo_route = r_name
        self._combo_route_name = r_name
        return list(r_steps)

    @staticmethod
    def _stage_to_cmd(stage_key: str) -> dict:
        return {
            "COMBO_PUNCH":    {"punch": True},
            "COMBO_FINISHER": {"punch": True},
            "KICK":           {"kick": True},
            "SWEEP":          {"down": True, "kick": True},
            "UPPERCUT":       {"uppercut": True},
            "SPECIAL":        {"special": True},
            "SIGNATURE":      {"signature": True},
            "ARCANE":         {"arcane": True},
            "XRAY":           {"xray": True},
        }.get(stage_key, {"punch": True})

    def _step_active_combo(self, me: Fighter, opp: Fighter) -> dict | None:
        """Feeds the next combo stage once per move with live hit-confirm, block-mixup, and whiff abort."""
        if me.state != "ATTACK" or me.current_move is None:
            self._combo_plan.clear()
            self._combo_fed_for_move = None
            return None

        if not self._combo_plan:
            return {}

        mv = me.current_move
        mv_n = mv.name
        if self._combo_fed_for_move == mv_n:
            return {}

        # Wait until the cancel buffer window opens
        if me.state_time < 0.055:
            return {}

        # 1. Clean Hit-Confirm! Advance the planned combo chain!
        if me.move_has_hit:
            nxt = self._combo_plan.pop(0)
            self._combo_fed_for_move = mv_n
            self.tactical_note = f"COMBO: {self._combo_route_name} -> {nxt}!"
            return self._stage_to_cmd(nxt)

        # 2. Opponent Blocked Our Strike -> Smart Block-String Mixup / Meter Conservation!
        if opp.blocking and me.state_time >= mv.startup + 0.025 and abs(opp.x - me.x) < 1.85:
            self._combo_fed_for_move = mv_n
            # Never waste metered enders or unsafe uppercuts into a blocking opponent!
            if self.difficulty == "HARD" or (self.difficulty == "MEDIUM" and self.rng.random() < 0.5):
                if not opp.crouching and self.move_cooldowns["SWEEP"] <= 0.0:
                    self._combo_plan.clear()
                    self.tactical_note = "BLOCK MIXUP: JAB -> LOW SWEEP!"
                    return {"down": True, "kick": True}
                if mv_n == "PUNCH" and self._combo_plan and self._combo_plan[0] == "COMBO_PUNCH":
                    # Safe mid check, then stop string and reset to footsies
                    self._combo_plan.clear()
                    self.tactical_note = "SAFE BLOCK-STRING CHECK"
                    return {"punch": True}
            self._combo_plan.clear()
            return {}

        # 3. Whiff Detection -> Stop swinging into empty air!
        if me.state_time >= mv.startup + mv.active * 0.85 and not me.move_has_hit:
            self._combo_plan.clear()
            self._combo_fed_for_move = mv_n
            return {}

        return {}

    # ------------------------------------------------------------------
    # Tactical Layers: Personality, Online Habit Adaptation & Anti-Spam
    # ------------------------------------------------------------------
    def _apply_archetype_personality(self, logits: np.ndarray, me: Fighter, s: np.ndarray):
        """Shapes Medium & Hard AI around each warrior's authentic Mortal Kombat fighting style."""
        m = self.profile["archetype_mastery"]
        if m <= 0.20:
            # EASY (Novice Brawler): prefers straightforward walk-forward + single jabs/kicks!
            logits[1] += 0.90
            logits[5] += 0.70
            logits[3] -= 0.85
            return

        dist = s[0] * 9.0
        arch = me.archetype
        if arch == "scorpion":
            if 2.4 <= dist <= 4.6 and s[8] > 0.5 and self.move_cooldowns["SIGNATURE"] <= 0.0:
                logits[8] += 0.95 * m
            elif dist < 1.9:
                logits[5] += 0.65 * m
        elif arch == "subzero":
            if dist > 3.1 and s[8] > 0.5 and self.move_cooldowns["SPECIAL"] <= 0.0:
                logits[8] += 1.00 * m
            if s[4] > 0.5 and dist < 2.3:
                logits[3] += 0.55 * m
        elif arch == "raiden":
            if dist > 2.5 and s[8] > 0.5 and (self.move_cooldowns["ARCANE"] <= 0.0 or self.move_cooldowns["SIGNATURE"] <= 0.0):
                logits[8] += 1.05 * m
            if 1.9 <= dist <= 2.9:
                logits[2] += 0.35 * m
        elif arch == "reptile":
            logits[1] += 0.55 * m
            if dist < 2.0:
                logits[5] += 0.55 * m
                logits[6] += 0.50 * m
        elif arch == "ermac":
            if 2.3 <= dist <= 4.7 and s[8] > 0.5 and self.move_cooldowns["SIGNATURE"] <= 0.0:
                logits[8] += 1.00 * m
            if dist < 1.9:
                logits[5] += 0.45 * m

    def _apply_online_adaptation(self, logits: np.ndarray, me: Fighter, opp: Fighter, s: np.ndarray) -> str:
        """Hard/Medium Online Habit Counter-Engine with balanced weights (anti-spam safe!)."""
        adapt = self.profile["adapt_strength"]
        self._force_low_sweep = False
        self._prefer_evade_signature = False
        self._active_habit_counter = ""
        if adapt <= 0.05:
            return ""

        dist = s[0] * 9.0
        top_habit, top_val = max(self.habits.items(), key=lambda kv: kv[1])
        note = ""

        # 1. Counter Jump-Happy Players -> Anti-Air Rising Uppercut!
        if self.habits["JUMP"] > 0.28:
            if s[1] > 0.5 and dist < 2.6:
                logits[7] += 2.8 * adapt
                logits[5] -= 1.8
                self._active_habit_counter = "JUMP"
                note = f"READ: JUMPER ({int(self.habits['JUMP']*100)}%) -> ANTI-AIR!"
            elif dist < 3.3:
                logits[8] -= 1.2 * adapt

        # 2. Counter Standing-Block Turtles -> Low Sweep OR Throw-Bait Mixup (respecting sweep cooldown!)
        if self.habits["HI-BLK"] > 0.30 and dist < 2.35:
            self._active_habit_counter = "HI-BLK"
            if self.move_cooldowns["SWEEP"] <= 0.0:
                logits[6] += 2.1 * adapt
                logits[5] -= 1.4 * adapt
                self._force_low_sweep = True
                note = f"READ: HI-GUARD ({int(self.habits['HI-BLK']*100)}%) -> LOW SWEEP!"
            elif s[8] > 0.5 and self.move_cooldowns["ARCANE"] <= 0.0:
                logits[8] += 1.7 * adapt
                note = f"READ: HI-GUARD ({int(self.habits['HI-BLK']*100)}%) -> ARCANE PRESSURE!"
            else:
                logits[2] += 1.3 * adapt     # Footsie shimmy to bait them out of guard!
                note = f"READ: HI-GUARD ({int(self.habits['HI-BLK']*100)}%) -> SHIMMY BAIT!"

        # 3. Counter Crouch-Campers -> Suppress whiffing highs; rotate Mid Kicks, Jump-In Combos & Arcanes!
        if self.habits["CROUCH"] > 0.30:
            self._active_habit_counter = "CROUCH"
            logits[5] -= 2.4 * adapt         # High jab whiffs over crouchers!
            if dist > 2.2:
                if self.move_cooldowns["JUMP_IN"] <= 0.0:
                    logits[4] += 1.8 * adapt
                if me.archetype not in ("ermac", "raiden"):
                    logits[8] -= 1.6 * adapt
                elif s[8] > 0.5 and self.move_cooldowns["ARCANE"] <= 0.0:
                    logits[8] += 1.5 * adapt
            else:
                if self.move_cooldowns["KICK"] <= 0.0:
                    logits[6] += 1.9 * adapt
                if self.move_cooldowns["UPPERCUT"] <= 0.0:
                    logits[7] += 1.5 * adapt
                if self.move_cooldowns["JUMP_IN"] <= 0.0:
                    logits[4] += 1.2 * adapt
            note = f"READ: CROUCHER ({int(self.habits['CROUCH']*100)}%) -> MID/JUMP-IN!"

        # 4. Counter Projectile Zoners -> Slide/Fly/Jump through orbs & close into melee combos!
        if self.habits["ZONER"] > 0.28 and dist > 2.0:
            self._prefer_evade_signature = True
            self._active_habit_counter = "ZONER"
            if s[7] > 0.15:
                if me.archetype in ("subzero", "raiden", "reptile") and s[8] > 0.5 and self.move_cooldowns["SIGNATURE"] <= 0.0 and dist < 5.2:
                    logits[8] += 2.6 * adapt
                elif self.move_cooldowns["JUMP_IN"] <= 0.0:
                    logits[4] += 2.4 * adapt
                else:
                    logits[3] += 1.8 * adapt
            else:
                logits[1] += 1.4 * adapt     # Walk the zoner down into combo range!
                if s[8] > 0.5 and dist < 5.0 and (self.move_cooldowns["SIGNATURE"] <= 0.0 or self.move_cooldowns["ARCANE"] <= 0.0):
                    logits[8] += 1.3 * adapt
            note = f"READ: ZONER ({int(self.habits['ZONER']*100)}%) -> EVADE & CLOSE!"

        # 5. Counter Close Button-Mashers -> Footsie Backstep Shimmy -> Full Whiff-Punish Combo!
        if self.habits["AGGRO"] > 0.32 and dist < 2.5:
            self._active_habit_counter = "AGGRO"
            if s[5] > 0.5:
                logits[5] += 2.6 * adapt     # Launch full 3-hit whiff-punish combo!
                logits[7] += 1.6 * adapt
                note = f"READ: MASHER ({int(self.habits['AGGRO']*100)}%) -> COMBO PUNISH!"
            elif s[4] > 0.5:
                logits[3] += 2.1 * adapt
                logits[2] += 1.5 * adapt if s[11] < 0.5 else 0.0
                note = f"READ: MASHER ({int(self.habits['AGGRO']*100)}%) -> BAIT & GUARD!"
            elif s[11] < 0.5 and dist < 1.65:
                logits[2] += 1.35 * adapt

        if not note and top_val >= 0.30:
            note = f"TRACKING HABIT: {top_habit} ({int(top_val*100)}%)"
        return note

    def _available_special_submoves(self, me: Fighter, opp: Fighter, dist: float) -> list[tuple[str, float]]:
        """Returns currently off-cooldown metered options with smart range & anti-repeat weights."""
        cd = self.move_cooldowns
        last_off = self.recent_offense[-1] if self.recent_offense else ""
        opts: list[tuple[str, float]] = []

        if self.difficulty != "EASY" and me.can_use_ability("XRAY") and cd["XRAY"] <= 0.0 and dist < 2.15 and not opp.blocking:
            opts.append(("xray", 2.4))

        if self.difficulty != "EASY" and me.can_use_ability("SIGNATURE") and cd["SIGNATURE"] <= 0.0 and last_off != "SIGNATURE":
            if not (self._stun_extender_used and me.archetype in ("scorpion", "ermac")):
                in_sig_range = (1.9 <= dist <= 5.0) if me.archetype in ("scorpion", "ermac", "raiden") else (1.5 <= dist <= 4.4)
                if in_sig_range or self._prefer_evade_signature:
                    w = 2.2 if self._prefer_evade_signature else 1.45
                    opts.append(("signature", w))

        if self.difficulty != "EASY" and me.can_use_ability("ARCANE") and cd["ARCANE"] <= 0.0 and last_off != "ARCANE":
            if 1.6 <= dist <= 5.8:
                opts.append(("arcane", 1.25))

        if me.can_use_ability("SPECIAL") and cd["SPECIAL"] <= 0.0 and last_off != "SPECIAL":
            # Don't throw raw high projectiles point-blank where we'll eat an uppercut, or over a crouching opponent!
            if dist >= 2.35 and not opp.crouching and not (self._stun_extender_used and me.archetype == "subzero"):
                opts.append(("special", 1.15))

        return opts

    def _apply_anti_spam_and_variety(self, logits: np.ndarray, me: Fighter, opp: Fighter, s: np.ndarray):
        """Penalizes recently overused moves, enforces cooldowns, and rewards High/Mid/Low/Footsie rotation!"""
        dist = s[0] * 9.0
        cd = self.move_cooldowns
        last_off = self.recent_offense[-1] if self.recent_offense else ""

        # 1. Cooldown-driven suppression (eliminates back-to-back move spam!)
        if cd["PUNCH_CHAIN"] > 0.0:
            logits[5] -= 1.6 * (cd["PUNCH_CHAIN"] / MOVE_COOLDOWN_DURATIONS["PUNCH_CHAIN"])
        if cd["KICK"] > 0.0 and not self._force_low_sweep:
            logits[6] -= 2.1 * (cd["KICK"] / MOVE_COOLDOWN_DURATIONS["KICK"])
        if cd["SWEEP"] > 0.0 and self._force_low_sweep:
            self._force_low_sweep = False
            logits[6] -= 1.8
        if cd["UPPERCUT"] > 0.0 and s[1] < 0.5:      # Still allow genuine reactive anti-air uppercuts!
            logits[7] -= 3.2
        if cd["JUMP_IN"] > 0.0 and s[7] < 0.25:      # Still allow emergency jump over an incoming orb!
            logits[4] -= 3.4

        # Check if any metered sub-move is actually fresh & appropriate at this distance
        spec_opts = self._available_special_submoves(me, opp, dist)
        if not spec_opts:
            logits[8] -= 5.5
        elif last_off in ("SPECIAL", "SIGNATURE", "ARCANE"):
            # Never stand back chucking 2 specials in a row - follow your projectile/arcane in!
            logits[8] -= 3.4
            logits[1] += 1.35

        # 2. Sliding-Window Repetition Penalties (last 6 offensive moves)
        counts: dict[str, int] = {}
        for m_tag in self.recent_offense:
            counts[m_tag] = counts.get(m_tag, 0) + 1

        if counts.get("PUNCH_CHAIN", 0) >= 2:
            logits[5] -= 1.15 * (counts["PUNCH_CHAIN"] - 1)
        if counts.get("KICK", 0) + counts.get("SWEEP", 0) >= 2:
            logits[6] -= 1.35 * (counts.get("KICK", 0) + counts.get("SWEEP", 0) - 1)
        if counts.get("UPPERCUT", 0) >= 1 and s[1] < 0.5:
            logits[7] -= 1.8 * counts["UPPERCUT"]
        if counts.get("JUMP_IN", 0) >= 2:
            logits[4] -= 1.8 * counts["JUMP_IN"]
        spec_total = counts.get("SPECIAL", 0) + counts.get("SIGNATURE", 0) + counts.get("ARCANE", 0)
        if spec_total >= 2:
            logits[8] -= 1.45 * (spec_total - 1)

        # 3. Smart Martial-Arts Mixup Conditioning & Range Awareness!
        if dist > 2.25:
            # Don't whiff stubby melee normals from outside striking range!
            logits[5] -= 2.8
            logits[6] -= 2.6
            logits[7] -= 3.4
        elif dist <= 1.95 and self.difficulty != "EASY":
            # In close striking range, reward multi-hit combos & high/low mixups over raw single uppercuts!
            if s[1] < 0.5:
                logits[7] -= 0.75
            if last_off == "SWEEP":
                # Conditioned them low -> follow up with a 3-hit Jab/Mid combo or Jump-In!
                logits[5] += 1.35 if opp.crouching < 0.5 else 0.0
                if cd["KICK"] <= 0.0:
                    logits[6] += 0.85
            elif last_off == "PUNCH_CHAIN":
                # Just ran a punch string -> mix into Kick/Low Sweep, Footsie Shimmy, or Signature!
                logits[6] += 1.10
                if s[11] < 0.5:
                    logits[2] += 0.80
            elif last_off in ("KICK", "UPPERCUT"):
                logits[5] += 1.15

    # ------------------------------------------------------------------
    # Main Per-Frame Decision Entry Point
    # ------------------------------------------------------------------
    def decide_commands(self, dt: float, me: Fighter, opp: Fighter, projectiles: list[Projectile]) -> dict:
        """Runs neural inference + anti-spam variety + hit-confirmed multi-route combo execution."""
        self._record_my_move_execution(me, opp, dt)
        self._observe_opponent_habits(me, opp, dt)
        self._timer -= dt
        self._pulse_attack = False

        dist = abs(opp.x - me.x)
        toward_right = (opp.x > me.x)
        fwd_key = "right" if toward_right else "left"
        back_key = "left" if toward_right else "right"

        # A. Aerial Jump-In Strike -> Seamless Ground Combo Link!
        if not me.on_ground and me.state == "JUMP":
            cmd_air = {fwd_key: True} if dist > 0.85 else {}
            if (
                self.difficulty != "EASY"
                and not self._air_kick_done
                and me.vy < 1.2
                and 0.30 <= me.y <= 1.22
                and dist < 1.65
            ):
                self._air_kick_done = True
                cmd_air["kick"] = True
                self.tactical_note = "FLYING JUMP-IN KICK!"
            return cmd_air

        # Touchdown Link: convert a connected Jump-In Kick directly into a full ground combo!
        if self._landing_combo_queued and me.on_ground and me.state in ("IDLE", "WALK_FWD", "WALK_BACK"):
            self._landing_combo_queued = False
            if dist < 1.95 and self.difficulty != "EASY":
                self._combo_plan = self._plan_combo_route(me, opp, from_stun_or_air=True)
                self._combo_fed_for_move = None
                self._timer = 0.22
                self.chosen_action_idx = 5
                self.chosen_action_name = "JAB_COMBO"
                self.tactical_note = f"JUMP-IN LINK -> {self._combo_route_name}!"
                return {"punch": True, fwd_key: dist > 1.2}

        # B. Step Active Multi-Route Combo (Hit-Confirm / Block-Mixup / Whiff-Abort)!
        combo_cmd = self._step_active_combo(me, opp)
        if combo_cmd is not None:
            return combo_cmd

        # C. Wait cleanly while Scorpion's chain reels the impaled opponent into melee range!
        if opp.state == "REELING":
            self.tactical_note = "REELING TARGET -> READY COMBO!"
            return {}

        # D. Knockdown Okizeme Discipline: never spam attacks/orbs over a prone knocked-down body!
        if opp.state == "KNOCKDOWN" and self.difficulty != "EASY":
            self.tactical_note = "OKIZEME WAKEUP SPACING"
            if dist > 2.05:
                return {fwd_key: True}
            if dist < 1.25 and abs(me.x) < (PitArena.STAGE_RIGHT - 1.2):
                return {back_key: True}
            return {}

        # E. Stun-Confirm Optimal Conversion (Frozen in Ice / Spear-Stunned / Dizzy)!
        opp_stunned_free = (
            opp.freeze_timer > 0.14
            or opp.state == "DIZZY"
            or (opp.state == "HIT_STUN" and getattr(opp, "_stun_duration", 0.0) > 0.60)
        )
        if opp_stunned_free and self.difficulty != "EASY" and me.state in ("IDLE", "WALK_FWD", "WALK_BACK"):
            if dist > 1.38:
                self.tactical_note = "RUSHING IN FOR STUN COMBO!"
                return {fwd_key: True}
            self._combo_plan = self._plan_combo_route(me, opp, from_stun_or_air=True)
            self._combo_fed_for_move = None
            self._timer = 0.24
            self.chosen_action_idx = 5
            self.chosen_action_name = "JAB_COMBO"
            self.tactical_note = f"STUN PUNISH -> {self._combo_route_name}!"
            return {"punch": True}

        # F. Periodic Neural + Personality + Habit + Anti-Spam Inference
        if self._timer <= 0.0:
            self._timer = self.profile["decision_interval"] * float(self.rng.uniform(0.86, 1.14))
            state = extract_combat_state(me, opp, projectiles)
            self.last_state = state

            model = self.models[self.difficulty]
            logits = model.logits(state).copy()
            logits[3] -= self.profile["block_damp"]

            self._apply_archetype_personality(logits, me, state)
            self.adaptation_read = self._apply_online_adaptation(logits, me, opp, state)
            self._apply_anti_spam_and_variety(logits, me, opp, state)

            if state[8] < 0.5 and state[9] < 0.5:
                logits[8] -= 8.0

            probs = softmax_with_temp(logits, self.profile["temperature"])
            self.last_probs = probs

            if self.rng.random() < self.profile["hesitation"]:
                action_idx = 0 if dist < 2.0 else 1
            else:
                action_idx = int(self.rng.choice(len(ACTION_NAMES), p=probs))

            self._held_action = action_idx
            self.chosen_action_idx = action_idx
            self.chosen_action_name = ACTION_NAMES[action_idx]
            self._pulse_attack = True
            self.tactical_note = self.adaptation_read or self._describe_tactic(state, action_idx)

            if action_idx == 5:
                self._combo_plan = self._plan_combo_route(me, opp, from_stun_or_air=False)
                self._combo_fed_for_move = None
            else:
                self._combo_plan.clear()
                self._combo_fed_for_move = None

        return self._action_to_commands(self._held_action, self._pulse_attack, me, opp)

    def _describe_tactic(self, s: np.ndarray, act: int) -> str:
        if act == 7 and s[1] > 0.5:
            return "ANTI-AIR UPPERCUT!"
        if act == 4 and s[7] > 0.2:
            return "AERIAL ORB EVASION"
        if act == 4:
            return "FLYING JUMP-IN APPROACH"
        if act == 3 and (s[4] > 0.5 or s[7] > 0.2):
            return "TACTICAL GUARD"
        if s[5] > 0.5 and act in (5, 6, 7):
            return "WHIFF PUNISH COMBO!"
        if act == 5 and self._combo_route_name:
            return f"COMBO: {self._combo_route_name}"
        if act == 6 and (s[3] > 0.5 or self._force_low_sweep):
            return "LOW SWEEP GUARD-BREAK!"
        if act == 8:
            return "X-RAY FINISHER!" if (s[9] > 0.5 and s[0] < 0.25) else "ELEMENTAL / ARCANE MIXUP"
        if act == 1:
            return "CLOSING DISTANCE"
        if act == 2:
            return "FOOTSIE SHIMMY SPACING"
        return f"{self.style_tag} STANCE"

    def _action_to_commands(self, act: int, pulse: bool, me: Fighter, opp: Fighter) -> dict:
        toward_right = (opp.x > me.x)
        fwd_key = "right" if toward_right else "left"
        back_key = "left" if toward_right else "right"
        dist = abs(opp.x - me.x)

        cmd = {}
        if act == 1:                            # ADVANCE
            cmd[fwd_key] = True
        elif act == 2:                          # RETREAT / SHIMMY
            cmd[back_key] = True
        elif act == 3:                          # BLOCK (difficulty-scaled low-guard awareness!)
            cmd["block"] = True
            if opp.crouching and dist < 2.2 and self.rng.random() < self.profile["crouch_guard_rate"]:
                cmd["down"] = True
        elif act == 4 and pulse:                # JUMP_IN
            cmd["up"] = True
            cmd[fwd_key] = True
        elif act == 5 and pulse:                # JAB_COMBO (multi-route hit-confirm chain!)
            if dist > 1.30:
                cmd[fwd_key] = True
            cmd["punch"] = True
        elif act == 6 and pulse:                # KICK or LOW SWEEP (respects sweep cooldown!)
            want_sweep = (
                self.move_cooldowns["SWEEP"] <= 0.0
                and (
                    self._force_low_sweep
                    or (opp.blocking and not opp.crouching and dist < 2.15 and self.difficulty != "EASY")
                )
            )
            if want_sweep:
                cmd["down"] = True
                cmd["kick"] = True
            else:
                cmd["kick"] = True
                # On Hard, occasionally cancel a connected Roundhouse Kick into Signature/Special!
                if self.difficulty == "HARD" and not self._stun_extender_used:
                    if me.can_use_ability("SIGNATURE") and self.move_cooldowns["SIGNATURE"] <= 0.0 and self.rng.random() < 0.40:
                        self._combo_plan = ["SIGNATURE"]
                        self._combo_route_name = "KICK_SIG_CANCEL"
                        self._combo_fed_for_move = None
        elif act == 7 and pulse:                # UPPERCUT
            cmd["uppercut"] = True
        elif act == 8 and pulse:                # Fresh Metered Option Selector (no back-to-back spam!)
            opts = self._available_special_submoves(me, opp, dist)
            if opts:
                names = [o[0] for o in opts]
                w = np.array([o[1] for o in opts], dtype=np.float64)
                w /= w.sum()
                picked = str(self.rng.choice(names, p=w))
                cmd[picked] = True
            else:
                # Fallback if meter option was suppressed mid-interval: advance instead of spamming!
                cmd[fwd_key] = True
        return cmd
