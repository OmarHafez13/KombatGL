"""ai_fighter.py - Pure-NumPy Neural Network + Online 5-Habit Adaptive Fighting AI.

Architecture (Zero external ML dependencies - pure NumPy):
  12 Combat State Inputs  -->  Linear(12, 32) + ReLU  -->  Linear(32, 9) + Softmax
                                                            └── 9 Tactical Fighting Actions

Three Distinct Behavioral Difficulty Archetypes:
  - EASY   (NOVICE BRAWLER)       : Eager single-hit striker, telegraphed approaches, no crouch-block
                                    against low sweeps, no multi-hit cancels, natural whiff breathers.
  - MEDIUM (TACTICAL DUELIST)     : Fighter-specific martial-arts spacing (Spear / Cryo / Thunder /
                                    Stealth / Mystic), 2-hit combos, balanced high/low guard & footsies.
  - HARD   (ADAPTIVE GRANDMASTER) : Full 3-hit combo conversions, stun-confirm optimal punishes, AND
                                    live 5-Habit Online Player Pattern Adaptation (learns & counters
                                    Jump-ins, High-Guard Turtling, Crouch-Camping, Orb Zoning & Mashing!).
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
    "JUMP_IN",      # 4: Aerial approach / jump over projectiles
    "JAB_COMBO",    # 5: 1-to-3 hit martial-arts chain combo
    "KICK_SWEEP",   # 6: Mid Roundhouse Kick or Low Leg Sweep
    "UPPERCUT",     # 7: Anti-air & heavy punish Rising Uppercut
    "SPECIAL",      # 8: Elemental Orb / Signature / L1 Arcane / X-Ray
]

HABIT_KEYS = ("JUMP", "HI-BLK", "CROUCH", "ZONER", "AGGRO")

DIFFICULTY_PROFILES = {
    "EASY": {
        "weights_file": "easy_ai.npz",
        "style_tag": "NOVICE BRAWLER",
        "decision_interval": 0.48,
        "temperature": 1.95,
        "hesitation": 0.42,
        "block_damp": 1.75,
        "crouch_guard_rate": 0.0,      # Novice never crouch-blocks low leg sweeps!
        "adapt_strength": 0.0,
        "max_combo_hits": 1,           # Throws single telegraphed punches/kicks only
        "combo_follow_chance": 0.0,
        "archetype_mastery": 0.15,
    },
    "MEDIUM": {
        "weights_file": "medium_ai.npz",
        "style_tag": "TACTICAL DUELIST",
        "decision_interval": 0.28,
        "temperature": 1.05,
        "hesitation": 0.20,
        "block_damp": 0.65,
        "crouch_guard_rate": 0.55,     # Reads low sweeps ~55% of the time
        "adapt_strength": 0.35,        # Light tactical adjustments
        "max_combo_hits": 2,           # Clean 2-hit martial-arts combos
        "combo_follow_chance": 0.60,
        "archetype_mastery": 0.65,     # Uses character-specific spacing & signature tools
    },
    "HARD": {
        "weights_file": "hard_ai.npz",
        "style_tag": "ADAPTIVE GRANDMASTER",
        "decision_interval": 0.11,
        "temperature": 0.34,
        "hesitation": 0.03,
        "block_damp": 0.0,
        "crouch_guard_rate": 0.92,     # Sharp high/low defensive reads
        "adapt_strength": 1.45,        # Full 5-Habit Online Counter-Adaptation!
        "max_combo_hits": 3,           # Full 3-hit Tornado Hook-Kick & Uppercut chains!
        "combo_follow_chance": 0.94,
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

    opp_airborne = 1.0 if opp.y > 0.22 else 0.0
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

    opp_helpless = 1.0 if (
        opp.freeze_timer > 0.0 or opp.state in ("DIZZY", "REELING")
        or (opp.state == "HIT_STUN" and getattr(opp, "_stun_duration", 0.0) > 0.65)
    ) else 0.0

    proj_threat = 0.0
    for p in projectiles:
        if p.alive and p.owner_id != me.player_id:
            moving_at_me = (p.direction > 0 and me.x > p.x) or (p.direction < 0 and me.x < p.x)
            if moving_at_me:
                p_dist = abs(me.x - p.x)
                if p_dist < 6.5:
                    proj_threat = max(proj_threat, 1.0 - p_dist / 6.5)

    can_special = 1.0 if me.meter >= 25.0 else 0.0
    can_xray = 1.0 if me.meter >= 75.0 else 0.0
    my_hp = max(0.0, min(1.0, me.hp / 100.0))
    cornered = 1.0 if abs(me.x) > (PitArena.STAGE_RIGHT - 1.4) else 0.0

    return np.array([
        norm_dist,              # 0: Normalized distance
        opp_airborne,           # 1: Opponent airborne
        opp_crouching,          # 2: Opponent crouching (ducks highs!)
        opp_blocking,           # 3: Opponent guarding
        opp_threatening,        # 4: Opponent in active/startup attack frames
        opp_vulnerable_whiff,   # 5: Opponent stuck in whiff recovery frames
        opp_helpless,           # 6: Opponent frozen / dizzy / spear-stunned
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
# 3. Runtime AI Fighter Controller (Distinct Archetypes + 5-Habit Adaptation)
# ---------------------------------------------------------------------------
class AIFighterController:
    """Drives a Fighter using PolicyMLP + Archetype Personality + Online 5-Habit Adaptation."""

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
        self._timer = 0.0
        self._held_action = 0
        self._pulse_attack = False
        self._combo_stage_queued = 0
        self._force_low_sweep = False
        self._prefer_evade_signature = False
        self.adaptation_read = ""

    def _observe_opponent_habits(self, me: Fighter, opp: Fighter, dt: float):
        """Online 5-Habit Pattern Tracker combining continuous posture integration + discrete action spikes."""
        decay = min(1.0, dt * 0.24)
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

    def _apply_archetype_personality(self, logits: np.ndarray, me: Fighter, s: np.ndarray):
        """Shapes Medium & Hard AI around each warrior's authentic Mortal Kombat fighting style."""
        m = self.profile["archetype_mastery"]
        if m <= 0.05:
            # EASY (Novice Brawler): prefers straightforward walk-forward + single jabs/kicks!
            logits[1] += 0.95
            logits[5] += 0.75
            logits[3] -= 0.85
            return

        dist = s[0] * 9.0
        arch = me.archetype
        if arch == "scorpion":
            # Harpoon hunter: loves mid-range Spear Pulls & fiery rushdown
            if 2.3 <= dist <= 4.6 and s[8] > 0.5:
                logits[8] += 1.15 * m
            elif dist < 1.8:
                logits[5] += 0.65 * m
        elif arch == "subzero":
            # Cryomancer trapper: patient spacing, Ice Orbs & low Glacial Slides
            if dist > 3.2 and s[8] > 0.5:
                logits[8] += 1.25 * m
            if s[4] > 0.5 and dist < 2.3:
                logits[3] += 0.65 * m
        elif arch == "raiden":
            # Thunder God: dominates mid/long space with Sky Thunderbolts, Electro Orbs & Electric Fly
            if dist > 2.4 and s[8] > 0.5:
                logits[8] += 1.35 * m
            if 1.8 <= dist <= 3.0:
                logits[2] += 0.45 * m
        elif arch == "reptile":
            # Agile ambusher: relentless rushdown, low sweeps & Chameleon Stealth approaches
            logits[1] += 0.55 * m
            if dist < 2.0:
                logits[6] += 0.70 * m
        elif arch == "ermac":
            # Mystic telekinetic zoner: keeps space and punishes approaches with Telekinetic Slam
            if 2.2 <= dist <= 4.8 and s[8] > 0.5:
                logits[8] += 1.25 * m
            if dist < 1.9:
                logits[2] += 0.55 * m

    def _apply_online_adaptation(self, logits: np.ndarray, me: Fighter, opp: Fighter, s: np.ndarray) -> str:
        """Hard/Medium Online Habit Counter-Engine: rewires logits to exploit detected player patterns!"""
        adapt = self.profile["adapt_strength"]
        self._force_low_sweep = False
        self._prefer_evade_signature = False
        if adapt <= 0.05:
            return ""

        dist = s[0] * 9.0
        top_habit, top_val = max(self.habits.items(), key=lambda kv: kv[1])
        note = ""

        # 1. Counter Jump-Happy Players -> Bait & Anti-Air Rising Uppercut / Sky Arcane!
        if self.habits["JUMP"] > 0.28:
            if s[1] > 0.5 and dist < 2.6:
                logits[7] += 3.4 * adapt         # Instant Anti-Air Uppercut!
                logits[5] -= 2.0
                note = f"READ: JUMPER ({int(self.habits['JUMP']*100)}%) -> ANTI-AIR!"
            elif dist < 3.4:
                logits[0] += 0.9 * adapt         # Hold ground ready to anti-air instead of overextending
                logits[8] -= 1.2 * adapt         # Don't get jumped-in on while throwing slow orbs!

        # 2. Counter Standing-Block Turtles -> Force Low Leg Sweeps & Arcane Ground Eruptions!
        if self.habits["HI-BLK"] > 0.30 and dist < 2.35:
            logits[6] += 2.9 * adapt             # KICK_SWEEP with forced low sweep!
            logits[5] -= 2.2 * adapt             # Stop throwing high jabs into standing block!
            if s[8] > 0.5:
                logits[8] += 1.2 * adapt
            self._force_low_sweep = True
            note = f"READ: HI-GUARD ({int(self.habits['HI-BLK']*100)}%) -> LOW SWEEP!"

        # 3. Counter Crouch-Campers -> Never whiff high jabs/orbs; hit with Mid Kicks & Overheads!
        if self.habits["CROUCH"] > 0.30:
            logits[5] -= 3.0 * adapt             # High PUNCH whiffs over crouchers - suppress it!
            if dist > 2.4:
                logits[4] += 1.6 * adapt         # Jump-in aerial approach!
                if me.archetype not in ("ermac", "raiden"):
                    logits[8] -= 1.8 * adapt     # Don't waste high projectiles over a ducking opponent!
            else:
                logits[6] += 2.6 * adapt         # Mid Roundhouse Kick connects cleanly on crouchers!
                logits[7] += 1.8 * adapt         # Mid Rising Uppercut launches crouchers!
            note = f"READ: CROUCHER ({int(self.habits['CROUCH']*100)}%) -> MID/AIR!"

        # 4. Counter Projectile Zoners -> Slide/Fly/Jump through orbs & punish recovery!
        if self.habits["ZONER"] > 0.28 and dist > 2.0:
            self._prefer_evade_signature = True
            if s[7] > 0.15:                      # Projectile actively in the air!
                if me.archetype in ("subzero", "raiden", "reptile") and s[8] > 0.5 and dist < 5.0:
                    logits[8] += 3.2 * adapt     # Sub-Zero Slide UNDER orb / Electric Fly / Stealth!
                else:
                    logits[4] += 2.8 * adapt     # Jump forward over the orb!
            elif s[8] > 0.5 and dist < 5.2:
                logits[8] += 1.9 * adapt         # Counter-snipe with Spear / Telekinesis / Sky Thunderbolt!
            note = f"READ: ZONER ({int(self.habits['ZONER']*100)}%) -> EVADE PUNISH!"

        # 5. Counter Close Button-Mashers -> Footsie Backstep Shimmy -> Whiff-Punish Combo!
        if self.habits["AGGRO"] > 0.32 and dist < 2.5:
            if s[5] > 0.5:                       # They just whiffed! PUNISH MAX!
                logits[5] += 3.0 * adapt
                logits[7] += 2.6 * adapt
                note = f"READ: MASHER ({int(self.habits['AGGRO']*100)}%) -> WHIFF PUNISH!"
            elif s[4] > 0.5:
                logits[3] += 2.4 * adapt
                logits[2] += 1.8 * adapt if s[11] < 0.5 else 0.0
                note = f"READ: MASHER ({int(self.habits['AGGRO']*100)}%) -> BAIT & GUARD!"
            elif s[11] < 0.5 and dist < 1.65:
                logits[2] += 1.5 * adapt         # Micro-shimmy back to make their next jab miss!

        if not note and top_val >= 0.30:
            note = f"TRACKING HABIT: {top_habit} ({int(top_val*100)}%)"
        return note

    def decide_commands(self, dt: float, me: Fighter, opp: Fighter, projectiles: list[Projectile]) -> dict:
        """Runs neural inference + personality + habit adaptation and outputs fighter commands."""
        self._observe_opponent_habits(me, opp, dt)
        self._timer -= dt
        self._pulse_attack = False

        # Execute multi-hit combo follow-ups (Medium = 2-hit, Hard = 3-hit Tornado Finisher / Uppercut!)
        if self._combo_stage_queued > 0 and me.state == "ATTACK" and me.current_move:
            mv_n = me.current_move.name
            if mv_n == "PUNCH" and me.state_time > 0.065:
                self._combo_stage_queued -= 1
                return {"punch": True}
            if mv_n == "COMBO_PUNCH" and me.state_time > 0.065:
                self._combo_stage_queued = 0
                if self.difficulty == "HARD" and self.rng.random() < 0.35:
                    return {"uppercut": True}    # Flashy 3-hit Jab -> Cross -> Dragon Uppercut launcher!
                return {"punch": True}           # 3-hit Jab -> Cross -> Spinning Tornado Hook-Kick!

        if self._timer <= 0.0:
            self._timer = self.profile["decision_interval"] * float(self.rng.uniform(0.86, 1.14))
            state = extract_combat_state(me, opp, projectiles)
            self.last_state = state

            model = self.models[self.difficulty]
            logits = model.logits(state).copy()
            logits[3] -= self.profile["block_damp"]

            self._apply_archetype_personality(logits, me, state)
            self.adaptation_read = self._apply_online_adaptation(logits, me, opp, state)

            # Hard AI Stun-Confirm Mastery: never waste a free freeze / spear-stun / dizzy window!
            if self.difficulty == "HARD" and state[6] > 0.5:
                dist = state[0] * 9.0
                if dist > 1.55:
                    logits[1] += 4.5
                elif state[9] > 0.5:
                    logits[8] += 5.0
                else:
                    logits[5] += 3.8
                    logits[7] += 3.6

            if state[8] < 0.5 and state[9] < 0.5:
                logits[8] -= 8.0

            probs = softmax_with_temp(logits, self.profile["temperature"])
            self.last_probs = probs

            if self.rng.random() < self.profile["hesitation"]:
                # Easy mode takes realistic rookie pauses or walks predictably
                action_idx = 0 if abs(opp.x - me.x) < 2.1 else 1
            else:
                action_idx = int(self.rng.choice(len(ACTION_NAMES), p=probs))

            self._held_action = action_idx
            self.chosen_action_idx = action_idx
            self.chosen_action_name = ACTION_NAMES[action_idx]
            self._pulse_attack = True
            self.tactical_note = self.adaptation_read or self._describe_tactic(state, action_idx)

            max_hits = self.profile["max_combo_hits"]
            if action_idx == 5 and max_hits >= 2 and self.rng.random() < self.profile["combo_follow_chance"]:
                self._combo_stage_queued = max_hits - 1
            else:
                self._combo_stage_queued = 0

        return self._action_to_commands(self._held_action, self._pulse_attack, me, opp)

    def _describe_tactic(self, s: np.ndarray, act: int) -> str:
        if act == 7 and s[1] > 0.5:
            return "ANTI-AIR UPPERCUT!"
        if act == 4 and s[7] > 0.2:
            return "AERIAL ORB EVASION"
        if act == 3 and (s[4] > 0.5 or s[7] > 0.2):
            return "TACTICAL GUARD"
        if s[6] > 0.5 and act in (5, 6, 7, 8):
            return "STUN CONVERSION PUNISH!"
        if s[5] > 0.5 and act in (5, 6, 7):
            return "WHIFF PUNISH!"
        if act == 6 and (s[3] > 0.5 or self._force_low_sweep):
            return "LOW SWEEP GUARD-BREAK!"
        if act == 8:
            return "X-RAY FINISHER!" if (s[9] > 0.5 and s[0] < 0.25) else "ELEMENTAL / ARCANE ART"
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
        elif act == 5 and pulse:                # JAB_COMBO (1-hit Easy, 2-hit Medium, 3-hit Hard!)
            if dist > 1.35:
                cmd[fwd_key] = True
            cmd["punch"] = True
        elif act == 6 and pulse:                # KICK or LOW SWEEP
            want_sweep = self._force_low_sweep or (opp.blocking and not opp.crouching and dist < 2.15 and self.difficulty != "EASY")
            if want_sweep:
                cmd["down"] = True
                cmd["kick"] = True
            else:
                cmd["kick"] = True
        elif act == 7 and pulse:                # UPPERCUT
            cmd["uppercut"] = True
        elif act == 8 and pulse:                # SPECIAL, ARCANE (L1), SIGNATURE (R1), or XRAY
            if me.meter >= 75.0 and dist < 2.15 and self.difficulty != "EASY":
                cmd["xray"] = True
            elif self._prefer_evade_signature and me.meter >= 25.0 and me.archetype in ("subzero", "raiden", "reptile", "scorpion", "ermac"):
                # Adaptive anti-zoner counter: Slide under fireball / Electric Fly / Spear / Telekinesis!
                if me.archetype == "raiden" and me.meter >= 28.0 and self.rng.random() < 0.5:
                    cmd["arcane"] = True
                else:
                    cmd["signature"] = True
            elif self.difficulty != "EASY" and me.meter >= 28.0 and 1.8 <= dist <= 5.8 and self.rng.random() < 0.38:
                cmd["arcane"] = True
            elif self.difficulty != "EASY" and me.meter >= 25.0 and 2.1 <= dist <= 4.8 and self.rng.random() < 0.50:
                cmd["signature"] = True
            else:
                cmd["special"] = True
        return cmd
