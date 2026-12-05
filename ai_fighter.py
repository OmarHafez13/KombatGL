"""ai_fighter.py - Pure-NumPy Neural Network + Adaptive Fighting AI for KombatGL.

Architecture (Zero extra ML dependencies - pure NumPy):
  12 Combat State Inputs  -->  Linear(12, 32) + ReLU  -->  Linear(32, 9) + Softmax
                                                            └── 9 Tactical Fighting Actions

Difficulty Modes:
  - EASY   (easy_ai.npz)   : Early-epoch neural checkpoint, 260ms reaction window, high temperature (1.65)
  - MEDIUM (medium_ai.npz) : Mid-trained checkpoint, 130ms reaction window, balanced temperature (0.80)
  - HARD   (hard_ai.npz)   : Fully trained + neuro-refined checkpoint, 45ms reflexes, low temperature (0.30)
                             PLUS live Player-Habit Adaptation (counters jump-ins, projectile spam, & turtling!)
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
    "RETREAT",      # 2: Walk backward / footsie spacing
    "BLOCK",        # 3: Stand/crouch guard
    "JUMP_IN",      # 4: Jump forward over projectiles / aerial approach
    "JAB_COMBO",    # 5: Fast 2-hit Punch combo
    "KICK_SWEEP",   # 6: Heavy Kick (or Low Sweep if opponent blocks high!)
    "UPPERCUT",     # 7: Rising Uppercut (anti-air & heavy punish)
    "SPECIAL",      # 8: Iceball / Fireball (or X-Ray Strike when meter >= 75 & close!)
]

DIFFICULTY_PROFILES = {
    "EASY": {
        "weights_file": "easy_ai.npz",
        "decision_interval": 0.52,     # Relaxed 520 ms reaction cadence
        "temperature": 2.15,           # Exploratory / makes plenty of openings
        "hesitation": 0.48,            # 48% chance to pause/stance instead of pressing buttons
        "block_damp": 1.6,             # Blocks much less often so player combos land cleanly
        "adapt_strength": 0.0,         # Does not counter-adapt
        "combo_follow_chance": 0.15,
    },
    "MEDIUM": {
        "weights_file": "medium_ai.npz",
        "decision_interval": 0.34,     # Balanced 340 ms arcade cadence
        "temperature": 1.30,           # Fair mix of smart moves and punishable openings
        "hesitation": 0.28,            # Natural breathing room between attacks
        "block_damp": 0.85,            # Moderate blocking (not a frustrating turtle!)
        "adapt_strength": 0.25,        # Gentle adaptation
        "combo_follow_chance": 0.45,
    },
    "HARD": {
        "weights_file": "hard_ai.npz",
        "decision_interval": 0.12,     # Sharp 120 ms reflexes (challenging yet fair!)
        "temperature": 0.38,           # Strong tactical policy
        "hesitation": 0.05,            # Relentless pressure
        "block_damp": 0.0,             # Full defensive awareness
        "adapt_strength": 1.25,        # Actively reads & counters player habits!
        "combo_follow_chance": 0.90,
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

    # Distinguish dangerous active/startup frames vs punishable whiff recovery frames!
    opp_threatening = 0.0
    opp_vulnerable_whiff = 0.0
    if opp.state == "ATTACK" and opp.current_move is not None:
        mv = opp.current_move
        if opp.state_time <= mv.startup + mv.active:
            opp_threatening = 1.0
        else:
            opp_vulnerable_whiff = 1.0

    opp_helpless = 1.0 if (opp.freeze_timer > 0.0 or opp.state == "DIZZY") else 0.0

    # Check if an enemy projectile is flying toward `me`
    proj_threat = 0.0
    for p in projectiles:
        if p.alive and p.owner_id != me.player_id:
            moving_at_me = (p.direction > 0 and me.x > p.x) or (p.direction < 0 and me.x < p.x)
            if moving_at_me:
                p_dist = abs(me.x - p.x)
                if p_dist < 6.5:
                    proj_threat = max(proj_threat, 1.0 - p_dist / 6.5)

    can_special = 1.0 if me.meter >= 30.0 else 0.0
    can_xray = 1.0 if me.meter >= 75.0 else 0.0
    my_hp = max(0.0, min(1.0, me.hp / 100.0))
    cornered = 1.0 if abs(me.x) > (PitArena.STAGE_RIGHT - 1.4) else 0.0

    return np.array([
        norm_dist,              # 0: Distance (0 = touching, 1 = far across bridge)
        opp_airborne,           # 1: Opponent jumping -> Anti-air Uppercut cue!
        opp_crouching,          # 2: Opponent ducking -> Mid/Low attack cue!
        opp_blocking,           # 3: Opponent guarding -> Low Sweep guard-break cue!
        opp_threatening,        # 4: Opponent swinging -> Block / Spacing cue!
        opp_vulnerable_whiff,   # 5: Opponent recovering from missed move -> Punish!
        opp_helpless,           # 6: Opponent frozen in ice or dizzy -> Heavy combo / X-Ray!
        proj_threat,            # 7: Incoming fireball/iceball -> Jump-in or Block/Duck!
        can_special,            # 8: Enough meter (30+) for Special projectile
        can_xray,               # 9: Enough meter (75+) for X-Ray Bone-Breaker
        my_hp,                  # 10: Own remaining health ratio
        cornered,               # 11: Backed against the edge of the Pit bridge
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
# 3. Runtime AI Fighter Controller (Loads Easy / Medium / Hard Checkpoints)
# ---------------------------------------------------------------------------
class AIFighterController:
    """Drives a Fighter using a trained PolicyMLP + difficulty profile + habit adaptation."""

    def __init__(self, difficulty: str = "MEDIUM", seed: int = 123):
        self.rng = np.random.default_rng(seed)
        self.models: dict[str, PolicyMLP] = {}
        self._load_all_models()
        self.set_difficulty(difficulty)

        # Live telemetry exposed for Console & Step 6's On-Screen Neural HUD!
        self.last_state = np.zeros(12, dtype=np.float32)
        self.last_probs = np.ones(len(ACTION_NAMES), dtype=np.float32) / len(ACTION_NAMES)
        self.chosen_action_idx = 0
        self.chosen_action_name = "IDLE"
        self.tactical_note = "NEUTRAL SPACING"

        # Player-habit counters (exponential moving averages in [0, 1])
        self.habit_jump = 0.0
        self.habit_proj = 0.0
        self.habit_block = 0.0

        self._timer = 0.0
        self._held_action = 0
        self._pulse_attack = False
        self._combo_tap_pending = False

    def _load_all_models(self):
        # Auto-train weights on first run if missing!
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

    def reset_habits(self):
        self.habit_jump = 0.0
        self.habit_proj = 0.0
        self.habit_block = 0.0
        self._timer = 0.0
        self._held_action = 0

    def _observe_opponent_habits(self, opp: Fighter, dt: float):
        decay = min(1.0, dt * 0.45)
        is_jumping = 1.0 if opp.y > 0.35 else 0.0
        is_proj = 1.0 if (opp.state == "ATTACK" and opp.current_move and opp.current_move.name == "SPECIAL") else 0.0
        is_blocking = 1.0 if opp.blocking else 0.0

        self.habit_jump = (1.0 - decay) * self.habit_jump + decay * is_jumping
        self.habit_proj = (1.0 - decay) * self.habit_proj + decay * is_proj * 3.5
        self.habit_block = (1.0 - decay) * self.habit_block + decay * is_blocking

    def decide_commands(self, dt: float, me: Fighter, opp: Fighter, projectiles: list[Projectile]) -> dict:
        """Runs neural inference on reaction ticks and returns the fighter input dict."""
        self._observe_opponent_habits(opp, dt)
        self._timer -= dt
        self._pulse_attack = False

        # Trigger 2nd hit of Jab Combo if first hit started!
        if self._combo_tap_pending and me.state == "ATTACK" and me.current_move and me.current_move.name == "PUNCH":
            if me.state_time > 0.07:
                self._combo_tap_pending = False
                return {"punch": True}

        if self._timer <= 0.0:
            self._timer = self.profile["decision_interval"] * float(self.rng.uniform(0.85, 1.15))
            state = extract_combat_state(me, opp, projectiles)
            self.last_state = state

            model = self.models[self.difficulty]
            logits = model.logits(state).copy()

            # Soften excessive blocking on Easy/Medium so matches stay action-packed & balanced
            logits[3] -= self.profile["block_damp"]

            # Adaptive Habit Countering (mainly Hard mode!)
            adapt = self.profile["adapt_strength"]
            if adapt > 0.0:
                if self.habit_jump > 0.28 and state[0] < 0.30:
                    logits[7] += 2.2 * adapt     # Boost UPPERCUT vs jump-happy players!
                if self.habit_proj > 0.22 and state[7] > 0.15:
                    logits[4] += 2.4 * adapt     # Boost JUMP_IN over projectile spammers!
                if self.habit_block > 0.35 and state[0] < 0.24:
                    logits[6] += 2.1 * adapt     # Boost LOW SWEEP vs turtling blockers!

            # Mask impossible meter actions cleanly so AI never clicks empty meter
            if state[8] < 0.5 and state[9] < 0.5:
                logits[8] -= 8.0

            probs = softmax_with_temp(logits, self.profile["temperature"])
            self.last_probs = probs

            # Natural breather/hesitation window on Easy & Medium so human player gets openings!
            if self.rng.random() < self.profile["hesitation"]:
                action_idx = 0 if abs(opp.x - me.x) < 2.3 else 1
            else:
                action_idx = int(self.rng.choice(len(ACTION_NAMES), p=probs))
            self._held_action = action_idx
            self.chosen_action_idx = action_idx
            self.chosen_action_name = ACTION_NAMES[action_idx]
            self._pulse_attack = True
            self.tactical_note = self._describe_tactic(state, action_idx)

            if action_idx == 5 and self.rng.random() < self.profile["combo_follow_chance"]:
                self._combo_tap_pending = True
            else:
                self._combo_tap_pending = False

        return self._action_to_commands(self._held_action, self._pulse_attack, me, opp)

    def _describe_tactic(self, s: np.ndarray, act: int) -> str:
        if act == 7 and s[1] > 0.5:
            return "ANTI-AIR UPPERCUT!"
        if act == 4 and s[7] > 0.2:
            return "JUMP OVER PROJECTILE"
        if act == 3 and (s[4] > 0.5 or s[7] > 0.2):
            return "DEFENSIVE GUARD"
        if s[6] > 0.5 and act in (5, 6, 7, 8):
            return "PUNISH FROZEN / DIZZY!"
        if s[5] > 0.5 and act in (5, 6, 7):
            return "WHIFF PUNISH!"
        if act == 6 and s[3] > 0.5:
            return "LOW SWEEP GUARD-BREAK!"
        if act == 8:
            return "X-RAY FINISHER!" if (s[9] > 0.5 and s[0] < 0.25) else "ZONING PROJECTILE"
        if act == 1:
            return "CLOSING DISTANCE"
        if act == 2:
            return "FOOTSIE SPACING"
        return "MARTIAL ARTS STANCE"

    def _action_to_commands(self, act: int, pulse: bool, me: Fighter, opp: Fighter) -> dict:
        toward_right = (opp.x > me.x)
        fwd_key = "right" if toward_right else "left"
        back_key = "left" if toward_right else "right"
        dist = abs(opp.x - me.x)

        cmd = {}
        if act == 1:                            # ADVANCE
            cmd[fwd_key] = True
        elif act == 2:                          # RETREAT
            cmd[back_key] = True
        elif act == 3:                          # BLOCK (crouch-block if opponent crouches!)
            cmd["block"] = True
            if opp.crouching and dist < 2.2:
                cmd["down"] = True
        elif act == 4 and pulse:                # JUMP_IN
            cmd["up"] = True
            cmd[fwd_key] = True
        elif act == 5 and pulse:                # JAB_COMBO
            if dist > 1.35:
                cmd[fwd_key] = True
            cmd["punch"] = True
        elif act == 6 and pulse:                # KICK or LOW SWEEP (breaks standing block!)
            if opp.blocking and not opp.crouching and dist < 2.1:
                cmd["down"] = True
                cmd["kick"] = True
            else:
                cmd["kick"] = True
        elif act == 7 and pulse:                # UPPERCUT
            cmd["uppercut"] = True
        elif act == 8 and pulse:                # SPECIAL, ARCANE (L1), SIGNATURE (R1), or XRAY
            if me.meter >= 75.0 and dist < 2.15:
                cmd["xray"] = True
            elif me.meter >= 28.0 and 1.8 <= dist <= 5.8 and self.rng.random() < 0.36:
                cmd["arcane"] = True            # AI unleashes Graphical L1 Arcane Art!
            elif me.meter >= 25.0 and 2.1 <= dist <= 4.8 and self.rng.random() < 0.48:
                cmd["signature"] = True         # AI uses Spear Pull / Ice Slide / Electric Fly / Telekinesis!
            else:
                cmd["special"] = True
        return cmd
