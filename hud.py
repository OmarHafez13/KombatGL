"""hud.py - 2D Orthographic Mortal Kombat Arcade HUD, Menus & Character Select.

Draws all 2D UI elements in pixel coordinates (0..width, 0..height, top-left origin)
using a single batched dynamic VBO (`GL_DYNAMIC_DRAW`) and `shaders/hud.vs` + `hud.fs`:
  1. Classic MK Top Health Bars (with smooth draining red damage-lag bar & gold border)
  2. Fighter Nameplates, Round Win Medallions, Special/X-Ray Meters, & 99s Center Timer
  3. Center-Screen Arcade Announcements ("ROUND 1", "FIGHT!", "GET OVER HERE!", "FINISH HIM!")
  4. Interactive Mode & Difficulty Menu (Up/Down + Enter OR Mouse Hover/Click!)
  5. Interactive 4-Ninja Character Select Screen (Scorpion, Sub-Zero, Reptile, Ermac!)
  6. Optional Live AI Neural Network Probability Bars ('B' key toggle for TA Viva!)
"""
import ctypes
import math

import glm
import numpy as np
from OpenGL import GL

from ai_fighter import ACTION_NAMES, AIFighterController
from fighter import NINJA_ROSTER, Fighter

_FONT = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "10101", "01010"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11111", "00010", "00100", "00010", "00001", "10001", "01110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00100", "00100"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "[": ("01110", "01000", "01000", "01000", "01000", "01000", "01110"),
    "]": ("01110", "00010", "00010", "00010", "00010", "00010", "01110"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ">": ("10000", "01100", "00110", "00011", "00110", "01100", "10000"),
}

MENU_ITEMS = [
    ("AI_EASY",   "1P VS AI  -  EASY (NOVICE)",     "Chill pace, slow AI reactions, great for combos"),
    ("AI_MEDIUM", "1P VS AI  -  MEDIUM (BALANCED)", "Balanced arcade fight with fair openings"),
    ("AI_HARD",   "1P VS AI  -  HARD (MASTER)",     "Fast reflexes + adapts to your habits!"),
    ("PVP",       "2 PLAYERS -  LOCAL VERSUS",      "P1 (WASD+FGRHET) vs P2 (Arrows+JKUILO)"),
    ("SPECTATE",  "SPECTATE  -  AI VS AI DEMO",     "Watch two trained Neural AIs battle live"),
]


class ArcadeHUD:
    def __init__(self, hud_shader):
        self.shader = hud_shader
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)

        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        self._capacity_bytes = 256 * 1024
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self._capacity_bytes, None, GL.GL_DYNAMIC_DRAW)
        stride = 6 * 4
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(1, 4, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(2 * 4))
        GL.glEnableVertexAttribArray(1)
        GL.glBindVertexArray(0)

        self._verts: list[float] = []
        self._menu_rects: list[tuple[float, float, float, float]] = []
        self._char_rects: list[tuple[float, float, float, float]] = []

    def _begin(self):
        self._verts.clear()

    def _rect(self, x: float, y: float, w: float, h: float, color: tuple):
        if w <= 0.0 or h <= 0.0:
            return
        r, g, b = color[0], color[1], color[2]
        a = color[3] if len(color) > 3 else 1.0
        x2, y2 = x + w, y + h
        self._verts.extend([
            x, y, r, g, b, a,   x, y2, r, g, b, a,   x2, y2, r, g, b, a,
            x, y, r, g, b, a,   x2, y2, r, g, b, a,  x2, y, r, g, b, a,
        ])

    def _rect_vgrad(self, x: float, y: float, w: float, h: float, top_col: tuple, bot_col: tuple):
        if w <= 0.0 or h <= 0.0:
            return
        r1, g1, b1, a1 = top_col[0], top_col[1], top_col[2], (top_col[3] if len(top_col) > 3 else 1.0)
        r2, g2, b2, a2 = bot_col[0], bot_col[1], bot_col[2], (bot_col[3] if len(bot_col) > 3 else 1.0)
        x2, y2 = x + w, y + h
        self._verts.extend([
            x, y, r1, g1, b1, a1,   x, y2, r2, g2, b2, a2,   x2, y2, r2, g2, b2, a2,
            x, y, r1, g1, b1, a1,   x2, y2, r2, g2, b2, a2,  x2, y, r1, g1, b1, a1,
        ])

    def _border(self, x: float, y: float, w: float, h: float, thick: float, color: tuple):
        self._rect(x, y, w, thick, color)
        self._rect(x, y + h - thick, w, thick, color)
        self._rect(x, y, thick, h, color)
        self._rect(x + w - thick, y, thick, h, color)

    @staticmethod
    def text_width(text: str, scale: float) -> float:
        return max(0.0, (len(text) * 6 - 1) * scale)

    def _text(self, x: float, y: float, text: str, scale: float, color: tuple, shadow: bool = True):
        if shadow:
            self._text_raw(x + scale * 0.9, y + scale * 0.9, text, scale, (0.0, 0.0, 0.0, 0.88))
        self._text_raw(x, y, text, scale, color)

    def _text_centered(self, cx: float, y: float, text: str, scale: float, color: tuple, shadow: bool = True):
        tw = self.text_width(text, scale)
        self._text(cx - tw * 0.5, y, text, scale, color, shadow=shadow)

    def _text_raw(self, x: float, y: float, text: str, scale: float, color: tuple):
        cx = x
        for ch in text.upper():
            glyph = _FONT.get(ch, _FONT[" "])
            for row, bits in enumerate(glyph):
                for col, bit in enumerate(bits):
                    if bit == "1":
                        self._rect(cx + col * scale, y + row * scale, scale, scale, color)
            cx += 6.0 * scale

    def _flush(self, width: int, height: int):
        if not self._verts:
            return
        arr = np.array(self._verts, dtype=np.float32)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

        self.shader.use()
        proj = glm.ortho(0.0, float(width), float(height), 0.0, -1.0, 1.0)
        self.shader.set_mat4("projection", proj)

        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        if arr.nbytes > self._capacity_bytes:
            self._capacity_bytes = arr.nbytes * 2
            GL.glBufferData(GL.GL_ARRAY_BUFFER, self._capacity_bytes, None, GL.GL_DYNAMIC_DRAW)
        GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, arr.nbytes, arr)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(arr) // 6)
        GL.glBindVertexArray(0)

        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)

    # ------------------------------------------------------------------
    # 1. Combat Top Health Bars, Meters, Callouts & AI Overlay
    # ------------------------------------------------------------------
    def draw_combat_hud(
        self, width: int, height: int,
        p1: Fighter, p2: Fighter,
        round_num: int, round_timer: float,
        banner_text: str, banner_sub: str, banner_col: tuple,
        callout_text: str,
        game_mode: str, ai_ctrl: AIFighterController,
        show_ai_brain: bool, muted: bool, now: float
    ):
        self._begin()

        margin = max(28.0, width * 0.035)
        timer_w = 78.0
        bar_w = (width * 0.5) - margin - (timer_w * 0.5) - 18.0
        bar_h = 28.0
        top_y = 28.0

        # Center Round Timer Box
        tx = (width - timer_w) * 0.5
        self._rect(tx - 3, top_y - 4, timer_w + 6, bar_h + 14, (0.08, 0.07, 0.12, 0.92))
        self._border(tx - 3, top_y - 4, timer_w + 6, bar_h + 14, 3.0, (0.88, 0.68, 0.18, 1.0))
        t_str = f"{max(0, int(math.ceil(round_timer))):02d}"
        t_col = (1.0, 0.30, 0.25, 1.0) if round_timer < 11.0 else (1.0, 0.92, 0.55, 1.0)
        self._text_centered(width * 0.5, top_y + 3, t_str, 3.4, t_col)

        # Health Bars
        self._draw_health_bar(margin, top_y, bar_w, bar_h, p1, align_right=False, now=now)
        self._draw_health_bar(width - margin - bar_w, top_y, bar_w, bar_h, p2, align_right=True, now=now)

        # Fighter Nameplates (tinted with each chosen ninja's signature color!)
        p1_label = f"{p1.name} (AI)" if game_mode == "SPECTATE" else p1.name
        if game_mode.startswith("AI_"):
            p2_label = f"{p2.name} [{ai_ctrl.difficulty} AI]"
        elif game_mode == "SPECTATE":
            p2_label = f"{p2.name} [HARD AI]"
        else:
            p2_label = f"{p2.name} [2P]"

        c1 = (*[min(1.0, v + 0.22) for v in p1.armor_color], 1.0)
        c2 = (*[min(1.0, v + 0.22) for v in p2.armor_color], 1.0)
        self._text(margin + 2, top_y - 19, p1_label, 2.2, c1)
        self._text(width - margin - self.text_width(p2_label, 2.2) - 2, top_y - 19, p2_label, 2.2, c2)

        # Round Win Medallions
        for i in range(2):
            gx1 = margin + i * 24.0
            self._rect(gx1, top_y + bar_h + 8, 16, 12, (*p1.armor_color, 1.0) if i < p1.wins else (0.16, 0.16, 0.22, 0.85))
            self._border(gx1, top_y + bar_h + 8, 16, 12, 2.0, (0.85, 0.65, 0.20, 1.0))

            gx2 = width - margin - 16 - i * 24.0
            self._rect(gx2, top_y + bar_h + 8, 16, 12, (*p2.armor_color, 1.0) if i < p2.wins else (0.16, 0.16, 0.22, 0.85))
            self._border(gx2, top_y + bar_h + 8, 16, 12, 2.0, (0.55, 0.70, 0.90, 1.0))

        # Special / Signature / X-Ray Meters
        meter_w = bar_w * 0.62
        meter_y = top_y + bar_h + 10
        self._draw_meter_bar(margin + 56, meter_y, meter_w, 10.0, p1.meter, p1.armor_color, now, key_hint="T")
        self._draw_meter_bar(width - margin - 56 - meter_w, meter_y, meter_w, 10.0, p2.meter, p2.armor_color, now, key_hint="O" if game_mode == "PVP" else "")

        # Combo & Signature Callout Popups ("GET OVER HERE!", "TELEKINETIC SLAM!")
        if p1.combo_count >= 2 and p1.combo_timer > 0.0:
            self._text(margin + 8, top_y + 68, f"{p1.combo_count} HIT COMBO!", 2.8, (1.0, 0.82, 0.18, 1.0))
        if p2.combo_count >= 2 and p2.combo_timer > 0.0:
            txt = f"{p2.combo_count} HIT COMBO!"
            self._text(width - margin - self.text_width(txt, 2.8) - 8, top_y + 68, txt, 2.8, (0.35, 0.92, 1.0, 1.0))

        if callout_text and not banner_text:
            self._text_centered(width * 0.5, top_y + 72, callout_text, 3.6, (1.0, 0.84, 0.20, 1.0))

        # Center-Screen Arcade Announcements
        if banner_text:
            pulse = 1.0 + 0.06 * math.sin(now * 10.0)
            sc = 5.4 * pulse
            by = height * 0.24
            bw = self.text_width(banner_text, sc) + 56.0
            self._rect((width - bw) * 0.5, by - 16, bw, sc * 7.0 + 32.0, (0.05, 0.03, 0.08, 0.72))
            self._border((width - bw) * 0.5, by - 16, bw, sc * 7.0 + 32.0, 3.0, (*banner_col[:3], 0.9))
            self._text_centered(width * 0.5, by, banner_text, sc, banner_col)
            if banner_sub:
                self._text_centered(width * 0.5, by + sc * 7.0 + 24.0, banner_sub, 2.2, (0.95, 0.92, 0.82, 1.0))

        if show_ai_brain and game_mode != "PVP":
            self._draw_ai_brain_panel(width, height, ai_ctrl)

        snd_tag = "MUTED" if muted else "ON"
        hint = f"[M] MENU  [F/G/R] HIT  [H] ORB  [E] SPEAR/POWER  [T] X-RAY  [0] AUDIO:{snd_tag}  [B] AI  [X] BOXES  [V] SHADER"
        self._rect(0, height - 26, width, 26, (0.04, 0.04, 0.08, 0.78))
        self._text_centered(width * 0.5, height - 18, hint, 1.38, (0.78, 0.80, 0.88, 0.95), shadow=False)

        self._flush(width, height)

    def _draw_health_bar(self, x: float, y: float, w: float, h: float, f: Fighter, align_right: bool, now: float):
        self._rect(x, y, w, h, (0.12, 0.05, 0.07, 0.90))
        hp_ratio = max(0.0, min(1.0, f.hp / Fighter.MAX_HP))
        lag_ratio = max(hp_ratio, min(1.0, f.display_hp / Fighter.MAX_HP))
        pad = 3.0
        inner_w, inner_h = w - pad * 2.0, h - pad * 2.0
        lag_w, hp_w = inner_w * lag_ratio, inner_w * hp_ratio

        lag_x = x + pad + (inner_w - lag_w) if align_right else x + pad
        hp_x = x + pad + (inner_w - hp_w) if align_right else x + pad
        self._rect(lag_x, y + pad, lag_w, inner_h, (0.78, 0.10, 0.12, 0.95))

        if hp_ratio > 0.30:
            top_c, bot_c = (0.28, 0.92, 0.32, 1.0), (0.10, 0.58, 0.16, 1.0)
        else:
            flash = 0.75 + 0.25 * abs(math.sin(now * 9.0))
            top_c, bot_c = (1.0 * flash, 0.38 * flash, 0.10, 1.0), (0.75 * flash, 0.10, 0.05, 1.0)
        self._rect_vgrad(hp_x, y + pad, hp_w, inner_h, top_c, bot_c)
        self._border(x, y, w, h, 3.0, (0.90, 0.72, 0.22, 1.0))

    def _draw_meter_bar(self, x: float, y: float, w: float, h: float, meter: float, color: tuple, now: float, key_hint: str):
        self._rect(x, y, w, h, (0.08, 0.09, 0.14, 0.88))
        ratio = max(0.0, min(1.0, meter / 100.0))
        if meter >= 75.0:
            glow = 0.78 + 0.22 * math.sin(now * 12.0)
            fill = (1.0 * glow, 0.90 * glow, 0.35, 1.0)
        else:
            fill = (*color, 0.95)
        self._rect(x + 2, y + 2, (w - 4) * ratio, h - 4, fill)
        self._border(x, y, w, h, 1.5, (0.55, 0.60, 0.72, 0.95))
        self._rect(x + w * 0.25, y, 2.0, h, (1.0, 1.0, 1.0, 0.65))
        self._rect(x + w * 0.75, y, 2.0, h, (1.0, 0.85, 0.2, 0.9))
        if meter >= 75.0 and key_hint:
            self._text(x + w + 8, y - 1, f"X-RAY [{key_hint}]!", 1.5, (1.0, 0.88, 0.25, 1.0))

    def _draw_ai_brain_panel(self, width: int, height: int, ai: AIFighterController):
        pw, ph = 290.0, 212.0
        px, py = width - pw - 20.0, height - ph - 38.0
        self._rect(px, py, pw, ph, (0.05, 0.07, 0.13, 0.88))
        self._border(px, py, pw, ph, 2.0, (0.25, 0.80, 1.0, 0.95))
        self._text(px + 10, py + 8, f"NEURAL AI [{ai.difficulty}]", 1.7, (0.35, 0.92, 1.0, 1.0))
        self._text(px + 10, py + 24, ai.tactical_note, 1.45, (1.0, 0.84, 0.28, 1.0))

        for i, name in enumerate(ACTION_NAMES):
            ry = py + 44.0 + i * 18.0
            prob = float(ai.last_probs[i])
            chosen = (i == ai.chosen_action_idx)
            lbl_col = (1.0, 0.92, 0.35, 1.0) if chosen else (0.78, 0.82, 0.90, 0.95)
            self._text(px + 10, ry + 2, name[:10], 1.35, lbl_col, shadow=False)
            bx, bw = px + 112.0, 128.0
            self._rect(bx, ry + 1, bw, 11.0, (0.14, 0.16, 0.24, 0.9))
            self._rect(bx, ry + 1, bw * prob, 11.0, (1.0, 0.78, 0.18, 1.0) if chosen else (0.20, 0.75, 0.98, 0.9))
            self._text(bx + bw + 6, ry + 2, f"{int(round(prob*100)):2d}%", 1.3, lbl_col, shadow=False)

    # ------------------------------------------------------------------
    # 2. Interactive Mode & Difficulty Menu
    # ------------------------------------------------------------------
    def draw_menu_overlay(self, width: int, height: int, selected_idx: int, has_active_match: bool, muted: bool, now: float, pad_status: str = ""):
        self._begin()
        self._menu_rects.clear()
        self._rect(0, 0, width, height, (0.03, 0.03, 0.07, 0.68))

        panel_w = min(680.0, width * 0.86)
        panel_h = 468.0
        px, py = (width - panel_w) * 0.5, (height - panel_h) * 0.5

        self._rect_vgrad(px, py, panel_w, panel_h, (0.09, 0.07, 0.14, 0.94), (0.05, 0.04, 0.09, 0.96))
        self._border(px, py, panel_w, panel_h, 4.0, (0.92, 0.72, 0.20, 1.0))
        self._border(px + 6, py + 6, panel_w - 12, panel_h - 12, 1.5, (0.55, 0.32, 0.12, 0.9))

        self._text_centered(width * 0.5, py + 22, "KOMBAT GL : THE PIT", 4.2, (1.0, 0.78, 0.16, 1.0))
        sub = "STEP 1 : CHOOSE GAME MODE / AI DIFFICULTY"
        if pad_status:
            sub += f"   [{pad_status}]"
        self._text_centered(width * 0.5, py + 60, sub, 1.75, (0.45, 0.95, 0.65, 1.0) if pad_status else (0.85, 0.88, 0.96, 1.0))

        item_w, item_h = panel_w - 72.0, 50.0
        start_y = py + 100.0
        for idx, (_, title, desc) in enumerate(MENU_ITEMS):
            ix, iy = px + 36.0, start_y + idx * 60.0
            self._menu_rects.append((ix, iy, item_w, item_h))

            if idx == selected_idx:
                pulse = 0.82 + 0.18 * math.sin(now * 8.0)
                self._rect_vgrad(ix, iy, item_w, item_h, (0.42 * pulse, 0.16 * pulse, 0.06, 0.96), (0.24 * pulse, 0.08 * pulse, 0.04, 0.96))
                self._border(ix, iy, item_w, item_h, 2.5, (1.0, 0.82, 0.22, 1.0))
                prefix, t_col = "> ", (1.0, 0.92, 0.35, 1.0)
            else:
                self._rect(ix, iy, item_w, item_h, (0.11, 0.11, 0.18, 0.88))
                self._border(ix, iy, item_w, item_h, 1.5, (0.30, 0.32, 0.44, 0.9))
                prefix, t_col = "  ", (0.82, 0.85, 0.92, 1.0)

            self._text(ix + 14, iy + 9, prefix + title, 2.05, t_col)
            self._text(ix + 34, iy + 30, desc, 1.35, (0.68, 0.74, 0.86, 0.95), shadow=False)

        snd_str = "MUTED" if muted else "ON"
        foot = f"UP/DOWN OR MOUSE   -   ENTER/CLICK NEXT   -   [0] AUDIO: {snd_str}"
        if has_active_match:
            foot += "   -   [TAB] RESUME"
        self._text_centered(width * 0.5, py + panel_h - 28, foot, 1.42, (0.95, 0.82, 0.38, 1.0))

        self._flush(width, height)

    # ------------------------------------------------------------------
    # 3. Interactive 4-Ninja Character Select Screen!
    #    Leaves center window open so the live 3D Ninjas preview on the bridge!
    # ------------------------------------------------------------------
    def draw_char_select_overlay(
        self, width: int, height: int,
        selecting_slot: int, p1_idx: int, p2_idx: int, now: float
    ):
        """selecting_slot: 1 = choosing Player 1 Ninja, 2 = choosing Opponent Ninja."""
        self._begin()
        self._char_rects.clear()

        # Top Title Header Banner
        self._rect(0, 0, width, 88, (0.04, 0.03, 0.09, 0.86))
        self._rect(0, 86, width, 3, (0.92, 0.72, 0.20, 1.0))
        self._text_centered(width * 0.5, 16, "CHOOSE YOUR FIGHTER", 3.8, (1.0, 0.80, 0.18, 1.0))

        prompt = (
            "PLAYER 1 : SELECT YOUR NINJA (LEFT/RIGHT + ENTER OR CLICK)"
            if selecting_slot == 1
            else "OPPONENT : SELECT RIVAL NINJA (LEFT/RIGHT + ENTER OR CLICK  |  BACKSPACE = BACK)"
        )
        p_col = (1.0, 0.92, 0.45, 1.0) if selecting_slot == 1 else (0.45, 0.92, 1.0, 1.0)
        self._text_centered(width * 0.5, 56, prompt, 1.75, p_col)

        # Live P1 vs P2 Name Callouts above the 3D fighters on the bridge!
        r1 = NINJA_ROSTER[p1_idx]
        r2 = NINJA_ROSTER[p2_idx]
        self._text_centered(width * 0.28, 112, f"P1 : {r1['name']}", 2.8, (*r1["armor"], 1.0))
        self._text_centered(width * 0.28, 140, r1["title"], 1.5, (0.88, 0.90, 0.96, 1.0))

        self._text_centered(width * 0.50, 122, "VS", 3.2, (1.0, 0.32, 0.22, 1.0))

        self._text_centered(width * 0.72, 112, f"P2 : {r2['name']}", 2.8, (*r2["armor"], 1.0))
        self._text_centered(width * 0.72, 140, r2["title"], 1.5, (0.88, 0.90, 0.96, 1.0))

        # Bottom Row of 4 Classic MK Ninja Cards!
        total_w = min(width - 64.0, 1120.0)
        gap = 16.0
        card_w = (total_w - gap * 3.0) / 4.0
        card_h = 152.0
        start_x = (width - total_w) * 0.5
        cy = height - card_h - 32.0

        active_idx = p1_idx if selecting_slot == 1 else p2_idx

        for idx, info in enumerate(NINJA_ROSTER):
            cx = start_x + idx * (card_w + gap)
            self._char_rects.append((cx, cy, card_w, card_h))

            ac = info["armor"]
            is_cur = (idx == active_idx)
            pulse = 0.84 + 0.16 * math.sin(now * 9.0) if is_cur else 0.45

            self._rect_vgrad(
                cx, cy, card_w, card_h,
                (ac[0] * 0.30 * pulse + 0.06, ac[1] * 0.30 * pulse + 0.06, ac[2] * 0.30 * pulse + 0.10, 0.94),
                (0.05, 0.05, 0.09, 0.96),
            )

            # Color swatch emblem at top of card
            self._rect(cx + 14, cy + 14, 24, 24, (*ac, 1.0))
            self._border(cx + 14, cy + 14, 24, 24, 2.0, (1.0, 1.0, 1.0, 0.9))

            self._text(cx + 48, cy + 15, info["name"], 2.3, (*[min(1.0, c + 0.25) for c in ac], 1.0))
            self._text(cx + 14, cy + 48, info["title"], 1.45, (0.88, 0.90, 0.96, 1.0), shadow=False)

            # Split powers across 2 clean lines
            parts = info["powers"].split("   ")
            for li, ptxt in enumerate(parts):
                self._text(cx + 14, cy + 74 + li * 20, ptxt, 1.30, (0.95, 0.88, 0.62, 1.0), shadow=False)

            # P1 / P2 selection badges
            if idx == p1_idx:
                self._rect(cx + 14, cy + card_h - 30, 44, 18, (1.0, 0.78, 0.14, 1.0))
                self._text(cx + 21, cy + card_h - 26, "P1", 1.5, (0.06, 0.06, 0.10, 1.0), shadow=False)
            if idx == p2_idx:
                self._rect(cx + card_w - 58, cy + card_h - 30, 44, 18, (0.20, 0.82, 1.0, 1.0))
                self._text(cx + card_w - 51, cy + card_h - 26, "P2", 1.5, (0.06, 0.06, 0.10, 1.0), shadow=False)

            border_thick = 3.5 if is_cur else 1.5
            border_col = (*ac, 1.0) if is_cur else (0.35, 0.38, 0.50, 0.85)
            self._border(cx, cy, card_w, card_h, border_thick, border_col)

        self._flush(width, height)

    def hit_test_menu(self, mx: float, my: float) -> int | None:
        for idx, (rx, ry, rw, rh) in enumerate(self._menu_rects):
            if rx <= mx <= rx + rw and ry <= my <= ry + rh:
                return idx
        return None

    def hit_test_char(self, mx: float, my: float) -> int | None:
        for idx, (rx, ry, rw, rh) in enumerate(self._char_rects):
            if rx <= mx <= rx + rw and ry <= my <= ry + rh:
                return idx
        return None
