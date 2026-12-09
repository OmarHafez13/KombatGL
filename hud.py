"""hud.py - Unified 2D Orthographic Mortal Kombat Arcade HUD, Fighter Select & Arena Select.

Draws all 2D UI elements in pixel coordinates (0..width, 0..height, top-left origin)
using a single batched dynamic VBO (`GL_DYNAMIC_DRAW`) and `shaders/hud.vs` + `hud.fs`:
  1. Unified 3-Step Arcade Top Stepper (`1. MODE` -> `2. FIGHTERS` -> `3. ARENA`)
  2. Redesigned Character Select with P1/P2 Fighter Dossier Panels, Attribute Bars & Ninja Mask Emblems
  3. Matching 3-World Map Select with Animated Mini-Diorama Thumbnails & Live 3D Stage Switching
  4. Combat HUD: Health Bars (with red damage-lag), Super Meters, Medallions, Callouts & Neural AI Panel
"""
import ctypes
import math

import glm
import numpy as np
from OpenGL import GL

from ai_fighter import ACTION_NAMES, HABIT_KEYS, AIFighterController
from arena import STAGE_ROSTER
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
    ",": ("00000", "00000", "00000", "00000", "00100", "00100", "01000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "[": ("01110", "01000", "01000", "01000", "01000", "01000", "01110"),
    "]": ("01110", "00010", "00010", "00010", "00010", "00010", "01110"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "=": ("00000", "11111", "00000", "11111", "00000", "00000", "00000"),
    "?": ("01110", "10001", "00010", "00100", "00100", "00000", "00100"),
    "'": ("00100", "00100", "00000", "00000", "00000", "00000", "00000"),
    ">": ("10000", "01100", "00110", "00011", "00110", "01100", "10000"),
    "<": ("00001", "00110", "01100", "11000", "01100", "00110", "00001"),
}

MENU_ITEMS = [
    ("AI_EASY",   "1P VS AI  -  EASY (NOVICE BRAWLER)",     "Eager single-strike brawler, no low-guard or multi-hit chains"),
    ("AI_MEDIUM", "1P VS AI  -  MEDIUM (TACTICAL DUELIST)", "Character-specific martial spacing, 2-hit combos & solid guard"),
    ("AI_HARD",   "1P VS AI  -  HARD (ADAPTIVE GRANDMASTER)","3-hit combos + live 5-Habit Pattern Learner counters your style!"),
    ("PVP",       "2 PLAYERS -  LOCAL VERSUS",              "Couch PvP: Keyboard or 2 PS4/PS5 Controllers"),
    ("SPECTATE",  "SPECTATE  -  AI VS AI SHOWCASE",         "Watch two Adaptive Neural Network Grandmasters clash live!"),
]

NINJA_STATS = {
    "scorpion": (0.94, 0.85, 0.88, "SHIRAI RYU"),
    "subzero":  (0.86, 0.82, 0.96, "LIN KUEI"),
    "reptile":  (0.78, 0.96, 0.86, "ZATERRA"),
    "ermac":    (0.90, 0.78, 0.98, "OUTWORLD"),
    "raiden":   (0.92, 0.90, 1.00, "EARTHREALM"),
}


class ArcadeHUD:
    def __init__(self, hud_shader):
        self.shader = hud_shader
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)

        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        self._capacity_bytes = 512 * 1024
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
        self._map_rects: list[tuple[float, float, float, float]] = []

    def _begin(self):
        self._verts.clear()

    def _tri(self, x1, y1, x2, y2, x3, y3, color: tuple):
        r, g, b = color[0], color[1], color[2]
        a = color[3] if len(color) > 3 else 1.0
        self._verts.extend([
            x1, y1, r, g, b, a,
            x2, y2, r, g, b, a,
            x3, y3, r, g, b, a,
        ])

    def _diamond(self, cx: float, cy: float, rx: float, ry: float, color: tuple):
        self._tri(cx, cy - ry, cx - rx, cy, cx + rx, cy, color)
        self._tri(cx - rx, cy, cx, cy + ry, cx + rx, cy, color)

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

    def _ornate_panel(self, x: float, y: float, w: float, h: float, accent: tuple, active: bool = False, alpha: float = 0.92):
        top_c = (accent[0] * 0.22 + 0.05, accent[1] * 0.22 + 0.05, accent[2] * 0.22 + 0.09, alpha)
        bot_c = (0.04, 0.04, 0.08, min(0.97, alpha + 0.04))
        self._rect_vgrad(x, y, w, h, top_c, bot_c)

        b_col = (*accent, 1.0) if active else (accent[0] * 0.55 + 0.15, accent[1] * 0.55 + 0.15, accent[2] * 0.55 + 0.22, 0.85)
        self._border(x, y, w, h, 2.8 if active else 1.5, b_col)
        self._border(x + 4, y + 4, w - 8, h - 8, 1.0, (1.0, 1.0, 1.0, 0.14 if not active else 0.32))

        # Corner L-brackets for cohesive Mortal Kombat tournament aesthetic
        clen = 14.0 if active else 10.0
        cth = 3.5 if active else 2.0
        ccol = (1.0, 0.92, 0.52, 1.0) if active else b_col
        for cx, cy, sx, sy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
            rx = cx if sx > 0 else cx - clen
            ry = cy if sy > 0 else cy - cth
            self._rect(rx, ry, clen, cth, ccol)
            vx = cx if sx > 0 else cx - cth
            vy = cy if sy > 0 else cy - clen
            self._rect(vx, vy, cth, clen, ccol)

    def _draw_stepper_header(self, width: int, step_idx: int, title: str, subtitle: str, sub_col: tuple):
        """Unified top arcade navigation header across Mode, Fighter & Arena Select."""
        self._rect_vgrad(0, 0, width, 86, (0.04, 0.03, 0.08, 0.94), (0.07, 0.05, 0.12, 0.86))
        self._rect(0, 84, width, 2.5, (0.92, 0.72, 0.20, 0.95))

        steps = ("1. MODE", "2. FIGHTERS", "3. ARENA")
        pill_w, pill_h, gap = 128.0, 20.0, 26.0
        tot_w = len(steps) * pill_w + (len(steps) - 1) * gap
        sx0 = (width - tot_w) * 0.5
        for i, label in enumerate(steps):
            px = sx0 + i * (pill_w + gap)
            py = 8.0
            is_cur = (i + 1 == step_idx)
            is_done = (i + 1 < step_idx)
            if is_cur:
                self._rect(px, py, pill_w, pill_h, (0.88, 0.65, 0.14, 0.96))
                self._border(px, py, pill_w, pill_h, 1.5, (1.0, 0.92, 0.55, 1.0))
                self._text_centered(px + pill_w * 0.5, py + 5, label, 1.4, (0.06, 0.05, 0.09, 1.0), shadow=False)
            elif is_done:
                self._rect(px, py, pill_w, pill_h, (0.14, 0.30, 0.22, 0.90))
                self._border(px, py, pill_w, pill_h, 1.2, (0.35, 0.85, 0.52, 0.9))
                self._text_centered(px + pill_w * 0.5, py + 5, label, 1.35, (0.65, 0.98, 0.75, 1.0), shadow=False)
            else:
                self._rect(px, py, pill_w, pill_h, (0.10, 0.10, 0.16, 0.80))
                self._border(px, py, pill_w, pill_h, 1.0, (0.32, 0.34, 0.46, 0.8))
                self._text_centered(px + pill_w * 0.5, py + 5, label, 1.35, (0.58, 0.62, 0.72, 0.9), shadow=False)

            if i < len(steps) - 1:
                mx = px + pill_w + gap * 0.5
                self._rect(px + pill_w + 4, py + 9, gap - 8, 2.0, (0.65, 0.52, 0.20, 0.8))
                self._diamond(mx, py + 10, 4.0, 4.0, (0.95, 0.76, 0.22, 1.0))

        self._text_centered(width * 0.5, 34, title, 3.1, (1.0, 0.82, 0.20, 1.0))
        self._text_centered(width * 0.5, 62, subtitle, 1.55, sub_col)

    def _draw_footer_bar(self, width: int, height: int, text: str):
        self._rect(0, height - 28, width, 28, (0.04, 0.03, 0.08, 0.90))
        self._rect(0, height - 28, width, 1.5, (0.75, 0.58, 0.18, 0.75))
        self._text_centered(width * 0.5, height - 19, text, 1.40, (0.92, 0.86, 0.62, 1.0), shadow=False)

    def _draw_ninja_emblem(self, x: float, y: float, size: float, info: dict):
        """Procedural stylized 2D MK Ninja Cowl + Glowing Eyes + V-Menpo Mask portrait!"""
        ac = info["armor"]
        sc = info["suit"]
        ec = info["eyes"]
        arch = info["archetype"]

        # Portrait frame backdrop
        self._rect_vgrad(x, y, size, size, (ac[0] * 0.35, ac[1] * 0.35, ac[2] * 0.35, 0.95), (0.05, 0.05, 0.09, 0.98))
        self._border(x, y, size, size, 1.8, (*ac, 0.95))

        cx, cy = x + size * 0.5, y + size * 0.52
        r = size * 0.34
        cowl_c = (0.10, 0.11, 0.15) if arch == "raiden" else sc
        # Dark hood silhouette
        self._rect(cx - r, cy - r * 0.95, r * 2.0, r * 1.85, (*cowl_c, 1.0))
        if arch != "raiden":
            self._rect(cx - r * 0.82, cy - r * 1.10, r * 1.64, r * 0.22, (*(ac if arch == "ermac" else cowl_c), 1.0))

        # Exposed brow skin strip + glowing eyes
        skin_c = (0.38, 0.78, 0.35, 1.0) if arch == "reptile" else (0.85, 0.66, 0.52, 1.0)
        self._rect(cx - r * 0.72, cy - r * 0.38, r * 1.44, r * (1.10 if arch == "raiden" else 0.38), skin_c)
        self._rect(cx - r * 0.56, cy - r * 0.25, r * 0.38, r * 0.16, (*ec, 1.0))
        self._rect(cx + r * 0.18, cy - r * 0.25, r * 0.38, r * 0.16, (*ec, 1.0))
        if arch == "subzero":
            # Sub-Zero eye scar!
            self._rect(cx + r * 0.34, cy - r * 0.36, 2.2, r * 0.40, (0.85, 0.16, 0.16, 1.0))

        if arch == "raiden":
            # Raiden's Conical Woven Straw Hat (Sugegasa) + Stern Mouth + Cobalt Collar!
            self._rect(cx - r * 0.28, cy + r * 0.32, r * 0.56, 2.2, (0.45, 0.26, 0.22, 1.0))
            self._rect(cx - r * 0.92, cy + r * 0.68, r * 1.84, r * 0.32, (*ac, 1.0))
            self._tri(cx - r * 1.32, cy - r * 0.42, cx, cy - r * 1.22, cx + r * 1.32, cy - r * 0.42, (0.82, 0.68, 0.38, 1.0))
            self._rect(cx - r * 1.30, cy - r * 0.44, r * 2.60, 3.0, (0.95, 0.78, 0.26, 1.0))
        else:
            # Colored V-Menpo Respirator Mask + Gunmetal Center Grille!
            self._rect(cx - r * 0.76, cy + r * 0.02, r * 1.52, r * 0.78, (*ac, 1.0))
            self._tri(cx - r * 0.76, cy + r * 0.80, cx, cy + r * 1.05, cx + r * 0.76, cy + r * 0.80, (*ac, 1.0))
            self._rect(cx - r * 0.22, cy + r * 0.04, r * 0.44, r * 0.82, (0.28, 0.30, 0.36, 1.0))
            for vy in (0.20, 0.42, 0.64):
                self._rect(cx - r * 0.58, cy + r * vy, r * 0.26, 2.2, (0.08, 0.08, 0.10, 1.0))
                self._rect(cx + r * 0.32, cy + r * vy, r * 0.26, 2.2, (0.08, 0.08, 0.10, 1.0))

    def _draw_stage_diorama(self, x: float, y: float, w: float, h: float, stage_key: str, now: float):
        """Draws a live animated 2D mini-diorama preview banner inside each Arena Card!"""
        if stage_key == "the_pit":
            self._rect_vgrad(x, y, w, h, (0.08, 0.08, 0.22, 1.0), (0.18, 0.10, 0.22, 1.0))
            # Giant Full Moon
            self._diamond(x + w * 0.5, y + h * 0.36, 18, 18, (0.94, 0.96, 1.0, 0.95))
            self._rect(x + w * 0.5 - 13, y + h * 0.36 - 13, 26, 26, (0.96, 0.97, 1.0, 0.95))
            # Silhouetted mountains + bridge + fire braziers + spikes
            self._tri(x, y + h, x + w * 0.28, y + h * 0.48, x + w * 0.55, y + h, (0.05, 0.05, 0.10, 1.0))
            self._tri(x + w * 0.45, y + h, x + w * 0.76, y + h * 0.44, x + w, y + h, (0.05, 0.05, 0.10, 1.0))
            self._rect(x + 12, y + h * 0.68, w - 24, 6, (0.52, 0.48, 0.56, 1.0))
            flk = 2.0 * math.sin(now * 10.0)
            for bx in (0.24, 0.76):
                self._tri(x + w * bx - 5, y + h * 0.68, x + w * bx, y + h * 0.44 + flk, x + w * bx + 5, y + h * 0.68, (1.0, 0.58, 0.12, 1.0))
            for sx in np.linspace(x + 20, x + w - 20, 9):
                self._tri(sx - 3, y + h, sx, y + h - 9, sx + 3, y + h, (0.68, 0.72, 0.82, 0.9))

        elif stage_key == "dead_pool":
            self._rect_vgrad(x, y, w, h, (0.05, 0.10, 0.06, 1.0), (0.08, 0.32, 0.10, 1.0))
            # Swinging dungeon chains & hooks
            sw = 3.5 * math.sin(now * 2.5)
            for hx in (0.22, 0.50, 0.78):
                cx = x + w * hx + sw
                self._rect(cx - 1.5, y + 2, 3.0, h * 0.46, (0.42, 0.45, 0.42, 1.0))
                self._diamond(cx, y + h * 0.50, 5.0, 5.0, (0.62, 0.66, 0.62, 1.0))
            # Iron bridge + glowing bubbling green acid vat below!
            self._rect(x + 10, y + h * 0.62, w - 20, 6, (0.36, 0.38, 0.35, 1.0))
            self._rect_vgrad(x + 2, y + h * 0.74, w - 4, h * 0.24, (0.24, 0.96, 0.30, 0.95), (0.10, 0.55, 0.14, 1.0))
            for bi, bx in enumerate((0.20, 0.42, 0.65, 0.82)):
                by = y + h * 0.82 - 4.0 * abs(math.sin(now * 3.5 + bi))
                self._diamond(x + w * bx, by, 4.5, 3.5, (0.65, 1.0, 0.55, 0.95))

        elif stage_key == "sky_temple":
            self._rect_vgrad(x, y, w, h, (0.10, 0.14, 0.36, 1.0), (0.26, 0.22, 0.44, 1.0))
            # Rotating Golden Raijin Drum Halo + Twin Obelisks + Flickering Cyan Lightning!
            cx_m, cy_m = x + w * 0.5, y + h * 0.40
            self._diamond(cx_m, cy_m, 16.0, 16.0, (0.95, 0.78, 0.25, 0.92))
            self._diamond(cx_m, cy_m, 11.0, 11.0, (0.12, 0.16, 0.38, 0.96))
            for ox in (0.24, 0.76):
                px = x + w * ox
                self._rect(px - 2.5, y + h * 0.22, 5.0, h * 0.48, (0.88, 0.88, 0.96, 1.0))
                self._diamond(px, y + h * 0.20, 4.5, 4.5, (0.55, 0.94, 1.0, 1.0))
                if math.sin(now * 16.0 + ox * 5.0) > -0.4:
                    self._tri(px, y + h * 0.22, cx_m, cy_m - 2.0, cx_m, cy_m + 2.0, (0.55, 0.94, 1.0, 0.85))
            self._rect(x + 8, y + h * 0.70, w - 16, 6.0, (0.94, 0.92, 0.98, 1.0))
            self._rect_vgrad(x + 2, y + h * 0.78, w - 4, h * 0.20, (0.35, 0.58, 0.95, 0.75), (0.16, 0.22, 0.48, 0.95))

        else:  # frost_shrine
            self._rect_vgrad(x, y, w, h, (0.05, 0.14, 0.28, 1.0), (0.12, 0.32, 0.48, 1.0))
            # Shimmering Aurora Borealis ribbon
            aw = 3.0 * math.sin(now * 2.2)
            self._rect_vgrad(x + 14, y + 8 + aw, w - 28, 12, (0.22, 0.95, 0.68, 0.65), (0.55, 0.28, 0.95, 0.35))
            # Snow peaks + Crimson Torii Pagoda Gate + Cyan Ice Spires + Mirror Ice Deck
            self._tri(x + 6, y + h * 0.72, x + w * 0.22, y + h * 0.32, x + w * 0.42, y + h * 0.72, (0.55, 0.85, 1.0, 0.85))
            self._tri(x + w * 0.58, y + h * 0.72, x + w * 0.78, y + h * 0.32, x + w - 6, y + h * 0.72, (0.55, 0.85, 1.0, 0.85))
            tx1, tx2 = x + w * 0.36, x + w * 0.64
            self._rect(tx1, y + h * 0.28, 4.5, h * 0.44, (0.88, 0.16, 0.16, 1.0))
            self._rect(tx2 - 4.5, y + h * 0.28, 4.5, h * 0.44, (0.88, 0.16, 0.16, 1.0))
            self._rect(tx1 - 10, y + h * 0.26, (tx2 - tx1) + 20, 5.0, (0.92, 0.18, 0.18, 1.0))
            self._rect(tx1 - 6, y + h * 0.38, (tx2 - tx1) + 12, 3.5, (0.88, 0.16, 0.16, 1.0))
            self._rect_vgrad(x + 8, y + h * 0.72, w - 16, h * 0.24, (0.45, 0.88, 1.0, 0.92), (0.20, 0.55, 0.82, 0.96))

        self._border(x, y, w, h, 1.2, (1.0, 1.0, 1.0, 0.25))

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
        show_ai_brain: bool, muted: bool, now: float,
        stage_name: str = "THE PIT",
    ):
        self._begin()

        margin = max(28.0, width * 0.035)
        timer_w = 82.0
        bar_w = (width * 0.5) - margin - (timer_w * 0.5) - 18.0
        bar_h = 28.0
        top_y = 28.0

        # Center Round Timer Box + Active Stage Badge underneath
        tx = (width - timer_w) * 0.5
        self._ornate_panel(tx - 3, top_y - 4, timer_w + 6, bar_h + 14, (0.92, 0.72, 0.20), active=True)
        t_str = f"{max(0, int(math.ceil(round_timer))):02d}"
        t_col = (1.0, 0.30, 0.25, 1.0) if round_timer < 11.0 else (1.0, 0.92, 0.55, 1.0)
        self._text_centered(width * 0.5, top_y + 3, t_str, 3.4, t_col)
        self._text_centered(width * 0.5, top_y + bar_h + 15, stage_name, 1.25, (0.78, 0.84, 0.95, 0.90))

        self._draw_health_bar(margin, top_y, bar_w, bar_h, p1, align_right=False, now=now)
        self._draw_health_bar(width - margin - bar_w, top_y, bar_w, bar_h, p2, align_right=True, now=now)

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

        for i in range(2):
            gx1 = margin + i * 24.0
            self._rect(gx1, top_y + bar_h + 8, 16, 12, (*p1.armor_color, 1.0) if i < p1.wins else (0.16, 0.16, 0.22, 0.85))
            self._border(gx1, top_y + bar_h + 8, 16, 12, 2.0, (0.85, 0.65, 0.20, 1.0))

            gx2 = width - margin - 16 - i * 24.0
            self._rect(gx2, top_y + bar_h + 8, 16, 12, (*p2.armor_color, 1.0) if i < p2.wins else (0.16, 0.16, 0.22, 0.85))
            self._border(gx2, top_y + bar_h + 8, 16, 12, 2.0, (0.55, 0.70, 0.90, 1.0))

        meter_w = bar_w * 0.62
        meter_y = top_y + bar_h + 10
        self._draw_meter_bar(margin + 56, meter_y, meter_w, 10.0, p1.meter, p1.armor_color, now, key_hint="T")
        self._draw_meter_bar(width - margin - 56 - meter_w, meter_y, meter_w, 10.0, p2.meter, p2.armor_color, now, key_hint="O" if game_mode == "PVP" else "")

        # Live Top-Right AI Adaptation Read Pill (lets player & observer see Hard AI reading habits live!)
        if game_mode in ("AI_HARD", "AI_MEDIUM", "SPECTATE") and ai_ctrl.adaptation_read:
            ad_txt = ai_ctrl.adaptation_read
            ad_w = self.text_width(ad_txt, 1.18) + 20.0
            ad_x = width - margin - ad_w
            ad_y = meter_y + 16.0
            self._rect(ad_x, ad_y, ad_w, 18.0, (0.14, 0.07, 0.16, 0.90))
            self._border(ad_x, ad_y, ad_w, 18.0, 1.2, (1.0, 0.62, 0.22, 0.92))
            self._text(ad_x + 10.0, ad_y + 5.0, ad_txt, 1.18, (1.0, 0.88, 0.36, 1.0), shadow=False)

        if p1.combo_count >= 2 and p1.combo_timer > 0.0:
            self._text(margin + 8, top_y + 68, f"{p1.combo_count} HIT COMBO!", 2.8, (1.0, 0.82, 0.18, 1.0))
        if p2.combo_count >= 2 and p2.combo_timer > 0.0:
            txt = f"{p2.combo_count} HIT COMBO!"
            self._text(width - margin - self.text_width(txt, 2.8) - 8, top_y + 68, txt, 2.8, (0.35, 0.92, 1.0, 1.0))

        if callout_text and not banner_text:
            self._text_centered(width * 0.5, top_y + 72, callout_text, 3.6, (1.0, 0.84, 0.20, 1.0))

        if banner_text:
            pulse = 1.0 + 0.06 * math.sin(now * 10.0)
            sc = 5.4 * pulse
            by = height * 0.24
            bw = self.text_width(banner_text, sc) + 56.0
            self._ornate_panel((width - bw) * 0.5, by - 16, bw, sc * 7.0 + 32.0, banner_col[:3], active=True, alpha=0.82)
            self._text_centered(width * 0.5, by, banner_text, sc, banner_col)
            if banner_sub:
                self._text_centered(width * 0.5, by + sc * 7.0 + 24.0, banner_sub, 2.2, (0.95, 0.92, 0.82, 1.0))

        if show_ai_brain and game_mode != "PVP":
            self._draw_ai_brain_panel(width, height, ai_ctrl)

        snd_tag = "MUTED" if muted else "ON"
        hint = f"[M] MENU  [H] ORB  [Q/L1] ARCANE  [E/R1] SIG  [T] X-RAY  [F1/9] CG LAB  [P] PHOTO  [C] 3D CAM  [V] SHADER  [0] SND:{snd_tag}"
        self._draw_footer_bar(width, height, hint)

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
        pw, ph = 358.0, 314.0
        px, py = width - pw - 20.0, height - ph - 38.0
        self._ornate_panel(px, py, pw, ph, (0.25, 0.84, 1.0), active=True, alpha=0.91)
        self._text(px + 12, py + 8, f"NEURAL AI [{ai.difficulty}] | {ai.style_tag[:20]}", 1.24, (0.38, 0.94, 1.0, 1.0))

        is_adapting = bool(ai.adaptation_read)
        note_col = (1.0, 0.86, 0.28, 1.0) if is_adapting else (0.78, 0.92, 0.86, 1.0)
        self._text(px + 12, py + 25, ai.tactical_note[:40], 1.18, note_col, shadow=False)
        self._rect(px + 12, py + 39, pw - 24, 1.2, (0.25, 0.84, 1.0, 0.40))

        for i, name in enumerate(ACTION_NAMES):
            ry = py + 45.0 + i * 16.5
            prob = float(ai.last_probs[i])
            chosen = (i == ai.chosen_action_idx)
            lbl_col = (1.0, 0.92, 0.35, 1.0) if chosen else (0.78, 0.82, 0.90, 0.95)
            self._text(px + 12, ry + 2, name[:10], 1.22, lbl_col, shadow=False)
            bx, bw = px + 114.0, 184.0
            self._rect(bx, ry + 1, bw, 10.0, (0.14, 0.16, 0.24, 0.9))
            self._rect(bx, ry + 1, bw * prob, 10.0, (1.0, 0.78, 0.18, 1.0) if chosen else (0.20, 0.75, 0.98, 0.9))
            self._text(bx + bw + 8, ry + 2, f"{int(round(prob*100)):2d}%", 1.18, lbl_col, shadow=False)

        # Section 2: Live 5-Habit Online Player Pattern Radar!
        hy0 = py + 198.0
        self._rect(px + 12, hy0, pw - 24, 1.2, (1.0, 0.72, 0.22, 0.50))
        hdr_h = "ONLINE HABIT ADAPTATION RADAR" if ai.difficulty != "EASY" else "HABIT TELEMETRY (ADAPT OFF ON EASY)"
        self._text(px + 12, hy0 + 6, hdr_h, 1.12, (1.0, 0.84, 0.38, 1.0), shadow=False)

        for hi, hkey in enumerate(HABIT_KEYS):
            ry = hy0 + 23.0 + hi * 17.5
            hval = float(ai.habits.get(hkey, 0.0))
            triggered = (hval >= 0.30 and ai.difficulty != "EASY")
            l_col = (1.0, 0.58, 0.32, 1.0) if triggered else (0.76, 0.82, 0.92, 0.92)
            self._text(px + 12, ry + 2, hkey, 1.18, l_col, shadow=False)
            bx, bw = px + 96.0, 202.0
            self._rect(bx, ry + 1, bw, 9.5, (0.12, 0.13, 0.20, 0.92))
            bar_c = (1.0, 0.44, 0.18, 0.98) if triggered else (0.38, 0.88, 0.62, 0.90)
            self._rect(bx, ry + 1, bw * min(1.0, hval), 9.5, bar_c)
            # 30% adaptation trigger threshold tick mark
            self._rect(bx + bw * 0.30, ry, 1.5, 11.5, (1.0, 0.90, 0.35, 0.75))
            self._text(bx + bw + 8, ry + 2, f"{int(round(hval*100)):2d}%", 1.15, l_col, shadow=False)

    # ------------------------------------------------------------------
    # 2. Step 1: Mode & Difficulty Menu (Unified Tournament Style)
    # ------------------------------------------------------------------
    def draw_menu_overlay(self, width: int, height: int, selected_idx: int, has_active_match: bool, muted: bool, now: float, pad_status: str = ""):
        self._begin()
        self._menu_rects.clear()
        self._rect(0, 86, width, height - 114, (0.02, 0.02, 0.06, 0.55))

        sub = "SELECT TOURNAMENT MODE & AI DIFFICULTY"
        if pad_status:
            sub += f"   |   {pad_status}"
        self._draw_stepper_header(
            width, step_idx=1, title="MORTAL KOMBAT GL",
            subtitle=sub,
            sub_col=(0.45, 0.96, 0.65, 1.0) if pad_status else (0.86, 0.88, 0.96, 1.0),
        )

        panel_w = min(690.0, width * 0.86)
        panel_h = 376.0
        px = (width - panel_w) * 0.5
        py = max(112.0, (height - panel_h) * 0.5 + 22.0)
        self._ornate_panel(px, py, panel_w, panel_h, (0.92, 0.72, 0.20), active=True, alpha=0.92)

        item_w, item_h = panel_w - 56.0, 56.0
        start_y = py + 24.0
        for idx, (_, title, desc) in enumerate(MENU_ITEMS):
            ix, iy = px + 28.0, start_y + idx * 66.0
            self._menu_rects.append((ix, iy, item_w, item_h))

            if idx == selected_idx:
                pulse = 0.82 + 0.18 * math.sin(now * 8.0)
                self._rect_vgrad(ix, iy, item_w, item_h, (0.44 * pulse, 0.18 * pulse, 0.06, 0.96), (0.22 * pulse, 0.08 * pulse, 0.04, 0.96))
                self._border(ix, iy, item_w, item_h, 2.5, (1.0, 0.82, 0.22, 1.0))
                self._diamond(ix + 16, iy + item_h * 0.5, 5.5, 5.5, (1.0, 0.88, 0.28, 1.0))
                t_col = (1.0, 0.94, 0.42, 1.0)
            else:
                self._rect(ix, iy, item_w, item_h, (0.10, 0.11, 0.18, 0.86))
                self._border(ix, iy, item_w, item_h, 1.2, (0.30, 0.33, 0.46, 0.85))
                t_col = (0.84, 0.87, 0.94, 1.0)

            self._text(ix + 30, iy + 10, title, 2.0, t_col)
            self._text(ix + 30, iy + 34, desc, 1.32, (0.68, 0.75, 0.88, 0.95), shadow=False)

        snd_str = "MUTED" if muted else "BALANCED"
        foot = f"UP/DOWN OR MOUSE   |   ENTER/CROSS = NEXT   |   [0] BGM: {snd_str}"
        if has_active_match:
            foot += "   |   [TAB] RESUME MATCH"
        self._draw_footer_bar(width, height, foot)

        self._flush(width, height)

    # ------------------------------------------------------------------
    # 3. Step 2: Redesigned Character Select (Side Dossiers + Ninja Mask Cards)
    # ------------------------------------------------------------------
    def _draw_fighter_dossier(self, x: float, y: float, w: float, h: float, slot_label: str, info: dict, is_selecting: bool, now: float):
        ac = info["armor"]
        pwr, spd, arc, clan = NINJA_STATS.get(info["archetype"], (0.85, 0.85, 0.85, "OUTWORLD"))
        self._ornate_panel(x, y, w, h, ac, active=is_selecting, alpha=0.88)

        # Header Slot Tag + Ninja Portrait Emblem
        tag_col = (1.0, 0.82, 0.20, 1.0) if slot_label == "PLAYER 1" else (0.35, 0.90, 1.0, 1.0)
        self._rect(x + 12, y + 12, w - 24, 22, (ac[0] * 0.28, ac[1] * 0.28, ac[2] * 0.28, 0.9))
        self._text(x + 18, y + 17, f"{slot_label}  |  {clan}", 1.38, tag_col, shadow=False)

        self._draw_ninja_emblem(x + 14, y + 44, 62.0, info)
        self._text(x + 86, y + 48, info["name"], 2.35, (*[min(1.0, c + 0.25) for c in ac], 1.0))
        self._text(x + 86, y + 74, info["title"], 1.28, (0.86, 0.90, 0.96, 1.0), shadow=False)
        status_txt = "SELECTING..." if is_selecting else "LOCKED IN!"
        status_col = (1.0, 0.92, 0.42, 1.0) if is_selecting else (0.42, 0.98, 0.62, 1.0)
        self._text(x + 86, y + 92, status_txt, 1.28, status_col, shadow=False)

        # Combat Attribute Bars (POWER / SPEED / ARCANE)
        for si, (sname, sval) in enumerate((("POWER", pwr), ("SPEED", spd), ("ARCANE", arc))):
            sy = y + 120 + si * 24
            self._text(x + 14, sy + 2, sname, 1.30, (0.80, 0.84, 0.92, 0.95), shadow=False)
            bx, bw = x + 86, w - 102
            self._rect(bx, sy + 1, bw, 11, (0.12, 0.14, 0.22, 0.92))
            self._rect_vgrad(bx, sy + 1, bw * sval, 11, (*[min(1.0, c + 0.22) for c in ac], 1.0), (*ac, 0.95))
            self._border(bx, sy + 1, bw, 11, 1.0, (0.45, 0.50, 0.65, 0.85))

        # Special, Signature & L1 Arcane Move Callout Boxes
        self._rect(x + 14, y + 194, w - 28, 1.5, (*ac, 0.55))
        self._text(x + 14, y + 202, "ELEMENTAL & ARCANE ARSENAL", 1.24, (0.96, 0.86, 0.48, 1.0), shadow=False)
        moves_list = list(info["powers"].split("   "))
        if info.get("arcane_label"):
            moves_list.append(info["arcane_label"])
        for li, ptxt in enumerate(moves_list):
            by = y + 220 + li * 29
            is_arc = li == 2
            self._rect(x + 14, by, w - 28, 24, (0.10, 0.12, 0.22, 0.95) if is_arc else (0.08, 0.09, 0.15, 0.92))
            self._border(x + 14, by, w - 28, 24, 1.4 if is_arc else 1.1, (*ac, 0.95 if is_arc else 0.68))
            t_c = (1.0, 0.92, 0.52, 1.0) if is_arc else (0.94, 0.95, 0.98, 1.0)
            self._text(x + 20, by + 7, ptxt, 1.18, t_c, shadow=False)

    def draw_char_select_overlay(
        self, width: int, height: int,
        selecting_slot: int, p1_idx: int, p2_idx: int, now: float
    ):
        self._begin()
        self._char_rects.clear()

        prompt = (
            "PLAYER 1 : CHOOSE YOUR WARRIOR (LEFT/RIGHT + ENTER OR CLICK)"
            if selecting_slot == 1
            else "OPPONENT : CHOOSE RIVAL WARRIOR (LEFT/RIGHT + ENTER  |  BACKSPACE = BACK)"
        )
        p_col = (1.0, 0.92, 0.45, 1.0) if selecting_slot == 1 else (0.45, 0.92, 1.0, 1.0)
        self._draw_stepper_header(width, step_idx=2, title="CHOOSE YOUR FIGHTER", subtitle=prompt, sub_col=p_col)

        r1 = NINJA_ROSTER[p1_idx]
        r2 = NINJA_ROSTER[p2_idx]

        # Left & Right Dossier Side Panels framing the live 3D Fighters in the center!
        dos_w = min(272.0, width * 0.225)
        dos_h = 318.0
        dos_y = 100.0
        if width >= 960:
            self._draw_fighter_dossier(20.0, dos_y, dos_w, dos_h, "PLAYER 1", r1, selecting_slot == 1, now)
            self._draw_fighter_dossier(width - dos_w - 20.0, dos_y, dos_w, dos_h, "PLAYER 2", r2, selecting_slot == 2, now)

        # Center Floating VS Medallion between the 3D Fighters
        vcx, vcy = width * 0.5, 126.0
        self._diamond(vcx, vcy, 28.0, 22.0, (0.75, 0.14, 0.12, 0.92))
        self._diamond(vcx, vcy, 23.0, 17.0, (0.12, 0.06, 0.10, 0.96))
        self._text_centered(vcx, vcy - 7, "VS", 2.2, (1.0, 0.84, 0.24, 1.0))

        # Bottom 5-Fighter Roster Cards
        n_chars = len(NINJA_ROSTER)
        total_w = min(width - 40.0, 1220.0)
        gap = 12.0
        card_w = (total_w - gap * (n_chars - 1)) / n_chars
        card_h = 158.0
        start_x = (width - total_w) * 0.5
        cy = height - card_h - 38.0
        active_idx = p1_idx if selecting_slot == 1 else p2_idx

        for idx, info in enumerate(NINJA_ROSTER):
            cx = start_x + idx * (card_w + gap)
            self._char_rects.append((cx, cy, card_w, card_h))

            ac = info["armor"]
            is_cur = (idx == active_idx)
            self._ornate_panel(cx, cy, card_w, card_h, ac, active=is_cur, alpha=0.93)

            # Stylized Portrait Emblem inside each card (Ninja Menpo OR Raiden Straw Hat!)
            self._draw_ninja_emblem(cx + 10, cy + 12, 46.0, info)
            self._text(cx + 64, cy + 14, info["name"], 1.85, (*[min(1.0, c + 0.25) for c in ac], 1.0))
            self._text(cx + 64, cy + 34, info["title"], 1.06, (0.86, 0.90, 0.96, 1.0), shadow=False)
            _, _, _, clan = NINJA_STATS.get(info["archetype"], (0, 0, 0, ""))
            self._text(cx + 64, cy + 48, f"REALM: {clan}" if info["archetype"] == "raiden" else f"CLAN: {clan}", 1.04, (0.95, 0.84, 0.48, 0.95), shadow=False)

            parts = list(info["powers"].split("   "))
            if info.get("arcane_label"):
                parts.append(info["arcane_label"])
            for li, ptxt in enumerate(parts):
                l_col = (1.0, 0.92, 0.50, 0.98) if li == 2 else (0.86, 0.90, 0.96, 0.95)
                self._text(cx + 10, cy + 68 + li * 16, ptxt, 1.05, l_col, shadow=False)

            if idx == p1_idx:
                self._rect(cx + 10, cy + card_h - 26, 48, 17, (1.0, 0.78, 0.14, 1.0))
                self._text_centered(cx + 34, cy + card_h - 22, "P1", 1.38, (0.06, 0.06, 0.10, 1.0), shadow=False)
            if idx == p2_idx:
                self._rect(cx + card_w - 58, cy + card_h - 26, 48, 17, (0.20, 0.82, 1.0, 1.0))
                self._text_centered(cx + card_w - 34, cy + card_h - 22, "P2", 1.38, (0.06, 0.06, 0.10, 1.0), shadow=False)

        self._draw_footer_bar(
            width, height,
            "LEFT/RIGHT OR HOVER = PREVIEW 3D FIGHTER   |   ENTER/CLICK = CONFIRM   |   BACKSPACE/CIRCLE = BACK"
        )
        self._flush(width, height)

    # ------------------------------------------------------------------
    # 4. Step 3: Matching 3-World Map Select (Live 3D Stage Showcase!)
    # ------------------------------------------------------------------
    def draw_map_select_overlay(
        self, width: int, height: int,
        stage_idx: int, p1_idx: int, p2_idx: int, now: float
    ):
        self._begin()
        self._map_rects.clear()

        cur_stage = STAGE_ROSTER[stage_idx]
        self._draw_stepper_header(
            width, step_idx=3, title="SELECT KOMBAT ARENA",
            subtitle=f"LIVE 3D STAGE PREVIEW : {cur_stage['name']}  -  {cur_stage['subtitle']}",
            sub_col=(*cur_stage["accent"], 1.0),
        )

        # Compact Top Matchup Pill (`P1 SCORPION  VS  P2 SUB-ZERO`) leaving center viewport wide open!
        r1 = NINJA_ROSTER[p1_idx]
        r2 = NINJA_ROSTER[p2_idx]
        mw, mh = 460.0, 34.0
        mx, my = (width - mw) * 0.5, 96.0
        self._ornate_panel(mx, my, mw, mh, cur_stage["accent"], active=False, alpha=0.84)
        self._text(mx + 16, my + 11, f"P1: {r1['name']}", 1.55, (*[min(1.0, c + 0.22) for c in r1["armor"]], 1.0))
        self._text_centered(width * 0.5, my + 11, "VS", 1.65, (1.0, 0.82, 0.22, 1.0))
        p2_str = f"P2: {r2['name']}"
        self._text(mx + mw - self.text_width(p2_str, 1.55) - 16, my + 11, p2_str, 1.55, (*[min(1.0, c + 0.22) for c in r2["armor"]], 1.0))

        # Bottom Row of 4 Matching Arena Showcase Cards!
        n_maps = len(STAGE_ROSTER)
        total_w = min(width - 44.0, 1220.0)
        gap = 14.0
        card_w = (total_w - gap * (n_maps - 1)) / n_maps
        card_h = 176.0
        start_x = (width - total_w) * 0.5
        cy = height - card_h - 38.0

        for idx, stg in enumerate(STAGE_ROSTER):
            cx = start_x + idx * (card_w + gap)
            self._map_rects.append((cx, cy, card_w, card_h))

            acc = stg["accent"]
            is_cur = (idx == stage_idx)
            self._ornate_panel(cx, cy, card_w, card_h, acc, active=is_cur, alpha=0.93)

            # Animated 2D Stage Diorama Banner inside top of card!
            self._draw_stage_diorama(cx + 10, cy + 12, card_w - 20, 56.0, stg["key"], now)

            t_col = (*[min(1.0, c + 0.22) for c in acc], 1.0)
            self._text(cx + 12, cy + 76, stg["name"], 1.90, t_col)
            self._text(cx + 12, cy + 98, stg["subtitle"], 1.12, (0.88, 0.91, 0.97, 1.0), shadow=False)

            # Graphics showcase tag + Stage Hazard badge
            gfx_short = stg["gfx_features"].split("  |  ")
            self._text(cx + 12, cy + 118, f"{gfx_short[0]} | {gfx_short[1]}", 1.00, (0.76, 0.84, 0.94, 0.95), shadow=False)

            self._rect(cx + 10, cy + card_h - 30, card_w - 20, 20, (acc[0] * 0.24, acc[1] * 0.24, acc[2] * 0.24, 0.95))
            self._border(cx + 10, cy + card_h - 30, card_w - 20, 20, 1.0, (*acc, 0.8))
            self._text_centered(cx + card_w * 0.5, cy + card_h - 24, stg["hazard"], 1.05, (*acc, 1.0), shadow=False)

            if is_cur:
                self._rect(cx + card_w - 72, cy + 16, 56, 17, (*acc, 1.0))
                self._text_centered(cx + card_w - 44, cy + 20, "ACTIVE", 1.22, (0.05, 0.05, 0.09, 1.0), shadow=False)

        self._draw_footer_bar(
            width, height,
            "LEFT/RIGHT OR HOVER = SWITCH LIVE 3D ARENA   |   [R] RANDOM MAP   |   ENTER/CLICK = START KOMBAT!   |   BACKSPACE = BACK"
        )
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

    def hit_test_map(self, mx: float, my: float) -> int | None:
        for idx, (rx, ry, rw, rh) in enumerate(self._map_rects):
            if rx <= mx <= rx + rw and ry <= my <= ry + rh:
                return idx
        return None

    def draw_gfx_inspector_overlay(
        self, width: int, height: int,
        gfx_cfg: dict, fps: float, debug_label: str, photo_paused: bool
    ):
        """Interactive Computer Graphics Pipeline Telemetry & Real-Time Pass Switchboard ([F1] / [9])!"""
        self._begin()
        pw, ph = 392.0, 212.0
        px, py = 20.0, height - ph - 38.0
        self._ornate_panel(px, py, pw, ph, (0.32, 0.86, 1.0), active=True, alpha=0.92)

        ms = 1000.0 / max(fps, 1.0)
        hdr_txt = f"CG LAB | {int(round(fps))} FPS ({ms:.1f}MS)" if photo_paused else f"CG PIPELINE LAB  |  {int(round(fps))} FPS ({ms:.1f} MS)"
        self._text(px + 12, py + 9, hdr_txt, 1.32, (0.42, 0.94, 1.0, 1.0))
        if photo_paused:
            self._rect(px + pw - 94, py + 7, 82, 16, (1.0, 0.78, 0.18, 1.0))
            self._text_centered(px + pw - 53, py + 10, "3D FROZEN", 1.15, (0.05, 0.05, 0.09, 1.0), shadow=False)

        self._text(px + 12, py + 28, f"[V] {debug_label[:46].upper()}", 1.10, (1.0, 0.86, 0.36, 1.0), shadow=False)
        self._rect(px + 12, py + 43, pw - 24, 1.2, (0.32, 0.86, 1.0, 0.45))

        rows = (
            ("1", "2048X2048 POISSON PCF SHADOWS", gfx_cfg["shadows"]),
            ("2", "COTANGENT TBN NORMAL MAPPING",  gfx_cfg["normals"]),
            ("3", "PLANAR + CUBEMAP SCHLICK IBL",  gfx_cfg["reflections"]),
            ("4", "DEPTH-BUFFER SPIRAL SSAO",      gfx_cfg["ssao"]),
            ("5", "VOLUMETRIC GOD RAYS (SHAFTS)",  gfx_cfg["godrays"]),
            ("6", "HDR BLOOM + BOKEH DOF + ACES",  gfx_cfg["hdr"]),
        )
        for ri, (k_lbl, title, enabled) in enumerate(rows):
            ry = py + 51 + ri * 23.0
            self._text(px + 12, ry + 3, f"[{k_lbl}] {title}", 1.14, (0.90, 0.94, 0.98, 1.0) if enabled else (0.52, 0.56, 0.64, 0.95), shadow=False)
            bx = px + pw - 54
            self._rect(bx, ry, 42, 16, (0.16, 0.82, 0.36, 0.95) if enabled else (0.24, 0.14, 0.18, 0.90))
            self._border(bx, ry, 42, 16, 1.0, (0.45, 1.0, 0.62, 0.95) if enabled else (0.65, 0.32, 0.36, 0.8))
            self._text_centered(bx + 21, ry + 4, "ON" if enabled else "OFF", 1.14, (0.04, 0.08, 0.05, 1.0) if enabled else (0.92, 0.72, 0.72, 1.0), shadow=False)

        self._text(px + 12, py + ph - 18, "[1-6] TOGGLE PASS  |  [P] FREEZE  |  [C] 3D FLY CAM", 1.04, (0.78, 0.86, 0.96, 0.92), shadow=False)
        self._flush(width, height)
