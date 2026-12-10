"""main.py - KombatGL (OpenGL 3.3 Core + 5 Warriors + 4 Interactive 3D Arenas + Adaptive Neural AI).

Press F5 in VS Code (or run `.venv\\Scripts\\python.exe main.py`).

=== INTERACTIVE MENUS ===
    Step 1: Choose Mode / AI Difficulty (Easy, Medium, Hard, 2P Versus, AI Spectate)
    Step 2: Choose Fighter & Opponent (Scorpion, Sub-Zero, Reptile, Ermac, Raiden!)
    Step 3: Choose Kombat Arena (The Pit, The Dead Pool, Lin Kuei Shrine, Sky Temple!)
    M or TAB = Reopen Menu anytime   |   0 = Mute / Unmute Audio & Music

=== PLAYER 1 CONTROLS (KEYBOARD  /  PS4 & PS5 CONTROLLER) ===
    A / D         = Walk Back / Forward      W / S      = Jump / Crouch
    Left Shift    = Block (R2)               F / G      = 3-Hit Jab Combo (Square) / Kick (Cross)
    R (or S + F)  = Rising Uppercut (Triangle)
    H (Circle)    = Elemental Orb (30 Meter)
    Q (L1 Bumper) = GRAPHICAL ARCANE ART! (28 Meter: Raiden Sky Thunderbolt, Scorpion Hellfire
                    Pillar, Sub-Zero Glacial Spire, Reptile Acid Rain, Ermac Soul Vortex!)
    E (R1 Bumper) = Signature Power! (25 Meter: Scorpion Spear Pull, Sub-Zero Ice Slide,
                    Reptile Stealth Dash, Ermac Telekinetic Slam, Raiden Electric Fly!)
    T (L2 + R2)   = X-RAY BONE-BREAKER! (75 Meter - or during 'FINISH HIM!')

=== REAL-TIME GRAPHICS PIPELINE & DEBUG CONTROLS ===
    F1 (or 9) = Toggle Live CG Pipeline Switchboard (1-6 toggles Shadows/Normals/IBL/SSAO/GodRays/HDR!)
    P         = 3D Photo / Bullet-Time Freeze-Frame! (combine with C Free-Fly Cam to orbit frozen action!)
    V (or F3) = Cycle 7 Shader Views (Lit, Wireframe, Normals, Spec+IBL, Depth, PCF Shadow Map, SSAO!)
    B         = Live Neural AI & Habit Radar  |  X (or F2) = 3D Hitboxes  |  C = 360 Free-Fly 3D Camera
"""
import math
import os
import random

import glfw
import glm
from OpenGL import GL

from ai_fighter import AIFighterController
from arena import STAGE_ROSTER, PitArena
from audio import SoundManager
from fighter import NINJA_ROSTER, CombatFXSystem, Fighter, FighterAssets, resolve_combat
from gamepad import GamepadManager, merge_commands
from glutils import Camera, Framebuffer, Shader, ShadowMapFBO, create_window, shader_path
from hud import MENU_ITEMS, ArcadeHUD
from make_resources import ensure_resources

DEBUG_NAMES = [
    "0: Full Pipeline (PCF + IBL + SSAO + GodRays)",
    "1: Wireframe (GL_LINE)",
    "2: Perturbed Normals (Cotangent TBN + Scars)",
    "3: Specular & Schlick Cubemap IBL Reflections",
    "4: Linearized Hardware Depth Buffer",
    "5: 2048x2048 Poisson PCF Soft Shadow Map",
    "6: Screen-Space Ambient Occlusion (SSAO)",
]

debug_mode = 0
show_hitboxes = False
show_ai_brain = False
show_gfx_lab = False
photo_paused = False
free_cam_enabled = False

gfx_cfg = {
    "shadows": True,
    "normals": True,
    "reflections": True,
    "ssao": True,
    "godrays": True,
    "hdr": True,
}

# UI Screen State: "MODE_MENU" -> "CONTROLS_MENU" | "CHAR_SELECT" -> "MAP_SELECT" -> "IN_MATCH" -> "MATCH_OVER"
ui_screen = "MODE_MENU"
menu_index = 1                  # Default: 1P VS AI - MEDIUM (BALANCED)
match_over_index = 0            # 0 = Restart Match, 1 = Pick New Characters, 2 = Main Menu
char_slot = 1                   # 1 = Picking P1 Ninja, 2 = Picking P2 Ninja
p1_char_idx = 0                 # Default: SCORPION
p2_char_idx = 1                 # Default: SUB-ZERO
stage_idx = 0                   # Default: THE PIT
has_started_once = False
game_mode = "AI_MEDIUM"

ui_confirm_pressed = False
ui_back_pressed = False
ui_random_map = False

free_cam = Camera(position=glm.vec3(0.0, 2.4, 8.8), yaw=-90.0, pitch=-8.0)
mouse_clicked = False
pressed_this_frame = set()
sound: SoundManager | None = None


def key_callback(window, key, scancode, action, mods):
    global debug_mode, show_hitboxes, show_ai_brain, show_gfx_lab, photo_paused, free_cam_enabled
    global ui_screen, menu_index, match_over_index, char_slot, p1_char_idx, p2_char_idx, stage_idx
    global ui_confirm_pressed, ui_back_pressed, ui_random_map

    if action == glfw.PRESS:
        pressed_this_frame.add(key)
    if action != glfw.PRESS:
        return

    # Global Audio Mute/Unmute ('0' key) & Live CG Pipeline Lab ('F1' or '9' key - works on ANY screen!)
    if key == glfw.KEY_0 and sound is not None:
        sound.toggle_mute()
        return
    if key in (glfw.KEY_F1, glfw.KEY_9):
        show_gfx_lab = not show_gfx_lab
        return
    if show_gfx_lab or ui_screen == "IN_MATCH":
        toggle_map = {
            glfw.KEY_1: "shadows",
            glfw.KEY_2: "normals",
            glfw.KEY_3: "reflections",
            glfw.KEY_4: "ssao",
            glfw.KEY_5: "godrays",
            glfw.KEY_6: "hdr",
        }
        if key in toggle_map:
            k_name = toggle_map[key]
            gfx_cfg[k_name] = not gfx_cfg[k_name]
            return

    # --- Screen 1: Mode & Difficulty Menu ---
    if ui_screen == "MODE_MENU":
        if key == glfw.KEY_ESCAPE:
            if has_started_once:
                ui_screen = "IN_MATCH"
            else:
                glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_TAB and has_started_once:
            ui_screen = "IN_MATCH"
        elif key == glfw.KEY_K:
            ui_screen = "CONTROLS_MENU"
            if sound:
                sound.play("menu_move")
        elif key in (glfw.KEY_UP, glfw.KEY_W):
            menu_index = (menu_index - 1) % len(MENU_ITEMS)
            if sound:
                sound.play("menu_move")
        elif key in (glfw.KEY_DOWN, glfw.KEY_S):
            menu_index = (menu_index + 1) % len(MENU_ITEMS)
            if sound:
                sound.play("menu_move")
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER, glfw.KEY_SPACE):
            ui_confirm_pressed = True
        return

    # --- Screen 1B: Controls Guide (Keyboard & PS4/PS5) ---
    if ui_screen == "CONTROLS_MENU":
        if key in (glfw.KEY_ESCAPE, glfw.KEY_BACKSPACE, glfw.KEY_K, glfw.KEY_ENTER, glfw.KEY_SPACE):
            ui_back_pressed = True
        return

    # --- Screen 5: Post-Match Victory & Options ---
    if ui_screen == "MATCH_OVER":
        if key in (glfw.KEY_UP, glfw.KEY_W):
            match_over_index = (match_over_index - 1) % 3
            if sound:
                sound.play("menu_move")
        elif key in (glfw.KEY_DOWN, glfw.KEY_S):
            match_over_index = (match_over_index + 1) % 3
            if sound:
                sound.play("menu_move")
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER, glfw.KEY_SPACE):
            ui_confirm_pressed = True
        elif key == glfw.KEY_ESCAPE:
            match_over_index = 2
            ui_confirm_pressed = True
        return

    # --- Screen 2: 4-Ninja Character Select ---
    if ui_screen == "CHAR_SELECT":
        if key in (glfw.KEY_ESCAPE, glfw.KEY_BACKSPACE):
            ui_back_pressed = True
        elif key in (glfw.KEY_LEFT, glfw.KEY_A):
            if char_slot == 1:
                p1_char_idx = (p1_char_idx - 1) % len(NINJA_ROSTER)
            else:
                p2_char_idx = (p2_char_idx - 1) % len(NINJA_ROSTER)
            if sound:
                sound.play("menu_move")
        elif key in (glfw.KEY_RIGHT, glfw.KEY_D):
            if char_slot == 1:
                p1_char_idx = (p1_char_idx + 1) % len(NINJA_ROSTER)
            else:
                p2_char_idx = (p2_char_idx + 1) % len(NINJA_ROSTER)
            if sound:
                sound.play("menu_move")
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER, glfw.KEY_SPACE):
            ui_confirm_pressed = True
        return

    # --- Screen 3: 3-World Kombat Arena Select ---
    if ui_screen == "MAP_SELECT":
        if key in (glfw.KEY_ESCAPE, glfw.KEY_BACKSPACE):
            ui_back_pressed = True
        elif key in (glfw.KEY_LEFT, glfw.KEY_A):
            stage_idx = (stage_idx - 1) % len(STAGE_ROSTER)
            if sound:
                sound.play("menu_move")
        elif key in (glfw.KEY_RIGHT, glfw.KEY_D):
            stage_idx = (stage_idx + 1) % len(STAGE_ROSTER)
            if sound:
                sound.play("menu_move")
        elif key == glfw.KEY_R:
            ui_random_map = True
        elif key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER, glfw.KEY_SPACE):
            ui_confirm_pressed = True
        return

    # --- Screen 4: Active Match Hotkeys ---
    if key in (glfw.KEY_M, glfw.KEY_TAB, glfw.KEY_ESCAPE):
        if free_cam_enabled:
            free_cam_enabled = False
            glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_NORMAL)
        ui_screen = "MODE_MENU"
        if sound:
            sound.play("menu_move")
    elif key == glfw.KEY_B:
        show_ai_brain = not show_ai_brain
    elif key == glfw.KEY_P:
        photo_paused = not photo_paused
    elif key in (glfw.KEY_V, glfw.KEY_F3):
        debug_mode = (debug_mode + 1) % len(DEBUG_NAMES)
        print(f"[Shader Mode] {DEBUG_NAMES[debug_mode]}")
    elif key in (glfw.KEY_X, glfw.KEY_F2):
        show_hitboxes = not show_hitboxes
    elif key == glfw.KEY_C:
        free_cam_enabled = not free_cam_enabled
        glfw.set_input_mode(
            window, glfw.CURSOR,
            glfw.CURSOR_DISABLED if free_cam_enabled else glfw.CURSOR_NORMAL
        )


def mouse_button_callback(window, button, action, mods):
    global mouse_clicked
    if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
        mouse_clicked = True


def read_p1_human(window) -> dict:
    if free_cam_enabled or ui_screen != "IN_MATCH":
        return {}
    return {
        "left": glfw.get_key(window, glfw.KEY_A) == glfw.PRESS,
        "right": glfw.get_key(window, glfw.KEY_D) == glfw.PRESS,
        "up": glfw.KEY_W in pressed_this_frame,
        "down": glfw.get_key(window, glfw.KEY_S) == glfw.PRESS,
        "block": glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS,
        "punch": glfw.KEY_F in pressed_this_frame,
        "kick": glfw.KEY_G in pressed_this_frame,
        "uppercut": glfw.KEY_R in pressed_this_frame,
        "special": glfw.KEY_H in pressed_this_frame,
        "arcane": glfw.KEY_Q in pressed_this_frame,
        "signature": glfw.KEY_E in pressed_this_frame,
        "xray": glfw.KEY_T in pressed_this_frame,
    }


def read_p2_human(window) -> dict:
    if free_cam_enabled or ui_screen != "IN_MATCH":
        return {}
    return {
        "left": glfw.get_key(window, glfw.KEY_LEFT) == glfw.PRESS,
        "right": glfw.get_key(window, glfw.KEY_RIGHT) == glfw.PRESS,
        "up": glfw.KEY_UP in pressed_this_frame,
        "down": glfw.get_key(window, glfw.KEY_DOWN) == glfw.PRESS,
        "block": glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS,
        "punch": glfw.KEY_J in pressed_this_frame,
        "kick": glfw.KEY_K in pressed_this_frame,
        "uppercut": glfw.KEY_U in pressed_this_frame,
        "special": glfw.KEY_I in pressed_this_frame,
        "arcane": glfw.KEY_Y in pressed_this_frame,
        "signature": glfw.KEY_L in pressed_this_frame,
        "xray": glfw.KEY_O in pressed_this_frame,
    }


def main():
    global ui_screen, menu_index, match_over_index, char_slot, p1_char_idx, p2_char_idx, stage_idx
    global has_started_once, game_mode, ui_confirm_pressed, ui_back_pressed, ui_random_map
    global mouse_clicked, sound, show_ai_brain, photo_paused

    ensure_resources()
    sound = SoundManager(enabled=True)
    sound.start_bgm()

    window = create_window(1280, 720, "KombatGL : 3D Mortal Kombat (OpenGL 3.3 Core)")
    glfw.set_key_callback(window, key_callback)
    glfw.set_mouse_button_callback(window, mouse_button_callback)
    GL.glEnable(GL.GL_DEPTH_TEST)

    phong = Shader(shader_path("phong_mk.vs"), shader_path("phong_mk.fs"))
    shadow_shader = Shader(shader_path("shadow_depth.vs"), shader_path("shadow_depth.fs"))
    sky_shader = Shader(shader_path("skybox.vs"), shader_path("skybox.fs"))
    post_shader = Shader(shader_path("post_fbo.vs"), shader_path("post_fbo.fs"))
    hud_shader = Shader(shader_path("hud.vs"), shader_path("hud.fs"))

    phong.use()
    phong.set_int("diffuseMap", 0)
    phong.set_int("specularMap", 1)
    phong.set_int("normalMap", 2)
    phong.set_int("shadowMap", 3)
    phong.set_int("envSkybox", 4)
    phong.set_vec4("clipPlane", 0.0, 1.0, 0.0, 10000.0)
    sky_shader.use()
    sky_shader.set_int("skybox", 0)
    post_shader.use()
    post_shader.set_int("screenTexture", 0)
    post_shader.set_int("depthTexture", 1)

    arena = PitArena()
    assets = FighterAssets()
    fx = CombatFXSystem()
    hud = ArcadeHUD(hud_shader)
    pads = GamepadManager()
    shadow_fbo = ShadowMapFBO(size=2048)

    p1 = Fighter(1, "SCORPION", "scorpion", start_x=-2.2, facing=1)
    p2 = Fighter(2, "SUB-ZERO", "subzero", start_x=2.2, facing=-1)
    p1._update_joint_matrices()
    p2._update_joint_matrices()

    ai_p2 = AIFighterController("MEDIUM", seed=101)
    ai_p1 = AIFighterController("HARD", seed=202)

    w, h = glfw.get_framebuffer_size(window)
    fbo = Framebuffer(w, h)

    cam_focus = glm.vec3(0.0, 1.25, 0.0)
    cam_pos = glm.vec3(0.0, 1.95, 6.8)
    prev_cursor = glfw.get_cursor_pos(window)

    hit_stop = 0.0
    shake_timer = 0.0
    hit_flash = 0.0
    xray_timer = 0.0
    zoom_punch = 0.0
    shock_world = None
    shock_elapsed = -1.0

    round_num = 1
    round_timer = 99.0
    round_state = "INTRO"
    round_state_timer = 0.0
    fatality_scored = False
    callout_text = ""
    callout_timer = 0.0

    def apply_roster_preview():
        r1 = NINJA_ROSTER[p1_char_idx]
        r2 = NINJA_ROSTER[p2_char_idx]
        # Differentiate name slightly if mirror match!
        n2 = r2["name"] + (" II" if p1_char_idx == p2_char_idx else "")
        p1.set_archetype(r1["archetype"], custom_name=r1["name"])
        p2.set_archetype(r2["archetype"], custom_name=n2)

    def start_new_match(chosen_mode: str):
        nonlocal round_num, round_timer, round_state, round_state_timer, fatality_scored, xray_timer
        nonlocal hit_stop, shake_timer, hit_flash, zoom_punch, shock_world, shock_elapsed, callout_text, callout_timer
        global photo_paused
        apply_roster_preview()
        if chosen_mode.startswith("AI_"):
            ai_p2.set_difficulty(chosen_mode.split("_")[1])
        elif chosen_mode == "SPECTATE":
            ai_p2.set_difficulty("HARD")
            ai_p1.set_difficulty("HARD")
        p1.wins = 0
        p2.wins = 0
        round_num = 1
        round_timer = 99.0
        round_state = "INTRO"
        round_state_timer = 0.0
        fatality_scored = False
        xray_timer = 0.0
        photo_paused = False
        hit_stop = 0.0
        shake_timer = 0.0
        hit_flash = 0.0
        zoom_punch = 0.0
        shock_world = None
        shock_elapsed = -1.0
        callout_text = ""
        callout_timer = 0.0
        p1.reset_for_round()
        p2.reset_for_round()
        ai_p2.reset_habits()
        ai_p1.reset_habits()
        fx.clear()
        sound.play("gong_fight")
        return chosen_mode

    env_stage = os.environ.get("KOMBAT_STAGE", "").strip()
    if env_stage:
        for idx_s, s_info in enumerate(STAGE_ROSTER):
            if s_info["key"] == env_stage:
                stage_idx = idx_s
                arena.set_stage(env_stage)
                break

    if os.environ.get("KOMBAT_SKIP_MENU", "") == "1":
        ui_screen = "IN_MATCH"
        has_started_once = True

    last_time = glfw.get_time()
    render_time = last_time
    max_frames = int(os.environ.get("KOMBAT_TEST_FRAMES", "0") or 0)
    frames = 0

    while not glfw.window_should_close(window):
        now = glfw.get_time()
        raw_dt = min(now - last_time, 0.05)
        last_time = now

        pads.poll()
        pad_ev = pads.menu_events(include_slot_1=(ui_screen == "CHAR_SELECT" and char_slot == 2))

        fb_w, fb_h = glfw.get_framebuffer_size(window)
        win_w, win_h = glfw.get_window_size(window)
        mx, my = glfw.get_cursor_pos(window)
        dx_m, dy_m = mx - prev_cursor[0], prev_cursor[1] - my
        prev_cursor = (mx, my)
        ui_mx = mx * (fb_w / max(win_w, 1))
        ui_my = my * (fb_h / max(win_h, 1))

        # --- Screen 1: Mode & Difficulty Menu ---
        if ui_screen == "MODE_MENU":
            if pad_ev["up"]:
                menu_index = (menu_index - 1) % len(MENU_ITEMS)
                sound.play("menu_move")
            elif pad_ev["down"]:
                menu_index = (menu_index + 1) % len(MENU_ITEMS)
                sound.play("menu_move")
            if pad_ev["confirm"]:
                ui_confirm_pressed = True
            elif pad_ev["back"] and has_started_once:
                ui_screen = "IN_MATCH"

            hovered = hud.hit_test_menu(ui_mx, ui_my)
            if hovered is not None and (abs(dx_m) > 0.5 or abs(dy_m) > 0.5):
                if hovered != menu_index:
                    menu_index = hovered
                    sound.play("menu_move")
            if mouse_clicked and hovered is not None:
                menu_index = hovered
                ui_confirm_pressed = True

            # Interactive Right-Dock Controls (Volume Sliders, Mute, Controls Guide, Resume)
            mouse_down = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
            act_hit = hud.hit_test_menu_action(ui_mx, ui_my)
            if act_hit is not None:
                act_name, act_ratio = act_hit
                if act_name == "bgm_bar" and mouse_down and act_ratio is not None:
                    if sound.muted:
                        sound.toggle_mute()
                    sound.set_bgm_volume(act_ratio)
                elif act_name == "sfx_bar" and mouse_down and act_ratio is not None:
                    if sound.muted:
                        sound.toggle_mute()
                    old_sfx = sound.sfx_volume
                    sound.set_sfx_volume(act_ratio)
                    if mouse_clicked or abs(sound.sfx_volume - old_sfx) >= 0.04:
                        sound.play("menu_move")
                elif mouse_clicked:
                    if act_name == "bgm_minus":
                        if sound.muted:
                            sound.toggle_mute()
                        sound.adjust_bgm_volume(-0.10)
                    elif act_name == "bgm_plus":
                        if sound.muted:
                            sound.toggle_mute()
                        sound.adjust_bgm_volume(0.10)
                    elif act_name == "sfx_minus":
                        if sound.muted:
                            sound.toggle_mute()
                        sound.adjust_sfx_volume(-0.10)
                        sound.play("menu_move")
                    elif act_name == "sfx_plus":
                        if sound.muted:
                            sound.toggle_mute()
                        sound.adjust_sfx_volume(0.10)
                        sound.play("menu_move")
                    elif act_name == "mute_btn":
                        sound.toggle_mute()
                    elif act_name == "controls_btn":
                        ui_screen = "CONTROLS_MENU"
                        sound.play("menu_select")
                    elif act_name == "resume_btn" and has_started_once:
                        ui_screen = "IN_MATCH"
                        sound.play("menu_select")

            if ui_confirm_pressed:
                ui_confirm_pressed = False
                game_mode = MENU_ITEMS[menu_index][0]
                char_slot = 1
                ui_screen = "CHAR_SELECT"
                p1.reset_for_round()
                p2.reset_for_round()
                p1.x, p2.x = -1.12, 1.12
                apply_roster_preview()
                sound.play("menu_select")

            p1.anim_clock += raw_dt
            p2.anim_clock += raw_dt
            p1._update_joint_matrices()
            p2._update_joint_matrices()
            p1.step_cloth(raw_dt, arena.stage_key)
            p2.step_cloth(raw_dt, arena.stage_key)

        # --- Screen 1B: Dedicated Controls Guide ---
        elif ui_screen == "CONTROLS_MENU":
            if pad_ev["back"] or pad_ev["confirm"] or (mouse_clicked and hud.hit_test_controls_back(ui_mx, ui_my)):
                ui_back_pressed = True
            if ui_back_pressed:
                ui_back_pressed = False
                ui_screen = "MODE_MENU"
                sound.play("menu_move")

            p1.anim_clock += raw_dt
            p2.anim_clock += raw_dt
            p1._update_joint_matrices()
            p2._update_joint_matrices()
            p1.step_cloth(raw_dt, arena.stage_key)
            p2.step_cloth(raw_dt, arena.stage_key)

        # --- Screen 5: Post-Match Victory & Rematch / Character Select / Main Menu ---
        elif ui_screen == "MATCH_OVER":
            if pad_ev["up"]:
                match_over_index = (match_over_index - 1) % 3
                sound.play("menu_move")
            elif pad_ev["down"]:
                match_over_index = (match_over_index + 1) % 3
                sound.play("menu_move")
            if pad_ev["confirm"]:
                ui_confirm_pressed = True
            elif pad_ev["back"]:
                match_over_index = 2
                ui_confirm_pressed = True

            hov_mo = hud.hit_test_match_over(ui_mx, ui_my)
            if hov_mo is not None and (abs(dx_m) > 0.5 or abs(dy_m) > 0.5):
                if hov_mo != match_over_index:
                    match_over_index = hov_mo
                    sound.play("menu_move")
            if mouse_clicked and hov_mo is not None:
                match_over_index = hov_mo
                ui_confirm_pressed = True

            if ui_confirm_pressed:
                ui_confirm_pressed = False
                sound.play("menu_select")
                if match_over_index == 0:        # RESTART MATCH
                    game_mode = start_new_match(game_mode)
                    ui_screen = "IN_MATCH"
                elif match_over_index == 1:      # PICK NEW CHARACTERS
                    char_slot = 1
                    p1.reset_for_round()
                    p2.reset_for_round()
                    p1.x, p2.x = -1.12, 1.12
                    fx.clear()
                    apply_roster_preview()
                    ui_screen = "CHAR_SELECT"
                else:                            # MAIN MENU
                    p1.reset_for_round()
                    p2.reset_for_round()
                    fx.clear()
                    has_started_once = False     # Finished match can't be "resumed"
                    ui_screen = "MODE_MENU"

            p1.anim_clock += raw_dt
            p2.anim_clock += raw_dt
            p1._update_joint_matrices()
            p2._update_joint_matrices()
            p1.step_cloth(raw_dt, arena.stage_key)
            p2.step_cloth(raw_dt, arena.stage_key)

        # --- Screen 2: Interactive 4-Ninja Character Select ---
        elif ui_screen == "CHAR_SELECT":
            p1.x, p2.x = -1.12, 1.12
            if pad_ev["left"]:
                if char_slot == 1:
                    p1_char_idx = (p1_char_idx - 1) % len(NINJA_ROSTER)
                else:
                    p2_char_idx = (p2_char_idx - 1) % len(NINJA_ROSTER)
                sound.play("menu_move")
            elif pad_ev["right"]:
                if char_slot == 1:
                    p1_char_idx = (p1_char_idx + 1) % len(NINJA_ROSTER)
                else:
                    p2_char_idx = (p2_char_idx + 1) % len(NINJA_ROSTER)
                sound.play("menu_move")
            if pad_ev["confirm"]:
                ui_confirm_pressed = True
            if pad_ev["back"]:
                ui_back_pressed = True

            hovered_c = hud.hit_test_char(ui_mx, ui_my)
            if hovered_c is not None and (abs(dx_m) > 0.5 or abs(dy_m) > 0.5):
                cur = p1_char_idx if char_slot == 1 else p2_char_idx
                if hovered_c != cur:
                    if char_slot == 1:
                        p1_char_idx = hovered_c
                    else:
                        p2_char_idx = hovered_c
                    sound.play("menu_move")

            if mouse_clicked and hovered_c is not None:
                if char_slot == 1:
                    p1_char_idx = hovered_c
                else:
                    p2_char_idx = hovered_c
                ui_confirm_pressed = True

            apply_roster_preview()

            if ui_back_pressed:
                ui_back_pressed = False
                sound.play("menu_move")
                if char_slot == 2:
                    char_slot = 1
                else:
                    p1.x, p2.x = -2.2, 2.2
                    ui_screen = "MODE_MENU"

            if ui_confirm_pressed:
                ui_confirm_pressed = False
                if char_slot == 1:
                    char_slot = 2
                    sound.play("menu_select")
                else:
                    p1.x, p2.x = -2.35, 2.35
                    arena.set_stage(STAGE_ROSTER[stage_idx]["key"])
                    ui_screen = "MAP_SELECT"
                    sound.play("menu_select")

            p1.anim_clock += raw_dt
            p2.anim_clock += raw_dt
            p1._update_joint_matrices()
            p2._update_joint_matrices()
            p1.step_cloth(raw_dt, arena.stage_key)
            p2.step_cloth(raw_dt, arena.stage_key)

        # --- Screen 3: Interactive 3-World Kombat Arena Select ---
        elif ui_screen == "MAP_SELECT":
            p1.x, p2.x = -2.35, 2.35
            if pad_ev["left"]:
                stage_idx = (stage_idx - 1) % len(STAGE_ROSTER)
                sound.play("menu_move")
            elif pad_ev["right"]:
                stage_idx = (stage_idx + 1) % len(STAGE_ROSTER)
                sound.play("menu_move")
            if pad_ev["confirm"]:
                ui_confirm_pressed = True
            if pad_ev["back"]:
                ui_back_pressed = True

            if ui_random_map:
                ui_random_map = False
                others = [i for i in range(len(STAGE_ROSTER)) if i != stage_idx]
                stage_idx = random.choice(others) if others else 0
                sound.play("menu_move")

            hovered_m = hud.hit_test_map(ui_mx, ui_my)
            if hovered_m is not None and (abs(dx_m) > 0.5 or abs(dy_m) > 0.5):
                if hovered_m != stage_idx:
                    stage_idx = hovered_m
                    sound.play("menu_move")

            if mouse_clicked and hovered_m is not None:
                stage_idx = hovered_m
                ui_confirm_pressed = True

            target_stage_key = STAGE_ROSTER[stage_idx]["key"]
            if arena.stage_key != target_stage_key:
                arena.set_stage(target_stage_key)

            if ui_back_pressed:
                ui_back_pressed = False
                sound.play("menu_move")
                char_slot = 2
                p1.x, p2.x = -1.12, 1.12
                ui_screen = "CHAR_SELECT"

            if ui_confirm_pressed:
                ui_confirm_pressed = False
                arena.set_stage(STAGE_ROSTER[stage_idx]["key"])
                game_mode = start_new_match(game_mode)
                has_started_once = True
                ui_screen = "IN_MATCH"

            p1.anim_clock += raw_dt
            p2.anim_clock += raw_dt
            p1._update_joint_matrices()
            p2._update_joint_matrices()
            p1.step_cloth(raw_dt, arena.stage_key)
            p2.step_cloth(raw_dt, arena.stage_key)

        # --- Screen 4: Active Match Simulation ---
        else:
            if pad_ev["toggle_menu"]:
                ui_screen = "MODE_MENU"
                sound.play("menu_move")
            if pad_ev["toggle_brain"]:
                show_ai_brain = not show_ai_brain

            if glfw.KEY_BACKSPACE in pressed_this_frame:
                game_mode = start_new_match(game_mode)

            if callout_timer > 0.0:
                callout_timer = max(0.0, callout_timer - raw_dt)
                if callout_timer <= 0.0:
                    callout_text = ""

            if photo_paused:
                sim_dt = 0.0
            elif hit_stop > 0.0:
                hit_stop = max(0.0, hit_stop - raw_dt)
                sim_dt = 0.0
            elif xray_timer > 0.0:
                xray_timer = max(0.0, xray_timer - raw_dt)
                sim_dt = raw_dt * 0.28
            else:
                sim_dt = raw_dt

            shake_timer = max(0.0, shake_timer - raw_dt * 1.8)
            hit_flash = max(0.0, hit_flash - raw_dt * 3.2)
            zoom_punch = max(0.0, zoom_punch - raw_dt * 3.0)
            if shock_elapsed >= 0.0:
                shock_elapsed += raw_dt / 0.42
                if shock_elapsed >= 1.0:
                    shock_elapsed = -1.0
            p1.tick_visual_jolts(raw_dt)
            p2.tick_visual_jolts(raw_dt)

            if sim_dt > 0.0:
                sfx_events: list[str] = []
                callouts: list[str] = []

                round_state_timer += sim_dt
                can_act = round_state in ("FIGHT", "FINISH_HIM")

                if round_state == "INTRO" and round_state_timer >= 1.65:
                    round_state = "FIGHT"
                    round_state_timer = 0.0
                    sound.play("gong_fight")

                if round_state == "FIGHT":
                    round_timer = max(0.0, round_timer - sim_dt)

                if can_act:
                    c1 = (
                        ai_p1.decide_commands(sim_dt, p1, p2, fx.projectiles)
                        if game_mode == "SPECTATE"
                        else merge_commands(read_p1_human(window), pads.fighter_commands(0))
                    )
                    c2 = (
                        merge_commands(read_p2_human(window), pads.fighter_commands(1))
                        if game_mode == "PVP"
                        else ai_p2.decide_commands(sim_dt, p2, p1, fx.projectiles)
                    )
                else:
                    c1, c2 = {}, {}

                p1.apply_commands(c1, can_fight=can_act, sfx_out=sfx_events)
                p2.apply_commands(c2, can_fight=can_act, sfx_out=sfx_events)
                p1.update(sim_dt, p2, fx, sfx_out=sfx_events, callout_out=callouts, stage_key=arena.stage_key)
                p2.update(sim_dt, p1, fx, sfx_out=sfx_events, callout_out=callouts, stage_key=arena.stage_key)
                fx.update(sim_dt, sfx_out=sfx_events, callout_out=callouts)

                ev = resolve_combat(p1, p2, fx, finish_him_window=(round_state == "FINISH_HIM"), sfx_out=sfx_events)
                hit_stop = max(hit_stop, ev["hit_stop"])
                shake_timer = max(shake_timer, ev["shake"])
                hit_flash = max(hit_flash, ev["flash"])
                zoom_punch = max(zoom_punch, ev.get("zoom_punch", 0.0))
                if ev.get("shock_world") is not None:
                    shock_world = ev["shock_world"]
                    shock_elapsed = 0.0
                if ev["xray_trigger"]:
                    xray_timer = 1.25
                if ev["finisher_landed"]:
                    fatality_scored = True
                if ev.get("callout"):
                    callouts.append(ev["callout"])

                # Play unique sound effects triggered this frame (deduplicated per frame)
                for snd_name in dict.fromkeys(sfx_events):
                    sound.play(snd_name)

                if callouts:
                    callout_text = callouts[-1]
                    callout_timer = 1.35

                # Round & Finish-Him Flow
                if round_state == "FIGHT" and (p1.hp <= 0.0 or p2.hp <= 0.0 or round_timer <= 0.0):
                    winner = p1 if p1.hp >= p2.hp else p2
                    loser = p2 if winner is p1 else p1
                    winner.wins += 1
                    if winner.wins >= 2 and round_timer > 0.0 and not loser.pit_falling:
                        round_state = "FINISH_HIM"
                        round_state_timer = 0.0
                        fatality_scored = False
                        loser.hp = 1.0
                        loser.state = "DIZZY"
                        loser.state_time = 0.0
                        loser.wakeup_invuln_timer = 0.0
                        loser.vx = 0.0
                        winner.meter = 100.0
                        for ak in winner.ability_cooldowns:
                            winner.ability_cooldowns[ak] = 0.0
                        sound.play("finish_him")
                    else:
                        if round_timer > 0.0:
                            loser.hp = 0.0
                            loser.state = "KO"
                        winner.state = "VICTORY"
                        round_state = "ROUND_OVER"
                        round_state_timer = 0.0
                        sound.play("gong_fight")

                elif round_state == "FINISH_HIM":
                    loser = p2 if p1.wins >= 2 else p1
                    winner = p1 if loser is p2 else p2
                    if loser.state == "KO" or round_state_timer > 4.8:
                        loser.hp = 0.0
                        loser.state = "KO"
                        winner.state = "VICTORY"
                        round_state = "ROUND_OVER"
                        round_state_timer = 0.0
                        sound.play("gong_fight")

                elif round_state == "ROUND_OVER":
                    wait_dur = 3.6 if (p1.pit_falling or p2.pit_falling) else 2.5
                    if round_state_timer >= wait_dur:
                        if p1.wins >= 2 or p2.wins >= 2:
                            match_over_index = 0
                            ui_screen = "MATCH_OVER"
                        else:
                            round_num += 1
                            round_timer = 99.0
                            round_state = "INTRO"
                            round_state_timer = 0.0
                            p1.reset_for_round()
                            p2.reset_for_round()
                            fx.clear()
                            sound.play("gong_fight")

        mouse_clicked = False
        ui_confirm_pressed = False
        ui_back_pressed = False
        ui_random_map = False
        pressed_this_frame.clear()
        pads.commit_frame()

        # --- Camera Update ---
        in_menus = (ui_screen != "IN_MATCH")
        if free_cam_enabled and not in_menus:
            free_cam.process_mouse(dx_m, dy_m)
            spd = free_cam.movement_speed * raw_dt * (2.0 if glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS else 1.0)
            if glfw.get_key(window, glfw.KEY_W) == glfw.PRESS:
                free_cam.position += free_cam.front * spd
            if glfw.get_key(window, glfw.KEY_S) == glfw.PRESS:
                free_cam.position -= free_cam.front * spd
            if glfw.get_key(window, glfw.KEY_A) == glfw.PRESS:
                free_cam.position -= free_cam.right * spd
            if glfw.get_key(window, glfw.KEY_D) == glfw.PRESS:
                free_cam.position += free_cam.right * spd
            if glfw.get_key(window, glfw.KEY_SPACE) == glfw.PRESS:
                free_cam.position.y += spd
            if glfw.get_key(window, glfw.KEY_LEFT_CONTROL) == glfw.PRESS:
                free_cam.position.y -= spd
            active_cam_pos = free_cam.position
            view = free_cam.get_view_matrix()
        else:
            falling = p1 if p1.pit_falling else (p2 if p2.pit_falling else None)
            if ui_screen == "CHAR_SELECT":
                # Frame both 3D ninjas squarely inside the center viewport between side dossiers & bottom cards!
                target_focus = glm.vec3(0.0, 0.80, -0.10)
                desired_pos = glm.vec3(0.0, 1.38, 5.25)
            elif ui_screen == "MAP_SELECT":
                # Sweeping panoramic showcase camera framing the 3D stage architecture, reflections & hazards!
                sway = 1.65 * math.sin(now * 0.52)
                target_focus = glm.vec3(0.0, 0.92, -1.05)
                desired_pos = glm.vec3(sway, 2.85, 8.85)
            elif ui_screen in ("MODE_MENU", "CONTROLS_MENU"):
                sway = 0.45 * math.sin(now * 0.45)
                target_focus = glm.vec3(0.0, 1.30, -0.2)
                desired_pos = glm.vec3(sway, 1.95, 6.6)
            elif ui_screen == "MATCH_OVER":
                win_f = p1 if p1.wins >= p2.wins else p2
                sway = 0.42 * math.sin(now * 0.65)
                target_focus = glm.vec3(win_f.x, 1.24, -0.15)
                desired_pos = glm.vec3(win_f.x + sway, 1.82, 4.95)
            elif falling is not None:
                # Cinematic Ledge-Lookdown Stage Fatality Camera: glides over parapet to watch the fall!
                target_focus = glm.vec3(falling.x, max(falling.y + 0.35, PitArena.PIT_FLOOR_Y + 0.95), -0.25)
                desired_pos = glm.vec3(falling.x * 0.65, max(falling.y + 3.4, PitArena.PIT_FLOOR_Y + 4.5), 3.65)
            elif round_state == "INTRO":
                # 3D Round-Intro Cinematic Sweep: low dramatic diagonal dolly settling into fighting plane!
                u_in = min(1.0, round_state_timer / 1.55)
                s_in = u_in * u_in * (3.0 - 2.0 * u_in)
                mid_x = 0.5 * (p1.x + p2.x)
                sep = abs(p1.x - p2.x)
                base_z = max(5.2, min(8.6, 4.3 + sep * 0.48))
                target_focus = glm.vec3(mid_x + (1.0 - s_in) * 0.45, 1.05 + 0.10 * s_in, -0.2)
                desired_pos = glm.vec3(
                    mid_x - (1.0 - s_in) * 2.15,
                    1.08 + 0.72 * s_in,
                    4.55 + (base_z - 4.55) * s_in,
                )
            else:
                mid_x = 0.5 * (p1.x + p2.x)
                mid_y = 1.14 + 0.38 * max(p1.y, p2.y)
                sep = abs(p1.x - p2.x)
                dist_z = max(5.15, min(8.5, 4.25 + sep * 0.48))
                # Subtle 3D lateral parallax yaw reveals the 3D sides of columns, hooks, Torii & fighters!
                orbit_x = -mid_x * 0.18 + 0.16 * math.sin(now * 0.45)
                cam_lift = 0.62
                if xray_timer > 0.0:
                    # 3D 20-degree Hero Orbit + Low-Angle Close-Up during X-Ray Bone-Breakers!
                    dist_z *= 0.70
                    orbit_dir = 1.0 if p1.state == "ATTACK" else -1.0
                    orbit_x = 1.75 * orbit_dir
                    cam_lift = 0.18
                elif fx.arcane_zones:
                    az_cur = fx.arcane_zones[-1]
                    orbit_x = 0.85 * az_cur.owner.facing
                    dist_z *= 0.92
                target_focus = glm.vec3(mid_x * 1.03, mid_y, -0.22)
                desired_pos = glm.vec3(mid_x + orbit_x, mid_y + cam_lift, dist_z)

            lerp = min(1.0, raw_dt * 7.5)
            cam_focus = cam_focus + (target_focus - cam_focus) * lerp
            cam_pos = cam_pos + (desired_pos - cam_pos) * lerp

            shake_off = glm.vec3(0.0)
            cin_roll = 0.055 if (xray_timer > 0.0 and not in_menus) else 0.0
            if shake_timer > 0.0 and not in_menus:
                shake_off.x = math.sin(now * 58.0) * shake_timer * 0.25
                shake_off.y = math.cos(now * 67.0) * shake_timer * 0.20
                cin_roll += math.sin(now * 41.0) * shake_timer * 0.045
            up_vec = glm.normalize(glm.vec3(math.sin(cin_roll), math.cos(cin_roll), 0.0))

            active_cam_pos = cam_pos + shake_off
            view = glm.lookAt(active_cam_pos, cam_focus + shake_off * 0.5, up_vec)

        if fb_w <= 0 or fb_h <= 0:
            glfw.poll_events()
            continue

        fbo.resize(fb_w, fb_h)
        if not photo_paused or in_menus:
            render_time += raw_dt
        dyn_fov = 45.0 - (zoom_punch * 4.8 if not in_menus else 0.0)
        proj = glm.perspective(glm.radians(dyn_fov), fb_w / fb_h, 0.1, 90.0)
        finish_him_fx = (round_state == "FINISH_HIM") and not in_menus
        is_xray = (xray_timer > 0.0) and (debug_mode == 0) and not in_menus
        phong_debug = 0 if debug_mode == 6 else debug_mode

        # --- Pass 0: 2048x2048 Directional Light-Space Shadow Map Pass (PCF Soft Shadows) ---
        light_space = arena.get_light_space_matrix()
        if gfx_cfg["shadows"] or debug_mode == 5:
            shadow_fbo.bind_for_writing()
            shadow_shader.use()
            shadow_shader.set_mat4("lightSpaceMatrix", light_space)
            arena.draw_shadow_casters(shadow_shader, render_time)
            p1.draw_shadow(shadow_shader, assets)
            p2.draw_shadow(shadow_shader, assets)

        # --- Pass 1: HDR 3D World + Stencil Planar Reflections + Cubemap IBL into FBO ---
        fbo.bind()
        GL.glClearColor(0.04, 0.04, 0.09, 1.0)
        GL.glClearStencil(0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT | GL.GL_STENCIL_BUFFER_BIT)

        if phong_debug == 1:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)

        shadow_fbo.bind_texture(3)
        phong.use()
        phong.set_mat4("projection", proj)
        phong.set_mat4("lightSpaceMatrix", light_space)
        phong.set_vec3("viewPos", active_cam_pos)
        phong.set_int("debugMode", phong_debug)
        phong.set_bool("enableShadows", gfx_cfg["shadows"] or debug_mode == 5)
        phong.set_bool("enableNormalMaps", gfx_cfg["normals"])
        phong.set_bool("enableIBL", gfx_cfg["reflections"])
        arena.setup_lights(phong, render_time, extra_lights=fx.active_point_lights(), finish_him=finish_him_fx)

        # Pass 1A: Stencil-Masked Real-Time Planar Reflections on Wet Bridge Deck (y = 0.0)
        use_planar_refl = (phong_debug == 0) and (not is_xray) and gfx_cfg["reflections"]
        if use_planar_refl:
            phong.set_bool("enableShadows", False)
            GL.glEnable(GL.GL_STENCIL_TEST)
            GL.glStencilFunc(GL.GL_ALWAYS, 1, 0xFF)
            GL.glStencilOp(GL.GL_KEEP, GL.GL_KEEP, GL.GL_REPLACE)
            GL.glStencilMask(0xFF)
            GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
            GL.glDepthMask(GL.GL_FALSE)
            phong.set_mat4("view", view)
            arena.draw_bridge_stencil_mask(phong)

            GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glStencilFunc(GL.GL_EQUAL, 1, 0xFF)
            GL.glStencilMask(0x00)
            GL.glEnable(GL.GL_CLIP_DISTANCE0)
            phong.set_vec4("clipPlane", 0.0, 1.0, 0.0, 0.02)
            refl_view = view * glm.scale(glm.mat4(1.0), glm.vec3(1.0, -1.0, 1.0))
            phong.set_mat4("view", refl_view)
            arena.draw_reflected_props(phong, render_time)
            p1.draw(phong, assets, xray_active=False, reflection_pass=True)
            p2.draw(phong, assets, xray_active=False, reflection_pass=True)
            fx.draw(phong, assets)

            GL.glDisable(GL.GL_CLIP_DISTANCE0)
            phong.set_vec4("clipPlane", 0.0, 1.0, 0.0, 10000.0)
            GL.glDisable(GL.GL_STENCIL_TEST)
            GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
            phong.set_bool("enableShadows", gfx_cfg["shadows"] or debug_mode == 5)

        # Pass 1B: Main 3D Scene + PCF Shadows + Cubemap IBL + Contact AO + Battle Decals
        phong.use()
        phong.set_mat4("view", view)
        if use_planar_refl:
            arena.draw_bridge_surface(phong, blend_reflection=True)
        arena.draw(phong, render_time, skip_top_surface=use_planar_refl)

        if phong_debug == 0:
            arena.draw_contact_shadows(phong, (p1, p2))
            fx.draw_decals(phong, assets)

        p1.draw(phong, assets, xray_active=is_xray)
        p2.draw(phong, assets, xray_active=is_xray)
        fx.draw(phong, assets)

        if phong_debug == 1:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

        if show_hitboxes and not in_menus:
            p1.draw_debug_hitboxes(phong, assets)
            p2.draw_debug_hitboxes(phong, assets)
            phong.set_int("debugMode", phong_debug)

        if phong_debug == 0:
            arena.draw_skybox(sky_shader, view, proj, finish_him=finish_him_fx, time_sec=render_time)

        # --- Pass 2: FBO Post-Processing (SSAO + Volumetric God Rays + Bloom + Bokeh DoF + ACES) ---
        shock_uv = (0.5, 0.5)
        active_shock = -1.0
        if shock_elapsed >= 0.0 and shock_world is not None and not in_menus:
            clip = proj * view * glm.vec4(shock_world[0], shock_world[1], shock_world[2], 1.0)
            if clip.w > 0.05:
                shock_uv = (float(clip.x / clip.w) * 0.5 + 0.5, float(clip.y / clip.w) * 0.5 + 0.5)
                active_shock = shock_elapsed

        # Project Stage Celestial Light Anchor into Screen UV for Radial Volumetric God Rays!
        sun_world, ray_col = arena.celestial_godray_source(now)
        sun_clip = proj * view * glm.vec4(sun_world.x, sun_world.y, sun_world.z, 1.0)
        if sun_clip.w > 0.1 and debug_mode == 0:
            sun_uv = (float(sun_clip.x / sun_clip.w) * 0.5 + 0.5, float(sun_clip.y / sun_clip.w) * 0.5 + 0.5)
            in_front = 1.0 if (-0.45 <= sun_uv[0] <= 1.45 and -0.45 <= sun_uv[1] <= 1.45) else 0.0
            eff_ray_col = (ray_col[0] * in_front, ray_col[1] * in_front, ray_col[2] * in_front)
        else:
            sun_uv = (0.5, 0.75)
            eff_ray_col = (0.0, 0.0, 0.0)

        if debug_mode != 0 or ui_screen == "MAP_SELECT":
            dof_str = 0.0
        elif is_xray:
            dof_str = 0.90
        elif finish_him_fx or (not in_menus and round_state == "INTRO"):
            dof_str = 0.55
        elif ui_screen in ("CHAR_SELECT", "MODE_MENU", "CONTROLS_MENU", "MATCH_OVER"):
            dof_str = 0.42
        else:
            dof_str = 0.22 if fx.arcane_zones else 0.0
        focal_d = float(glm.length(active_cam_pos - cam_focus))

        low_hp = 1.0 if (not in_menus and min(p1.hp, p2.hp) < Fighter.MAX_HP * 0.25 and round_state == "FIGHT") else 0.0
        post_shader.use()
        post_shader.set_float("time", now)
        post_shader.set_vec2("texelSize", 1.0 / max(fb_w, 1), 1.0 / max(fb_h, 1))
        post_shader.set_vec2("shockCenter", shock_uv[0], shock_uv[1])
        post_shader.set_float("shockTime", active_shock)
        post_shader.set_float("lowHpPulse", low_hp)
        post_shader.set_float("hitFlash", min(1.0, hit_flash) if not in_menus else 0.0)
        post_shader.set_float("xrayMode", 1.0 if is_xray else 0.0)
        post_shader.set_float("finishHimTint", 1.0 if finish_him_fx else 0.0)
        post_shader.set_float("dofStrength", dof_str)
        post_shader.set_float("focusDist", focal_d)
        post_shader.set_bool("enableSSAO", gfx_cfg["ssao"] and debug_mode == 0)
        post_shader.set_bool("enableGodRays", gfx_cfg["godrays"] and debug_mode == 0)
        post_shader.set_bool("enablePostHDR", gfx_cfg["hdr"] or debug_mode != 0)
        post_shader.set_int("postDebugMode", debug_mode)
        post_shader.set_vec2("sunScreenPos", sun_uv[0], sun_uv[1])
        post_shader.set_vec3("godRayColor", eff_ray_col[0], eff_ray_col[1], eff_ray_col[2])
        fbo.unbind_and_draw(post_shader)

        # --- Pass 3: 2D Orthographic UI ---
        if ui_screen == "MODE_MENU":
            hud.draw_menu_overlay(
                fb_w, fb_h, menu_index, has_started_once, sound.muted, now,
                pad_status=pads.status_label, bgm_vol=sound.bgm_volume,
                sfx_vol=sound.sfx_volume, mouse_pos=(ui_mx, ui_my),
            )
        elif ui_screen == "CONTROLS_MENU":
            hud.draw_controls_overlay(fb_w, fb_h, now, pad_status=pads.status_label, mouse_pos=(ui_mx, ui_my))
        elif ui_screen == "MATCH_OVER":
            win_f = p1 if p1.wins >= p2.wins else p2
            hud.draw_match_over_overlay(
                fb_w, fb_h, win_f.name, win_f.armor_color,
                p1.name, p1.wins, p2.name, p2.wins,
                arena.stage_info["name"], fatality_scored,
                arena.stage_info["finisher_banner"],
                match_over_index, now, mouse_pos=(ui_mx, ui_my),
            )
        elif ui_screen == "CHAR_SELECT":
            hud.draw_char_select_overlay(fb_w, fb_h, char_slot, p1_char_idx, p2_char_idx, now)
        elif ui_screen == "MAP_SELECT":
            hud.draw_map_select_overlay(fb_w, fb_h, stage_idx, p1_char_idx, p2_char_idx, now)
        else:
            banner_txt, banner_sub, banner_col = "", "", (1.0, 0.82, 0.20, 1.0)
            fin_banner = arena.stage_info["finisher_banner"]
            if round_state == "INTRO":
                if round_state_timer < 0.95:
                    banner_txt = f"ROUND {round_num}"
                else:
                    banner_txt = "FIGHT!"
                    banner_col = (1.0, 0.30, 0.18, 1.0)
            elif round_state == "FINISH_HIM":
                banner_txt = "FINISH HIM!"
                banner_sub = f"PRESS [R] UPPERCUT, [Q/L1] ARCANE OR [T] X-RAY FOR {fin_banner}"
                banner_col = (1.0, 0.16, 0.16, 1.0)
            elif round_state == "ROUND_OVER":
                win_f = p1 if p1.wins > p2.wins or p2.hp <= 0.0 else p2
                if fatality_scored:
                    banner_txt = fin_banner
                    banner_sub = f"{win_f.name} WINS THE MATCH!"
                    banner_col = (1.0, 0.14, 0.14, 1.0)
                else:
                    banner_txt = f"{win_f.name} WINS!"

            hud.draw_combat_hud(
                fb_w, fb_h, p1, p2, round_num, round_timer,
                banner_txt, banner_sub, banner_col, callout_text,
                game_mode, ai_p2, show_ai_brain, sound.muted, now,
                stage_name=arena.stage_info["name"],
            )

        if show_gfx_lab:
            cur_fps = 1.0 / max(raw_dt, 1e-4)
            hud.draw_gfx_inspector_overlay(fb_w, fb_h, gfx_cfg, cur_fps, DEBUG_NAMES[debug_mode], photo_paused)

        glfw.swap_buffers(window)
        glfw.poll_events()

        frames += 1
        if max_frames and frames >= max_frames:
            break

    sound.shutdown()
    glfw.terminate()


if __name__ == "__main__":
    main()
