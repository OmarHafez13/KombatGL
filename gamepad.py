"""gamepad.py - Plug-and-Play PS5 DualSense & Gamepad Input Manager (GLFW).

Works out-of-the-box with ZERO extra libraries via GLFW:
  - Native Sony PS5 DualSense / DualSense Edge (USB or Bluetooth DirectInput)
  - DualSenseX / DS4Windows / Steam Input (Standard GLFW XInput Gamepad)
  - Hot-plugging mid-game + 1-Controller (P1 vs AI / P1 vs Keyboard P2)
    and 2-Controller Couch PvP (Controller 1 = P1, Controller 2 = P2)!

PS5 Mortal Kombat Button Layout:
  - D-Pad / Left Stick : Walk, Jump, Crouch & Menu Navigation
  - Square   (West)    : Fast Jab / 2-Hit Combo
  - Cross    (South)   : Roundhouse Kick  (Down + Cross = Low Sweep!)
  - Triangle (North)   : Classic MK Rising Uppercut
  - Circle   (East)    : Elemental Orb Projectile (Back in Menus)
  - L1                 : Graphical Arcane Art! (Raiden Sky Thunderbolt / Hellfire Pillar / Glacial Spire / etc.)
  - R1                 : Signature Power ('GET OVER HERE!' Spear / Slide / Electric Fly / etc.)
  - R2                 : Block
  - L2 + R2 together   : X-RAY BONE-BREAKER STRIKE!
  - Options            : Open / Close Menu (Confirm in Menus)
"""
import glfw


class _PadSnapshot:
    """Normalized state of a single controller for edge-detection across frames."""

    __slots__ = (
        "left", "right", "up", "down",
        "square", "cross", "circle", "triangle",
        "l1", "r1", "l2", "r2", "options", "share",
    )

    def __init__(self):
        self.left = self.right = self.up = self.down = False
        self.square = self.cross = self.circle = self.triangle = False
        self.l1 = self.r1 = self.l2 = self.r2 = False
        self.options = self.share = False


def _joy_name(jid: int) -> str:
    raw = glfw.get_joystick_name(jid)
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="ignore").lower()
    return str(raw).lower()


def _read_single_joystick(jid: int) -> _PadSnapshot | None:
    if not glfw.joystick_present(jid):
        return None

    snap = _PadSnapshot()
    name = _joy_name(jid)
    is_sony_raw = any(k in name for k in ("dualsense", "wireless controller", "sony", "ps5", "ps4"))

    # Path A: Standard GLFW Gamepad Mapping (DualSenseX / XInput / SDL-mapped DualSense)
    if glfw.joystick_is_gamepad(jid):
        st = glfw.get_gamepad_state(jid)
        if st is not None:
            b = st.buttons
            ax = st.axes

            lx = float(ax[glfw.GAMEPAD_AXIS_LEFT_X])
            ly = float(ax[glfw.GAMEPAD_AXIS_LEFT_Y])
            lt = float(ax[glfw.GAMEPAD_AXIS_LEFT_TRIGGER])
            rt = float(ax[glfw.GAMEPAD_AXIS_RIGHT_TRIGGER])

            snap.left = bool(b[glfw.GAMEPAD_BUTTON_DPAD_LEFT]) or (lx < -0.38)
            snap.right = bool(b[glfw.GAMEPAD_BUTTON_DPAD_RIGHT]) or (lx > 0.38)
            snap.up = bool(b[glfw.GAMEPAD_BUTTON_DPAD_UP]) or (ly < -0.52)
            snap.down = bool(b[glfw.GAMEPAD_BUTTON_DPAD_DOWN]) or (ly > 0.45)

            # Positional face buttons: X=West(Square), A=South(Cross), B=East(Circle), Y=North(Triangle)
            snap.square = bool(b[glfw.GAMEPAD_BUTTON_X])
            snap.cross = bool(b[glfw.GAMEPAD_BUTTON_A])
            snap.circle = bool(b[glfw.GAMEPAD_BUTTON_B])
            snap.triangle = bool(b[glfw.GAMEPAD_BUTTON_Y])

            snap.l1 = bool(b[glfw.GAMEPAD_BUTTON_LEFT_BUMPER])
            snap.r1 = bool(b[glfw.GAMEPAD_BUTTON_RIGHT_BUMPER])
            snap.l2 = lt > 0.18
            snap.r2 = rt > 0.18
            snap.options = bool(b[glfw.GAMEPAD_BUTTON_START])
            snap.share = bool(b[glfw.GAMEPAD_BUTTON_BACK])
            return snap

    # Path B: Raw DirectInput Fallback (Sony PS5 DualSense USB / Bluetooth without XInput wrapper)
    btns_ptr, btn_count = glfw.get_joystick_buttons(jid)
    axes_ptr, axis_count = glfw.get_joystick_axes(jid)
    hats_ptr, hat_count = glfw.get_joystick_hats(jid)

    btns = [bool(btns_ptr[i]) for i in range(btn_count)] if btn_count else []
    axes = [float(axes_ptr[i]) for i in range(axis_count)] if axis_count else []
    hat = int(hats_ptr[0]) if hat_count else 0

    def btn(idx: int) -> bool:
        return btns[idx] if idx < len(btns) else False

    lx = axes[0] if len(axes) > 0 else 0.0
    ly = axes[1] if len(axes) > 1 else 0.0

    snap.left = bool(hat & glfw.HAT_LEFT) or (lx < -0.38)
    snap.right = bool(hat & glfw.HAT_RIGHT) or (lx > 0.38)
    snap.up = bool(hat & glfw.HAT_UP) or (ly < -0.52)
    snap.down = bool(hat & glfw.HAT_DOWN) or (ly > 0.45)

    if is_sony_raw or len(btns) >= 12:
        # Sony DualSense DirectInput button indices: 0=Square, 1=Cross, 2=Circle, 3=Triangle
        snap.square = btn(0)
        snap.cross = btn(1)
        snap.circle = btn(2)
        snap.triangle = btn(3)
        snap.l1 = btn(4)
        snap.r1 = btn(5)
        snap.l2 = btn(6) or (len(axes) > 3 and axes[3] > 0.25)
        snap.r2 = btn(7) or (len(axes) > 4 and axes[4] > 0.25)
        snap.share = btn(8)
        snap.options = btn(9)
    else:
        # Generic XInput-like fallback
        snap.cross = btn(0)
        snap.circle = btn(1)
        snap.square = btn(2)
        snap.triangle = btn(3)
        snap.l1 = btn(4)
        snap.r1 = btn(5)
        snap.share = btn(6)
        snap.options = btn(7)
    return snap


class GamepadManager:
    """Polls connected PS5 / XInput controllers each frame & generates edge-triggered commands."""

    def __init__(self):
        self._prev: dict[int, _PadSnapshot] = {}
        self.active_jids: list[int] = []
        self.status_label: str = ""

    def poll(self):
        """Discover active controllers (deduplicating DualSenseX virtual clones when 1 physical pad is used)."""
        raw_jids = [jid for jid in range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1) if glfw.joystick_present(jid)]

        # If DualSenseX creates BOTH a Sony DirectInput entry and an emulated Xbox Gamepad entry
        # for a single physical PS5 controller, prefer the GLFW Gamepad-mapped entry so 1 pad != 2 players!
        sony_raw = []
        mapped_xbox = []
        others = []
        for jid in raw_jids:
            nm = _joy_name(jid)
            if any(k in nm for k in ("dualsense", "wireless controller", "sony", "ps5", "ps4")):
                sony_raw.append(jid)
            elif any(k in nm for k in ("xbox", "xinput")):
                mapped_xbox.append(jid)
            else:
                others.append(jid)

        if sony_raw and len(mapped_xbox) == len(sony_raw):
            # DualSenseX active without HidHide -> use the clean XInput virtual pads to avoid double-registration
            chosen = mapped_xbox + others
        else:
            chosen = raw_jids

        self.active_jids = chosen[:2]
        if len(self.active_jids) == 1:
            self.status_label = "PS5 CONTROLLER READY"
        elif len(self.active_jids) >= 2:
            self.status_label = "2 CONTROLLERS READY"
        else:
            self.status_label = ""

        self._curr: dict[int, _PadSnapshot] = {}
        for slot, jid in enumerate(self.active_jids):
            snap = _read_single_joystick(jid)
            if snap is not None:
                self._curr[slot] = snap

    def _edges_for_slot(self, slot: int) -> tuple[_PadSnapshot | None, _PadSnapshot]:
        curr = self._curr.get(slot)
        prev = self._prev.get(slot, _PadSnapshot())
        return curr, prev

    def commit_frame(self):
        """Call at the end of the frame so next frame detects fresh button presses."""
        self._prev = dict(self._curr)

    def menu_events(self, include_slot_1: bool = False) -> dict:
        """Returns menu navigation edge events from Controller 1 (and Controller 2 if requested)."""
        out = {"up": False, "down": False, "left": False, "right": False,
               "confirm": False, "back": False, "toggle_menu": False, "toggle_brain": False}
        slots = (0, 1) if include_slot_1 else (0,)
        for s in slots:
            curr, prev = self._edges_for_slot(s)
            if curr is None:
                continue
            out["up"] = out["up"] or (curr.up and not prev.up)
            out["down"] = out["down"] or (curr.down and not prev.down)
            out["left"] = out["left"] or (curr.left and not prev.left)
            out["right"] = out["right"] or (curr.right and not prev.right)
            out["confirm"] = out["confirm"] or (curr.cross and not prev.cross) or (curr.options and not prev.options)
            out["back"] = out["back"] or (curr.circle and not prev.circle)
            out["toggle_menu"] = out["toggle_menu"] or (curr.options and not prev.options)
            out["toggle_brain"] = out["toggle_brain"] or (curr.share and not prev.share)
        return out

    def fighter_commands(self, slot: int) -> dict:
        """Returns combat commands for `slot` (0 = P1, 1 = P2) with crisp edge triggers."""
        curr, prev = self._edges_for_slot(slot)
        if curr is None:
            return {}

        xray_now = curr.l2 and curr.r2
        xray_prev = prev.l2 and prev.r2

        return {
            "left": curr.left,
            "right": curr.right,
            "up": curr.up and not prev.up,
            "down": curr.down,
            "block": curr.r2 and not curr.l2,
            "punch": curr.square and not prev.square,
            "kick": curr.cross and not prev.cross,
            "uppercut": curr.triangle and not prev.triangle,
            "special": curr.circle and not prev.circle,
            "arcane": curr.l1 and not prev.l1,
            "signature": curr.r1 and not prev.r1,
            "xray": xray_now and not xray_prev,
        }


def merge_commands(kb_cmd: dict, pad_cmd: dict) -> dict:
    """Merges Keyboard + PS5 Controller commands seamlessly so both work anytime!"""
    if not pad_cmd:
        return kb_cmd
    if not kb_cmd:
        return pad_cmd
    return {k: bool(kb_cmd.get(k) or pad_cmd.get(k)) for k in set(kb_cmd) | set(pad_cmd)}
