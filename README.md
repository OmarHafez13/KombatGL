# KombatGL : The Pit (OpenGL 3.3 Core + 4 Ninjas + Audio + Neural AI)

A 3D classic *Mortal Kombat*–inspired fighting game built for **CS352 Computer Graphics** in **Python + Modern OpenGL 3.3 Core Profile**, using **only** the 5 course packages (`PyOpenGL`, `glfw`, `PyGLM`, `numpy`, `Pillow`) plus Python's standard library for multi-channel procedural `.wav` audio.

## Run in VS Code
Open this folder in VS Code and press **`F5`** (or run `.venv\Scripts\python.exe main.py`).

## Study PDFs Included in This Folder
1. **`1_Step_By_Step_Discussion_Guide.pdf`** — Simplified step-by-step explanation of Steps 1–8 + TA viva Q&A + live demo hotkey cheat-sheet.
2. **`2_OpenGL_and_AI_Code_Reference.pdf`** — Complete reference of every OpenGL / GLFW / PyGLM / FBO / Shader function used + annotated Pure-NumPy Neural AI, 3D Spear matrix math, and multi-channel audio code.

## Playable 4-Ninja Roster
- **SCORPION (Gold):** `[H]` Hellfire Blast (Burn) | `[E]` *"GET OVER HERE!"* 3D Chained Harpoon Spear Pull
- **SUB-ZERO (Cyan):** `[H]` Ice Freeze Blast (3D Ice Block) | `[E]` Glacial Low Ice Slide (ducks projectiles!)
- **REPTILE (Emerald):** `[H]` Acid Venom Spit (Poison DoT) | `[E]` Chameleon Dash + Stealth Invisibility (`GL_BLEND`)
- **ERMAC (Crimson):** `[H]` Soul-Fire Blast | `[E]` Mystic Telekinetic Mid-Air Lift & Slam

## Controls

### Interactive Menus (`M` or `TAB` anytime)
- **Step 1 (Mode & Difficulty Menu):** `Up / Down` (or Mouse) + `Enter / Space / Click`
- **Step 2 (4-Ninja Character Select):** `Left / Right` (or Mouse) + `Enter / Space / Click` (`Backspace` = Back)
- **`0` (Zero Key):** Mute / Unmute Music & Sound Effects

### Player 1 Controls
| Key | Action |
|---|---|
| `A` / `D` | Walk Backward / Forward |
| `W` / `S` | Jump / Crouch (ducks high punches & projectiles) |
| `Left Shift` | Block |
| `F` | Fast Jab (tap `F, F` for 2-Hit Combo) |
| `G` | Roundhouse Kick (`S + G` = Low Leg Sweep — beats standing block!) |
| `R` (or `S + F`) | Classic MK Rising Uppercut |
| `H` | Elemental Orb Projectile (30 Meter) |
| `E` | **Ninja Signature Power!** (25 Meter — Spear Pull / Ice Slide / Stealth / Telekinesis) |
| `T` | **X-Ray Bone-Breaker Strike!** (75 Meter — or during *"FINISH HIM!"*) |

### Player 2 Controls (in 2-Player Local Versus Mode)
- `Arrows` + `Right Shift` (Block) + `J` (Jab), `K` (Kick), `U` (Uppercut), `I` (Projectile), `L` (Signature Power), `O` (X-Ray Strike) — **or plug in a 2nd PS5 DualSense Controller!**

### PS5 DualSense / Gamepad Controls (Plug-and-Play USB, Bluetooth, or DualSenseX!)
| PS5 Button | Action |
|---|---|
| `D-Pad` or `Left Stick` | Walk, Jump, Crouch & Navigate Menus |
| `Square` (`□`) | Fast Jab / 2-Hit Combo |
| `Cross` (`✕`) | Roundhouse Kick (`Down + ✕` = Low Sweep!) / Confirm in Menus |
| `Triangle` (`△`) | Classic MK Rising Uppercut |
| `Circle` (`○`) | Elemental Orb Projectile / Back in Menus |
| `R1` or `L1` | **Ninja Signature Power!** (*"GET OVER HERE!"* Spear / Ice Slide / Stealth / Telekinesis) |
| `R2` | Block |
| `L2 + R2` together | **X-Ray Bone-Breaker Strike!** (75 Meter — or during *"FINISH HIM!"*) |
| `Options` | Open / Close Menu |
| `Create / Share` | Toggle Live Neural AI Brain Panel |

### TA Discussion / Live Pipeline Debug Hotkeys
- **`B`** — Toggle On-Screen **Live Neural AI Probability Bars**
- **`X`** — Toggle **3D Wireframe Hitboxes & Hurtboxes**
- **`V`** — Cycle **5 CS352 Shader Debug Views** (*Full Lit*, *Wireframe*, *Surface Normals*, *Specular-Only*, *Linear Depth*)
- **`C`** — Toggle **Dynamic MK Fighting Camera** ↔ **Free-Fly 3D Camera** (`WASD` + `Space`/`LeftCtrl` + Mouse)
- **`Backspace`** — Restart current match
