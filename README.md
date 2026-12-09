# KombatGL — 3D Arcade Fighting Game Engine & Adaptive Neural AI

**KombatGL** is a real-time 3D *Mortal Kombat*–inspired fighting game built from scratch in **Python** and **Modern OpenGL 3.3 Core Profile**. Every 3D warrior, articulated skeletal animation, Verlet cloth ribbon, multi-pass GLSL lighting/post-processing shader, procedural `.wav` sound effect, and neural-network AI opponent runs without an external game engine or deep-learning framework—relying purely on `PyOpenGL`, `glfw`, `PyGLM`, `numpy`, and `Pillow`.

| Sky Temple & Graphical Arcane Arts | Live CG Pipeline Lab & Adaptive Neural AI |
| :---: | :---: |
| ![Sky Temple Combat](docs/screenshots/sky_temple_combat.png) | ![Adaptive AI and CG Pipeline Lab](docs/screenshots/adaptive_ai_and_cg_lab.png) |
| **5-Warrior Interactive Character Select** | **The Dead Pool — Living 3D Foundry Arena** |
| ![Character Select](docs/screenshots/character_select.png) | ![The Dead Pool Arena](docs/screenshots/dead_pool_arena.png) |

---

## Overall Summary & About the Game

**KombatGL** reimagines classic arcade 2.5D *Mortal Kombat* combat inside a fully three-dimensional OpenGL 3.3 Core rendering pipeline. Rather than loading static pre-baked character animations or relying on pre-built engine subsystems, the project synthesizes its entire visual, physical, and tactical simulation mathematically at runtime:

- **Articulated 3D Martial-Arts Combat:** Five iconic warriors (*Scorpion*, *Sub-Zero*, *Reptile*, *Ermac*, and *Raiden*) are constructed from parametric 3D anatomical meshes assembled across a **15-joint hierarchical `4×4` skeletal matrix tree**. Strikes follow a three-phase martial-arts motion curve (chambered anticipation, high-velocity impact snap with proximity footwork magnetism, and weighted follow-through), supporting fluid **3-hit combo chains** (`Jab -> Cross -> 360° Spinning Tornado Hook-Kick`), special/uppercut cancels, **Counter-Hits** (`1.20×` startup-interrupt bonus with directional 3D torso twist), **Graphical Arcane Arts**, **X-Ray Bone-Breaker** anatomical skeleton views, and **Stage Hazard Fatalities**.
- **Multi-Pass 3D Graphics & Living Worlds:** Four distinct arenas (*The Pit*, *The Dead Pool*, *Lin Kuei Frost Shrine*, and *Sky Temple*) combine foreground-to-background 3D architectural parallax, kinetic environmental machinery and creatures (counter-rotating iron foundry gears, dripping acid meat-hooks, circling 3D winged gargoyles, floating cryo-lotus shrine lanterns, and levitating Raijin cloud islands), and stage-tuned **3-point + chasm under-bounce lighting**. Each frame executes a **4-pass OpenGL pipeline** featuring `2048×2048` Poisson-disk PCF soft shadow mapping, stencil-masked real-time planar floor reflections, Schlick-Fresnel skybox cubemap IBL, screen-space cotangent normal mapping, depth-buffer spiral SSAO, radial volumetric god rays, `GL_RGBA16F` HDR bloom, depth-aware Bokeh Depth-of-Field, and ACES filmic tone mapping.
- **Standout Adaptive Neural Network AI:** Single-player and AI-vs-AI Spectate matches are driven by a **pure-NumPy Multi-Layer Perceptron (`12 -> 32 ReLU -> 9 Softmax`)** paired with three distinct difficulty personalities (*Novice Brawler*, *Tactical Duelist*, and *Adaptive Grandmaster*). On Hard mode, an **Online 5-Habit Player Pattern Learner** continuously observes how the human player fights—tracking jump frequency, standing high-guard turtling, crouch-camping, projectile zoning, and close-range button-mashing—and dynamically rewires the AI's tactical action probabilities mid-round while displaying its live tactical read on screen.

---

## Key Features

### 1. Multi-Pass OpenGL 3.3 Core Rendering Pipeline
- **Pass 0 — `2048×2048` Directional Shadow Mapping (`shadow_depth.vs/.fs`):** Renders stage architecture and articulated 3D fighter skeletons from the celestial directional light's orthographic projection into a hardware depth FBO, sampled with a **9-tap rotated Poisson-disk PCF kernel** and slope-scaled bias for crisp, grounding soft shadows.
- **Pass 1A — Stencil-Masked Planar Reflections:** Uses `GL_STENCIL_TEST`, an inverted `Y` reflection view matrix, and hardware `GL_CLIP_DISTANCE0` clipping to render real-time mirrored 3D fighters, projectiles, lightning bolts, and arena monuments across wet stone, polished marble, and glacial ice bridge decks.
- **Pass 1B — HDR Lit 3D Scene (`phong_mk.vs/.fs`):**
  - **Blinn-Phong + 3-Point & Chasm Under-Bounce Lighting:** Combines directional moonlight/stormlight, up to 6 flickering brazier & projectile point lights, back-rim silhouette illumination, and upward hemisphere under-bounce lighting (`underLightColor`) radiating from boiling acid vats, glacial ice chasms, stormclouds, and forge pits below each bridge.
  - **Screen-Space Cotangent TBN Normal Mapping:** Perturbs per-fragment surface normals via `dFdx`/`dFdy` cotangent frames without requiring precomputed tangents on procedural meshes.
  - **Schlick-Fresnel Skybox Cubemap IBL:** Reflects each stage's `GL_TEXTURE_CUBE_MAP` environment across metallic armor plates, shin guards, gauntlets, and polished floors at grazing angles.
  - **Procedural 3D Progressive Battle Damage & Elemental Shaders:** Accumulates high-frequency metallic armor scratches, bruised fabric darkening, crystalline Sub-Zero frost rime (`frostCoat`), glowing Scorpion/Ermac ember char (`scorchCoat`), and Reptile acid sheen directly in fragment shader space as a round progresses.
  - **3D Verlet Cloth Simulation & Ribbon Motion Trails:** Simulates gravity, aerodynamic drag, wind gusts, and sphere collision constraints on ninja headband streamers and Raiden's twin waist obi sashes, alongside dynamic `GL_TRIANGLE_STRIP` weapon/limb swing ribbons.
- **Pass 2 — `GL_RGBA16F` HDR Post-Processing (`post_fbo.vs/.fs`):**
  - **Depth-Buffer Spiral SSAO:** Reconstructs linear view-space depth from the hardware `GL_DEPTH24_STENCIL8` texture using a 10-tap golden-angle spiral kernel to ground crevices and feet.
  - **Volumetric Crepuscular God Rays:** Projects each arena's celestial light source into screen UV space and marches 16 occlusion-aware radial light-shaft samples past pillars, Torii beams, and Raijin drums.
  - **HDR Bloom, Bokeh Depth-of-Field, Refractive Shockwaves & ACES Tone Mapping:** Extracts bright emissive energy (`> 1.0`), applies a depth-aware golden-angle Bokeh blur during intros, menus, Arcane Arts, and X-Ray strikes, warps screen UVs on heavy impacts, and maps HDR radiance through an **ACES Filmic** curve.
- **Pass 3 — Orthographic Arcade UI & Live Telemetry (`hud.vs/.fs`):** Custom procedural vector HUD, 3-step tournament selection flow, live `[F1]` **CG Pipeline Lab Switchboard** (toggle individual rendering passes `1–6` live with FPS/frame-time telemetry), `[P]` **3D Bullet-Time Photo Mode**, `[C]` **360° Free-Fly Camera**, and `[V]` **7-Mode Shader Inspector**.

---

### 2. Standout Feature: Adaptive Pure-NumPy Neural AI
The AI opponent (`ai_fighter.py` & `train_ai.py`) runs a 2-layer `PolicyMLP` trained via mini-batch Softmax Cross-Entropy backpropagation and headless self-play in pure NumPy (~6 seconds on CPU, zero PyTorch/TensorFlow dependencies). Rather than merely scaling reaction timers, each difficulty level embodies a distinct fighting personality:

| Difficulty | Persona | Behavioral Profile & Tactical Capabilities |
| :--- | :--- | :--- |
| **Easy** | `NOVICE BRAWLER` | Eager single-hit brawler (`max_combo_hits = 1`) that favors straightforward walk-ins and basic punches/kicks. Never crouch-blocks low sweeps (`0%` low-guard read), does not cancel into specials or X-Rays, and leaves natural rookie openings after whiffed attacks. |
| **Medium** | `TACTICAL DUELIST` | Disciplined martial artist (`max_combo_hits = 2`) that expresses its chosen warrior's authentic archetype—rotating 2-hit combos and occasional signature cancels while spacing with Spear Pulls, Ice Orbs & Glacial Slides, Electro Orbs & Sky Thunderbolts, Stealth rushdowns, and Telekinetic Slams. |
| **Hard** | `ADAPTIVE GRANDMASTER` | Executes **multi-route hit-confirmed 3-to-7 hit combos** (linking *Flying Jump-In Kicks*, *Jab -> Cross -> Signature / Arcane / X-Ray Cancels*, and *Spear / Ice-Freeze stun conversions*), audibles mid-string into *Low Sweeps* on standing block, aborts whiffed strings, enforces **Anti-Spam Move Freshness & Okizeme Wakeup Spacing**, and runs the **Online 5-Habit Player Pattern Learner**. |

#### How Hard Mode Adapts Live (`ONLINE HABIT ADAPTATION RADAR`)
Press **`B`** (or **Share/Create** on PS4/PS5) during any match to watch the AI's 9 live action probabilities alongside its 5-bar habit tracker (trigger threshold at `30%`):
1. **`JUMP` (Aerial Jump-In Habit):** Suppresses unsafe ground projectiles and boosts **Anti-Air Rising Uppercut** (`[R]`) probability the instant the player leaves the ground.
2. **`HI-BLK` (Standing High-Guard Turtle):** Detects passive standing blockers, rushes into close range, and forces **Low Leg Sweeps** (`S + G`) or Sub-Zero **Low Ice Slides** that bypass standing guard.
3. **`CROUCH` (Crouch-Camper):** Learns when a player ducks high jabs and horizontal orbs—suppressing whiffed high attacks while switching to mid **Roundhouse Kicks**, **Overhead Jump-In Kicks**, and vertical **Arcane Arts** (such as Raiden's *Sky Thunderbolt* or Scorpion's *Hellfire Pillar*).
4. **`ZONER` (Projectile Spammer):** Recognizes long-range fireball/iceball patterns and counters with projectile-evading signatures (*Sub-Zero Low Slide*, *Raiden Electric Fly*, *Reptile Stealth*), forward jump-ins, or long-range counter-snipes.
5. **`AGGRO` (Close-Range Button-Masher):** Footsie-shimmies just outside jab range to bait a whiffed swing, then punishes recovery frames with a full 3-hit combo or Rising Uppercut.

---

### 3. Playable 5-Warrior Roster
Every warrior features unique 3D armor/headgear geometry, Verlet cloth ribbons, an Elemental Projectile (`[H]` / `Circle`), a Signature Power (`[E]` / `R1`), a Graphical Arcane Art (`[Q]` / `L1`), and a `75`-meter **X-Ray Bone-Breaker** (`[T]` / `L2+R2`):

| Warrior | Clan / Realm | `[H]` Elemental Orb | `[E]` / `R1` Signature Power | `[Q]` / `L1` Graphical Arcane Art |
| :--- | :--- | :--- | :--- | :--- |
| **Scorpion** | Shirai Ryu | Hellfire Blast *(Burn)* | *"GET OVER HERE!"* 3D Chained Spear Pull | **Hellfire Eruption Pillar** *(Netherrealm lava & fire column)* |
| **Sub-Zero** | Lin Kuei | Cryo Freeze Orb *(3D Ice Block)* | Glacial Low Ice Slide *(ducks high orbs)* | **Glacial Cryo-Spire** *(shattering 3D ice crystal burst)* |
| **Reptile** | Zaterra | Acid Venom Spit *(Poison DoT)* | Chameleon Dash + Optical Stealth (`GL_BLEND`) | **Corrosive Acid Meteor Rain** *(toxic multi-droplet storm)* |
| **Ermac** | Outworld | Soul-Fire Blast | Mystic Telekinetic Mid-Air Lift & Slam | **Mystic Soul Vortex** *(orbiting emerald spirit cyclone)* |
| **Raiden** | Earthrealm | High-Voltage Electro Orb | Thunder God Torpedo Electric Fly | **Sky Thunderbolt** *(jagged HDR heaven-to-earth lightning strike)* |

---

### 4. Four Interactive Living 3D Arenas
Each arena features multi-layered 3D depth parallax (foreground rune bollards at `z = +1.93` through deep chasm architecture beyond `z = -18`), stage-tuned directional + under-chasm bounce lighting, planar bridge reflections, and a unique **Stage Finisher** during *"FINISH HIM!"*:
- **The Pit:** Moonlit spiked stone viaduct with a deep secondary background chasm bridge, circling 3D winged shadow gargoyles, flickering flame braziers, chasm mist, and a spiked floor **Pit Fatality**.
- **The Dead Pool:** Industrial Outworld acid dungeon illuminated by pulsing emerald under-vat bounce lighting, massive counter-rotating 3D iron foundry gear-wheels, swinging ceiling chains & meat-hooks dripping glowing acid droplets, rising toxic bubbles, and an **Acid Bath Fatality**.
- **Lin Kuei Frost Shrine:** Arctic aurora sanctuary featuring a crimson lacquered 3D Torii gate, mirror-polished glacial bridge ice, bobbing cryo-lotus shrine lanterns, crystalline ice spires, falling snow, cold-air fighter breath vapor, and a **Glacier Impale Finisher**.
- **Sky Temple:** High-altitude Elder-God storm sanctum featuring a rotating 8-drum golden **Raijin Thunder Halo** with a counter-rotating inner sacred ring, levitating 3D cloud-sanctuary islands, arcing high-voltage Tesla obelisks, driving storm rain, and a **Thunder Abyss Finisher**.

---

## Controls

### Player 1 — Keyboard & Plug-and-Play PS4 / PS5 Controller
Supports **PS5 DualSense** and **PS4 DualShock 4** natively over USB or Bluetooth (DirectInput & XInput / DS4Windows / DualSenseX auto-detected):

| Action | Keyboard (P1) | PS4 / PS5 Controller | Tactical Notes |
| :--- | :--- | :--- | :--- |
| **Move / Jump / Crouch** | `A` / `D` / `W` / `S` | `D-Pad` or `Left Stick` | `S` / `Down` ducks high jabs & horizontal projectiles |
| **Block (High / Low)** | `Left Shift` (`+ S` for Low) | `R2` (`+ Down` for Low) | Standing block stops mids/highs; crouch-block stops sweeps |
| **3-Hit Martial Combo** | `F` -> `F` -> `F` | `Square (□)` × 3 | Chains *Jab -> Cross -> 360° Tornado Hook-Kick* (or cancel into `G`/`R`) |
| **Roundhouse / Low Sweep** | `G` (`S + G` = Sweep) | `Cross (✕)` (`Down + ✕`) | Low Sweep hits crouching/standing-guard turtles & knocks down |
| **Rising Uppercut** | `R` (or `S + F`) | `Triangle (△)` | Classic anti-air launcher + triggers **Stage Fatality** during *FINISH HIM!* |
| **Elemental Projectile** | `H` *(30 Meter)* | `Circle (○)` | Casts dynamic 3D point light across the arena |
| **Signature Power** | `E` *(25 Meter)* | `R1` | Spear Pull / Ice Slide / Stealth Dash / Telekinetic Slam / Electric Fly |
| **Graphical Arcane Art** | `Q` *(28 Meter)* | `L1` | Unbound AoE elemental spectacle + triggers **Stage Fatality** |
| **X-Ray Bone-Breaker** | `T` *(75 Meter)* | `L2 + R2` | Slow-mo 3D hero camera orbit + glowing internal skull/ribcage view |
| **Tournament Menu / Audio** | `M` or `TAB` / `0` (Mute) | `Options` | Switch Mode, AI Difficulty, Fighters, or Arena anytime |

### Player 2 — Local 2-Player Versus
- **Keyboard (P2):** `Arrow Keys` (Move/Jump/Crouch), `Right Shift` (Block), `J` (3-Hit Jab Combo), `K` (Kick / `Down + K` Sweep), `U` (Uppercut), `I` (Elemental Orb), `L` (Signature Power), `Y` (Graphical Arcane Art), `O` (X-Ray Strike) — **or connect a second PS4/PS5 controller**.

### Menus, Audio Mixer & Post-Match Options
- **Main Menu:** Two-column tournament layout with mode/difficulty selection plus an **Audio & Volume Mixer** offering separate **Music (BGM)** and **General Sounds (SFX)** sliders (click/drag the bar or use `−` / `+`), a one-click mute toggle (`0`), and a **Resume Match** card.
- **Controls Guide (`K` or click *Learn Controls*):** Full keyboard (P1/P2) and PS4/PS5 controller reference side by side, with combo tips and engine hotkeys.
- **Match Over Screen:** When a match ends, choose **Restart Match** (instant rematch), **Pick New Characters** (back to fighter and arena select), or **Main Menu**, using the keyboard, mouse, or controller.

### Real-Time Graphics Pipeline & Inspection Hotkeys
- **`F1` (or `9`):** Toggle **Live CG Pipeline Lab Switchboard** — press **`1`–`6`** to toggle *2048² PCF Shadows*, *Cotangent Normal Maps*, *Planar + Cubemap IBL Reflections*, *Spiral SSAO*, *Volumetric God Rays*, and *HDR Bloom + Bokeh DoF + ACES* on/off in real time.
- **`P`:** Toggle **3D Bullet-Time Photo Freeze-Frame** (combine with **`C`** Free-Fly Camera to fly 360° around frozen lightning bolts, shatter sparks, and mid-air kicks).
- **`V` (or `F3`):** Cycle **7 Shader Debug Views** (*Full Pipeline*, *Wireframe*, *Perturbed TBN Normals*, *Specular + Cubemap IBL*, *Linear Depth Buffer*, *2048² PCF Shadow Map*, *Pure SSAO Buffer*).
- **`B` (or `Share / Create`):** Toggle **Live Neural AI Probability & 5-Habit Adaptation Radar HUD**.
- **`X` (or `F2`):** Toggle **3D Wireframe Hitboxes & Hurtboxes**.
- **`C`:** Toggle **Dynamic 3D Parallax Fighting Camera** ↔ **360° Free-Fly 3D Camera** (`WASD` + `Space`/`LeftCtrl` + Mouse).

---

## Quick Start

### Prerequisites
- **Python 3.10+** on Windows, Linux, or macOS with an **OpenGL 3.3 Core** capable GPU.

### Installation & Run
```bash
# 1. Clone the repository
git clone https://github.com/OmarHafez13/KombatGL.git
cd KombatGL

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install the 5 lightweight dependencies
pip install -r requirements.txt

# 4. Launch KombatGL (procedural textures, audio & AI weights auto-generate on first run if missing)
python main.py
```

*(Optional)* To retrain the three neural AI weight checkpoints (`easy_ai.npz`, `medium_ai.npz`, `hard_ai.npz`) from scratch and run headless self-play win-rate benchmarks:
```bash
python train_ai.py
```

---

## Project Architecture

```text
KombatGL/
├── main.py              # GLFW game loop, 4-pass OpenGL renderer, dynamic 3D parallax & cinematic cameras
├── fighter.py           # 15-joint hierarchical 3D warriors, Verlet cloth, 3-hit combos, counter-hits & VFX
├── arena.py             # 4 interactive 3D worlds, kinetic props, under-bounce lighting, skyboxes & hazards
├── ai_fighter.py        # Pure-NumPy PolicyMLP inference, 3 difficulty personas & Online 5-Habit Learner
├── train_ai.py          # Standalone NumPy neural network trainer & headless self-play arena evaluator
├── hud.py               # Procedural 2D orthographic arcade UI, 3-step selector, AI Radar & CG Pipeline Lab
├── glutils.py           # OpenGL 3.3 Core Shader/Mesh/Texture/Cubemap/HDR-FBO/ShadowMapFBO utilities
├── make_resources.py    # Procedural PBR-style diffuse/specular/normal texture, skybox & WAV synthesizer
├── gamepad.py           # Hot-pluggable PS4 DualShock 4, PS5 DualSense & XInput controller mapper
├── audio.py             # Low-latency multi-channel procedural & balanced background music audio mixer
└── shaders/
    ├── shadow_depth.vs/.fs  # Pass 0: 2048x2048 directional light-space depth shadow caster pass
    ├── phong_mk.vs/.fs      # Pass 1: Blinn-Phong, 9-tap Poisson PCF, TBN normals, Schlick IBL, battle damage
    ├── skybox.vs/.fs        # Cubemap environment skybox with lightning & Finish-Him crimson grading
    ├── post_fbo.vs/.fs      # Pass 2: Spiral SSAO, Volumetric God Rays, HDR Bloom, Bokeh DoF & ACES filmic
    └── hud.vs/.fs           # Pass 3: 2D orthographic alpha-blended UI & telemetry renderer
```
