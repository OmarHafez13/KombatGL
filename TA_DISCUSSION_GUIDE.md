# KombatGL — Step-by-Step Build & TA Discussion Guide

> **Tip in VS Code:** Press **`Ctrl + Shift + V`** while viewing this file to open the formatted Markdown preview!

---

## Project Roadmap (Updated After Every Step)

- [x] **Step 1:** Project Setup & OpenGL 3.3 Environment
- [x] **Step 2:** OpenGL Utilities, GLSL Shaders & Procedural Textures
- [x] **Step 3:** 3D *"The Pit"* Arena, Cubemap Skybox & Flickering Torch Lighting
- [x] **Step 4:** Articulated 3D Ninjas (Hierarchical Matrices), Animations & Hitboxes
- [x] **Step 5:** Adaptive Fighting AI + Difficulty Modes & Live AI Brain Overlay
- [x] **Step 6:** 2D Arcade HUD, Interactive Difficulty Menu & FBO X-Ray Post-Processing
- [x] **Step 7:** Final Polish, Full Controls & PDF Study Guides

---

## Step 1 — Project Setup & OpenGL 3.3 Environment (Completed)

### What We Did (Simple Explanation)
We created a clean Python 3.12 virtual environment (`.venv`) using **only the exact 5 libraries from our CS352 lab repository**:
1. **`glfw`** — Opens the OS window and reads keyboard/mouse input (Lab 02).
2. **`PyOpenGL`** — Gives Python access to modern OpenGL 3.3 Core functions (`from OpenGL import GL`).
3. **`PyGLM`** — Performs 3D vector and $4 \times 4$ matrix math (`translate`, `rotate`, `scale`, `lookAt`, `perspective`) on the CPU (Lab 06).
4. **`numpy`** — Stores vertex buffers (`float32`) and image/AI arrays contiguously in memory for fast GPU upload.
5. **`Pillow`** — Generates and loads `.png` textures (Lab 05).

### Likely TA Question & Simple Answer
- **Q: Are you using old fixed-function OpenGL (`glBegin`/`glEnd`) or Modern OpenGL?**
  - **Answer:** **Modern OpenGL 3.3 Core Profile.** Just like Labs 02–06, `glBegin`/`glEnd` is disabled—every 3D shape is uploaded once into GPU memory using **VAOs/VBOs/EBOs**, and all rendering goes through our own **GLSL `#version 330 core` vertex and fragment shaders**.

---

## Step 2 — OpenGL Utilities, GLSL Shaders & Procedural Textures (Completed)

### Files Created
- `glutils.py` — Window helper, `Shader` class, texture/cubemap loaders, procedural 3D meshes (`Cube`, `Cylinder`, `Sphere`, `Cone`), `Framebuffer` (FBO), and `Camera`.
- `make_resources.py` — Procedurally generates all `.png` diffuse maps, specular maps, and skybox faces into `resources/textures/`.
- `shaders/` — Four vertex/fragment shader pairs (`phong_mk`, `skybox`, `post_fbo`, `hud`).

### Simple Explanation of Every Piece

#### 1. Vertex Layout (`Mesh` in `glutils.py`)
Every 3D shape (`Cube`, `Cylinder`, `Sphere`, `Cone`) packs **8 floats per vertex** into a **VBO** (`stride = 8 * 4 = 32 bytes`):
- **`location = 0` (3 floats):** 3D Position $(x, y, z)$
- **`location = 1` (3 floats):** Surface Normal $(n_x, n_y, n_z)$ — tells the shader which way the surface faces for lighting
- **`location = 2` (2 floats):** Texture Coordinate $(u, v)$ — tells the shader which part of the image wraps onto the surface

For curved shapes (`Cylinder`, `Sphere`, `Cone`), we also use an **EBO (Element Buffer Object)** so shared vertices aren't duplicated (`glDrawElements`).

#### 2. Procedural Diffuse + Specular Maps (`make_resources.py`)
Instead of downloading external images, we generate textures with **NumPy + Pillow** (same technique as our lab repo's `make_resources.py`):
- **Diffuse Map (`diffuseMap`, Texture Unit 0):** The base color/pattern of the material (stone bricks, fluted pillars, diamond-quilted ninja cloth).
- **Specular Map (`specularMap`, Texture Unit 1):** A greyscale mask controlling **shininess per pixel**. Bright pixels (`225–235`, like bronze bridge trim and metallic ninja armor borders) reflect bright light highlights, while dark pixels (`8–45`, like brick mortar and cloth) stay matte.

#### 3. Multi-Light Blinn-Phong Shader (`shaders/phong_mk.vs` & `phong_mk.fs`)
- **Vertex Shader (`phong_mk.vs`):** Multiplies each vertex by `projection * view * model` to convert from **Local Space → World Space → View Space → Clip Space**. It transforms normals using the **Normal Matrix** `mat3(transpose(inverse(model)))` so stretching a cube into a thin limb doesn't skew its lighting normals.
- **Fragment Shader (`phong_mk.fs`):** Combines:
  1. **Ambient** (dim base moonlight so shadows aren't pure black)
  2. **Diffuse** (`max(dot(norm, lightDir), 0.0)` — brighter when facing the light)
  3. **Blinn-Phong Specular** (`pow(max(dot(norm, halfwayDir), 0.0), shininess)` — shiny reflections multiplied by our `specularMap`)
  4. **Attenuated Point Lights** (`1 / (1 + linear*d + quadratic*d^2)` — so torchlight and fireball light fade naturally with distance)
  5. **Fresnel Rim Light** — subtle edge glow when `viewDir` grazes a fighter's silhouette so dark ninjas stand out clearly against the night sky.
  6. **5 Live Pipeline Debug Modes (`V` key):** Lets us switch live between *Full Lit*, *Wireframe (`GL_LINE`)*, *World Normals*, *Specular-Only*, and *Linear Depth Buffer*.

#### 4. Cubemap Skybox (`shaders/skybox.vs` & `skybox.fs`)
- Loads 6 square images (`+X, -X, +Y, -Y, +Z, -Z`) into one `GL_TEXTURE_CUBE_MAP`.
- Removes translation via `mat4(mat3(view))` so the sky/moon never gets closer when the camera moves, and sets `gl_Position = pos.xyww` so after perspective division ($w/w = 1.0$) the sky always sits at maximum depth behind the entire 3D scene.

#### 5. Off-Screen Framebuffer Object (`Framebuffer` + `shaders/post_fbo.*`)
- **Pass 1:** We draw the 3D world into an off-screen texture (`fbo.color_tex`) instead of directly onto the monitor.
- **Pass 2:** We draw that texture onto a 2D fullscreen quad through `post_fbo.fs`, allowing full-screen effects like **X-Ray mode**, **chromatic aberration on heavy hits**, and **low-health red vignettes**!

### Likely TA Questions & Simple Answers
- **Q: Why did you use `transpose(inverse(model))` on the normals in `phong_mk.vs`?**
  - **Answer:** If we scale an object non-uniformly (for example stretching a unit cube into a long forearm or flat bridge slab), multiplying the normal directly by `model` tilts the normal so it's no longer perpendicular to the surface. The inverse-transpose fixes that.
- **Q: How do you use two textures at once in `phong_mk.fs`?**
  - **Answer:** Using **Texture Units** (from Lab 05): we bind the diffuse texture to `GL_TEXTURE0` (`diffuseMap = 0`) and the specular map to `GL_TEXTURE1` (`specularMap = 1`).
- **Q: Why does `skybox.vs` set `gl_Position = pos.xyww`?**
  - **Answer:** OpenGL divides $(x, y, z)$ by $w$ during perspective division. Setting $z = w$ forces the final depth to $w/w = 1.0$ (the far plane), so with `glDepthFunc(GL_LEQUAL)` the skybox only draws on pixels where no 3D object was drawn in front of it!


---

## Step 3 — 3D *"The Pit"* Arena, Skybox & Dynamic Torch Lighting (Completed)

### Files Created / Updated
- `arena.py` (`PitArena` class) — Builds and draws the entire 3D Mortal Kombat stage using reusable primitive VAOs + matrix transformations.
- `main.py` — Updated with the **MK Stage Camera**, **Free-Fly 3D Camera (`C` key)**, **Shader Debug Switcher (`V` key)**, and **FBO Screen FX Preview (`F` key)**.

### Simple Explanation of Every Piece

#### 1. Instancing One VAO Many Times with Different Model Matrices (`arena.py`)
Just like Lab 06 (`transformations.py`), we do **not** create separate vertex buffers for every pillar, spike, or stone slab! Instead, we keep **only 4 reusable VAOs** (`cube`, `cylinder`, `cone`, `sphere`) in GPU memory and draw them dozens of times per frame by changing `uniform mat4 model = translate * rotate * scale`:
- **Bridge Deck (`y = 0.0`):** Scaled `cube` with `uvScale = (8.0, 2.0)` so `GL_REPEAT` tiles the flagstones cleanly across the 19.5-unit bridge without stretching.
- **Temple Columns & Archways:** `cylinder` shafts + `cube` pedestals/lintels positioned on the left and right so the center frames the giant full moon.
- **The Deadly Pit Below (`y = -8.0`):** Rows of metallic `cone` meshes with high shininess (`96.0`) and strong specular reflection (`2.2`) down in the misty chasm underneath the bridge.

#### 2. Multi-Light Dynamic Scene (`setup_lights` in `arena.py`)
Every frame, Python sends **5 active lights** (with room for 2 extra projectile lights during combat!) to `phong_mk.fs`:
1. **1 Directional Light (`dirLight`):** Parallel silver-blue rays coming from the giant moon (`direction = (0, -0.48, 0.88)`), casting a bright specular reflection strip across the wet stone floor.
2. **4 Point Lights (`pointLights[0..3]`):** Placed inside the 4 bronze fire braziers. Their intensity oscillates every frame using `sin(time * 9.5) + cos(time * 17.3)` so warm orange torchlight flickers naturally across the stone floor and gold pillar bands!

#### 3. Self-Glowing (Emissive) Flames & Rising Ember Particles
The fire cones and rising ember cubes shouldn't be shaded dark on their back sides—fire *emits* its own light! We set `emissiveColor = (1.0, 0.42, 0.06)` in `phong_mk.fs`, which adds pure glowing color after lighting calculations, while 32 ember particles drift upward using `(time * speed + phase) % 2.6`.

#### 4. Dual Camera System (`main.py`)
- **MK Stage Camera (Default):** Uses `glm.lookAt(cam_pos, target, up)` looking perpendicularly at the bridge (`z = +7.6` looking toward `z = -1.0`), ready to frame both fighters.
- **Free-Fly 3D Camera (`C` key):** Uses Euler angles (`yaw` and `pitch` from mouse movement, `WASD` + `Space`/`LeftCtrl` for 3D movement) from Lab 08 so the TA can fly off the bridge down into the spike pit and verify the entire stage is genuinely 3D!

### Likely TA Questions & Simple Answers
- **Q: How did you tile the brick texture along the long bridge without the bricks looking stretched?**
  - **Answer:** Our texture uses `GL_REPEAT` wrapping (Lab 05), and in `phong_mk.vs` we multiply `aTexCoord * uvScale` (`8.0 x 2.0`), so the stone texture repeats 8 times horizontally and 2 times across the depth of the bridge.
- **Q: What is the difference between your Directional Moonlight and your Brazier Point Lights?**
  - **Answer:** A **Directional Light** has only a *direction* (rays are parallel everywhere with no distance falloff, like the sun or moon). A **Point Light** has a 3D *position* in the world, so light direction changes per fragment (`lightPos - FragPos`) and brightness fades with distance using quadratic attenuation $\frac{1}{1 + k_l d + k_q d^2}$.
- **Q: How do the camera matrices work when switching between Stage Camera and Free-Fly Camera?**
  - **Answer:** Both cameras simply produce a $4 \times 4$ **View Matrix** via `glm.lookAt(position, target, up)` (transforming World Space → View Space), while `glm.perspective(45°, aspect, 0.1, 90.0)` produces the **Projection Matrix** (View Space → Clip Space with perspective foreshortening).


---

## Step 4 — Articulated 3D Ninjas, Keyframe Animations & 3D Hitboxes (Completed)

### Files Created / Updated
- `fighter.py` — `Fighter` class (Scorpion & Sub-Zero), hierarchical $4 \times 4$ joint matrix solver, keyframe martial-arts animations, internal 3D X-Ray skeleton, `Projectile` & `CombatFXSystem` particles, and `resolve_combat` hitbox/hurtbox engine.
- `main.py` — Playable combat loop with dynamic fighting camera, hit-stop, camera shake, X-Ray slow-motion, and live 3D wireframe hitbox toggle (`X` key).

### Simple Explanation of Every Piece

#### 1. Hierarchical $4 \times 4$ Matrix Transformations (`_update_joint_matrices` in `fighter.py`)
This is a direct 3D extension of **Lab 06 (Matrix Order `T * R * S`)**. Instead of moving every body part independently in world space, we build a **parent-child matrix tree**:
- `M_pelvis` (Root position + facing angle on the bridge)
  - `M_torso = M_pelvis * translate(...) * rotate(...)`
    - `M_head = M_torso * translate(...) * rotate(...)` (hood, mask, glowing eyes, flowing headband)
    - `M_upper_arm = M_torso * translate(shoulder) * rotate(shoulder_angle)`
      - `M_forearm = M_upper_arm * translate(elbow) * rotate(elbow_angle)`
        - `M_fist = M_forearm * translate(wrist)`
  - `M_thigh = M_pelvis * translate(hip) * rotate(hip_angle)`
    - `M_shin = M_thigh * translate(knee) * rotate(knee_angle)`
      - `M_boot = M_shin * translate(ankle)`

**Why this matters:** When the shoulder rotates during an Uppercut, the elbow, forearm bracer, and fist **automatically swing along with it** because each child multiplies its parent's $4 \times 4$ matrix on the left!

#### 2. Keyframe Animation & Smooth Interpolation (`_compute_pose`)
Every martial-arts move (`PUNCH`, `COMBO_PUNCH`, `KICK`, `UPPERCUT`, `SWEEP`, `SPECIAL`, `XRAY`) has three real fighting-game phases:
1. **Startup** — smooth cosine ease-in (`0.5 - 0.5 * cos(pi * t)`) winding up into the strike
2. **Active** — full extension where the 3D attack hitbox is live
3. **Recovery** — smooth ease-out returning to fighting guard

#### 3. Exact 3D Hitboxes Derived from Joint Matrices (`X` key!)
Because we already have `M_fist` and `M_boot`, we don't fake attack ranges—we compute the **exact 3D world position** of the striking fist or boot every frame via:
```python
fist_world_pos = glm.vec3(M_fist * glm.vec4(0.0, 0.0, 0.0, 1.0))
```
Pressing **`X`** draws the **green Hurtbox AABB** around each fighter and the **red Attack Hitbox** right on the moving fist or foot using `glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)`!
- Crouching shrinks the Hurtbox height (`1.82 -> 1.18`), so high punches and fireballs pass harmlessly over a ducking player!

#### 4. Light-Casting Projectiles, Alpha Blending & X-Ray Skeleton
- **Projectiles (`H` key):** Scorpion's Hellfire Orb and Sub-Zero's Freeze Blast each add a **real moving `PointLight`** to `phong_mk.fs`, illuminating the stone bridge floor beneath them as they fly!
- **Alpha Blending (`GL_BLEND`):** Used for Sub-Zero's **translucent cyan Ice Block** when an opponent is frozen (`alpha = 0.42`) and during **X-Ray Bone-Breaker (`T` key)** where the ninja body turns semi-transparent (`alpha = 0.28`) so the internal 3D **Skull, Spine, Ribcage, and Limb Bones** (drawn inside the exact same joint matrices!) glow brightly in slow motion.

### Likely TA Questions & Simple Answers
- **Q: How did you animate the characters without importing rigged Blender models?**
  - **Answer:** Using **Forward Kinematics with hierarchical $4 \times 4$ transformation matrices** (`PyGLM`). Each body joint (`pelvis -> torso -> upper_arm -> forearm -> fist`) multiplies its parent's matrix by a local translation to the pivot and a rotation for that joint's keyframe angle.
- **Q: Why does matrix multiplication order (`translate * rotate` vs. `rotate * translate`) matter on the limbs?**
  - **Answer:** Just like Lab 06 (`O` key), matrices apply right-to-left: we rotate around the joint pivot *first*, then translate to the parent's joint socket (`M_parent * T_socket * R_joint`). Reversing the order would make the arm orbit in a giant circle instead of pivoting at the shoulder!
- **Q: How does transparency work on Sub-Zero's Freeze Block and the X-Ray effect?**
  - **Answer:** We enable `glEnable(GL_BLEND)` with `glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)` so OpenGL blends the new fragment's RGB with the background pixel using `alpha`.


---

## Step 5 — Pure-NumPy Neural Network AI & Difficulty Modes (Completed)

### Files Created / Updated
- `ai_fighter.py` (`PolicyMLP` & `AIFighterController`) — Extracts a 12-float combat state vector, runs a 2-layer neural network forward pass in pure NumPy, tracks player habits, and converts the chosen action into fighter button inputs.
- `train_ai.py` — Trains the neural network via mini-batch Softmax Cross-Entropy backpropagation (~1.4 seconds on CPU), saves `easy_ai.npz`, `medium_ai.npz`, and `hard_ai.npz`, and benchmarks win rates in headless physics matches (`MEDIUM` beats `EASY` 92%, `HARD` beats `MEDIUM` 75%, `HARD` beats `EASY` 100%).
- `main.py` — Adds live mode keys (`1` Easy, `2` Medium, `3` Hard, `4` 2P Local PvP, `5` AI vs. AI Spectator, `N` Live Neural Telemetry).

### Simple Explanation of Every Piece

#### 1. Neural Network Architecture (`PolicyMLP` in `ai_fighter.py`)
To keep the game 100% dependency-free and running at 60 FPS, we built a **2-layer Multi-Layer Perceptron (MLP)** directly in **NumPy**:
$$\mathbf{h} = \text{ReLU}(\mathbf{s} W_1 + \mathbf{b}_1), \qquad \mathbf{z} = \mathbf{h} W_2 + \mathbf{b}_2, \qquad P(a_i) = \frac{e^{z_i / \tau}}{\sum_j e^{z_j / \tau}}$$
- **Inputs ($\mathbf{s} \in \mathbb{R}^{12}$):** Normalized distance, opponent jumping/crouching/blocking, opponent mid-attack vs. whiff-recovery, frozen/dizzy state, incoming projectile distance, available Special/X-Ray meter, own HP, and stage-corner proximity.
- **Hidden Layer ($32$ neurons with ReLU):** Learns combinations like *"opponent jumping AND close → anti-air Uppercut"* or *"opponent blocking high AND close → Low Sweep"*.
- **Outputs ($9$ Softmax probabilities):** `IDLE`, `ADVANCE`, `RETREAT`, `BLOCK`, `JUMP_IN`, `JAB_COMBO`, `KICK_SWEEP`, `UPPERCUT`, `SPECIAL`.

#### 2. How the 3 Difficulty Modes Work (3 Real Mechanisms!)
1. **Training Epoch Checkpoints (`.npz` weights):**
   - **Easy (`easy_ai.npz`):** Saved after **Epoch 2** (`52%` accuracy — still learning basic spacing).
   - **Medium (`medium_ai.npz`):** Saved after **Epoch 16** (`60%` accuracy — solid spacing and blocks).
   - **Hard (`hard_ai.npz`):** Saved after **Epoch 65** (`71%+` accuracy — punishes whiffs, anti-airs jumps, and uses X-Ray finishers).
2. **Softmax Temperature ($\tau$) & Reaction Delay:**
   - **Easy:** `260 ms` reaction window + high temperature ($\tau = 1.65$, more random/forgiving).
   - **Medium:** `130 ms` reaction window + balanced temperature ($\tau = 0.78$).
   - **Hard:** `45 ms` reflexes + sharp temperature ($\tau = 0.28$, consistently picks top moves).
3. **Live Player-Habit Adaptation (Medium & Hard):**
   - Tracks an exponential moving average of how often you **jump**, **spam projectiles**, or **hold standing block**, and dynamically boosts the counter-move logit (`UPPERCUT`, `JUMP_IN`, or `LOW SWEEP`)!

### Likely TA Questions & Simple Answers
- **Q: Is your AI just `if/else` statements, or is it an actual trained model?**
  - **Answer:** It is a **real trained 2-layer Neural Network** (`12 -> 32 -> 9`) trained from scratch in pure NumPy using mini-batch Softmax Cross-Entropy backpropagation in `train_ai.py`, with weights stored in `resources/ai_weights/*.npz`. You can even run `train_ai.py` live in 1.5 seconds to watch the loss drop and verify that Hard beats Medium and Easy in simulated matches!
- **Q: Does the AI cheat by reading your button presses directly, or does it play fairly?**
  - **Answer:** 100% fair! `AIFighterController` outputs the exact same command dictionary (`left`, `right`, `punch`, `kick`, `block`, etc.) as a human player, obeys the exact same startup/recovery frames and meter costs, and waits for its human-like reaction timer (`260 ms` / `130 ms` / `45 ms`) between decisions.
