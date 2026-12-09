"""glutils.py - OpenGL 3.3 Core rendering utilities, FBO pipelines, and 3D mesh builders for KombatGL.

Core components:
  - create_window(...)      : GLFW OpenGL 3.3 Core Profile context
  - Shader                  : GLSL compiler/linker + typed uniform helpers
  - load_texture(...)       : 2D mipmapped texture loader via Pillow
  - load_cubemap(...)       : 6-face GL_TEXTURE_CUBE_MAP loader (Skybox & IBL)
  - Mesh + 3D primitives    : Parametric anatomical limbs, armor, cloth, and architectural VAOs
  - Framebuffer / ShadowMap : Floating-point HDR + Depth-Stencil FBOs & 2048x2048 Depth Shadow FBO
  - Camera                  : Euler-angle 360-degree free-fly 3D inspection camera
"""
import ctypes
import math
import os

import glfw
import glm
import numpy as np
import OpenGL
OpenGL.ERROR_CHECKING = False
from OpenGL import GL
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RESOURCES = os.path.join(HERE, "resources")
SHADERS = os.path.join(HERE, "shaders")


# ===========================================================================
# 1. Window Creation (Lab 02 - OpenGL 3.3 Core Profile)
# ===========================================================================
def create_window(width=1280, height=720, title="KombatGL - The Pit (OpenGL 3.3)"):
    """Initialise GLFW and open a window with an OpenGL 3.3 Core context."""
    if not glfw.init():
        raise RuntimeError("Failed to initialise GLFW")

    # Optional headless testing hook
    hidden = os.environ.get("KOMBAT_HIDDEN", "") not in ("", "0")
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE if hidden else glfw.TRUE)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)

    window = glfw.create_window(width, height, title, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window")

    glfw.make_context_current(window)
    glfw.swap_interval(0 if hidden else 1)

    w, h = glfw.get_framebuffer_size(window)
    GL.glViewport(0, 0, w, h)
    return window


# ===========================================================================
# 2. Shader Compiler & Uniform Helper (Lab 04)
# ===========================================================================
class Shader:
    """Reads vertex + fragment GLSL files, compiles/links them, and sets uniforms."""

    def __init__(self, vertex_path, fragment_path):
        with open(vertex_path, "r", encoding="utf-8") as f:
            vertex_code = f.read()
        with open(fragment_path, "r", encoding="utf-8") as f:
            fragment_code = f.read()

        vertex = self._compile(vertex_code, GL.GL_VERTEX_SHADER, vertex_path)
        fragment = self._compile(fragment_code, GL.GL_FRAGMENT_SHADER, fragment_path)

        self.ID = GL.glCreateProgram()
        GL.glAttachShader(self.ID, vertex)
        GL.glAttachShader(self.ID, fragment)
        GL.glLinkProgram(self.ID)
        if not GL.glGetProgramiv(self.ID, GL.GL_LINK_STATUS):
            raise RuntimeError(
                "Shader link error:\n" + GL.glGetProgramInfoLog(self.ID).decode()
            )
        GL.glDeleteShader(vertex)
        GL.glDeleteShader(fragment)
        self._cache = {}

    @staticmethod
    def _compile(source, kind, name):
        shader = GL.glCreateShader(kind)
        GL.glShaderSource(shader, source)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            raise RuntimeError(
                f"Shader compile error in {name}:\n"
                + GL.glGetShaderInfoLog(shader).decode()
            )
        return shader

    def use(self):
        GL.glUseProgram(self.ID)

    def _loc(self, name):
        loc = self._cache.get(name)
        if loc is None:
            loc = GL.glGetUniformLocation(self.ID, name)
            self._cache[name] = loc
        return loc

    def set_bool(self, name, value):
        GL.glUniform1i(self._loc(name), int(value))

    def set_int(self, name, value):
        GL.glUniform1i(self._loc(name), int(value))

    def set_float(self, name, value):
        GL.glUniform1f(self._loc(name), float(value))

    def set_vec2(self, name, x, y=None):
        if y is None:
            x, y = x.x, x.y
        GL.glUniform2f(self._loc(name), float(x), float(y))

    def set_vec3(self, name, x, y=None, z=None):
        if y is None:
            if hasattr(x, "x"):
                x, y, z = x.x, x.y, x.z
            else:
                x, y, z = x[0], x[1], x[2]
        GL.glUniform3f(self._loc(name), float(x), float(y), float(z))

    def set_vec4(self, name, x, y, z, w):
        GL.glUniform4f(self._loc(name), float(x), float(y), float(z), float(w))

    def set_mat4(self, name, matrix):
        GL.glUniformMatrix4fv(
            self._loc(name), 1, GL.GL_FALSE, glm.value_ptr(matrix)
        )


def shader_path(filename):
    return os.path.join(SHADERS, filename)


def texture_path(filename):
    return os.path.join(RESOURCES, "textures", filename)


# ===========================================================================
# 3. 2D Textures & Cubemap Skybox Loader (Lab 05 + Skybox Bonus)
# ===========================================================================
def load_texture(path, flip=True, repeat=True):
    """Load an image into an OpenGL 2D texture with mipmaps."""
    image = Image.open(path)
    if flip:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if image.mode == "RGBA":
        fmt = GL.GL_RGBA
    else:
        image = image.convert("RGB")
        fmt = GL.GL_RGB
    data = np.array(image, dtype=np.uint8)

    tex = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
    wrap = GL.GL_REPEAT if repeat else GL.GL_CLAMP_TO_EDGE
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, wrap)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, wrap)
    GL.glTexParameteri(
        GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR
    )
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexImage2D(
        GL.GL_TEXTURE_2D, 0, fmt, image.width, image.height, 0,
        fmt, GL.GL_UNSIGNED_BYTE, data
    )
    GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
    # Enable up to 16x Anisotropic Filtering so receding floor stones stay razor-sharp
    try:
        max_aniso = GL.glGetFloatv(0x84FF)  # GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT
        if max_aniso and max_aniso > 1.0:
            GL.glTexParameterf(GL.GL_TEXTURE_2D, 0x84FE, min(float(max_aniso), 16.0))
    except Exception:
        pass
    return tex


def load_cubemap(face_paths):
    """Load 6 images (+X, -X, +Y, -Y, +Z, -Z) into a GL_TEXTURE_CUBE_MAP."""
    tex_id = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, tex_id)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)

    for i, path in enumerate(face_paths):
        img = Image.open(path).convert("RGB")
        data = np.array(img, dtype=np.uint8)
        GL.glTexImage2D(
            GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X + i,
            0, GL.GL_RGB, img.width, img.height, 0,
            GL.GL_RGB, GL.GL_UNSIGNED_BYTE, data,
        )

    GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
    GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
    GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, GL.GL_TEXTURE_WRAP_R, GL.GL_CLAMP_TO_EDGE)
    return tex_id


# ===========================================================================
# 4. 3D Mesh Wrapper & Procedural Primitives (Lab 03 / Lab 07)
#    Layout: location 0 = pos(3), location 1 = normal(3), location 2 = uv(2)
# ===========================================================================
class Mesh:
    """Stores a VAO + vertex/index count for one reusable 3D shape."""

    def __init__(self, vertices, indices=None):
        self.raw_vertices = np.asarray(vertices, dtype=np.float32).reshape(-1, 8)
        self.raw_indices = (
            np.asarray(indices, dtype=np.uint32).ravel()
            if indices is not None
            else np.arange(len(self.raw_vertices), dtype=np.uint32)
        )
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        self.ebo = None
        self.indexed = indices is not None
        self.count = len(indices) if self.indexed else (len(vertices) // 8)

        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(
            GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL.GL_STATIC_DRAW
        )
        if self.indexed:
            self.ebo = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
            GL.glBufferData(
                GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL.GL_STATIC_DRAW
            )

        stride = 8 * 4
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(3 * 4))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(2, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(6 * 4))
        GL.glEnableVertexAttribArray(2)
        GL.glBindVertexArray(0)

    def draw(self):
        GL.glBindVertexArray(self.vao)
        if self.indexed:
            GL.glDrawElements(GL.GL_TRIANGLES, self.count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
        else:
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, self.count)


def merge_transformed_meshes(mesh_transforms):
    """Merges a list of (Mesh, glm.mat4) into one single indexed VAO for fast batched rendering."""
    all_verts = []
    all_idxs = []
    v_offset = 0
    for mesh, m4 in mesh_transforms:
        v = mesh.raw_vertices
        # Convert column-major glm.mat4 to NumPy (4, 4)
        mat = np.array([[m4[c][r] for c in range(4)] for r in range(4)], dtype=np.float32)
        rot3 = mat[:3, :3]
        norm_mat = np.linalg.inv(rot3).T

        pos = v[:, :3] @ rot3.T + mat[:3, 3]
        nrm = v[:, 3:6] @ norm_mat.T
        nlen = np.maximum(1e-6, np.linalg.norm(nrm, axis=1, keepdims=True))
        nrm = nrm / nlen

        out_v = np.concatenate([pos, nrm, v[:, 6:8]], axis=1).astype(np.float32)
        all_verts.append(out_v)
        all_idxs.append(mesh.raw_indices + v_offset)
        v_offset += len(v)

    merged_v = np.concatenate(all_verts, axis=0).ravel()
    merged_i = np.concatenate(all_idxs, axis=0)
    return Mesh(merged_v, merged_i)


CUBE_VERTICES = np.array([
    # positions          # normals           # texcoords
    -0.5, -0.5, -0.5,    0.0,  0.0, -1.0,    0.0, 0.0,
     0.5, -0.5, -0.5,    0.0,  0.0, -1.0,    1.0, 0.0,
     0.5,  0.5, -0.5,    0.0,  0.0, -1.0,    1.0, 1.0,
     0.5,  0.5, -0.5,    0.0,  0.0, -1.0,    1.0, 1.0,
    -0.5,  0.5, -0.5,    0.0,  0.0, -1.0,    0.0, 1.0,
    -0.5, -0.5, -0.5,    0.0,  0.0, -1.0,    0.0, 0.0,

    -0.5, -0.5,  0.5,    0.0,  0.0,  1.0,    0.0, 0.0,
     0.5, -0.5,  0.5,    0.0,  0.0,  1.0,    1.0, 0.0,
     0.5,  0.5,  0.5,    0.0,  0.0,  1.0,    1.0, 1.0,
     0.5,  0.5,  0.5,    0.0,  0.0,  1.0,    1.0, 1.0,
    -0.5,  0.5,  0.5,    0.0,  0.0,  1.0,    0.0, 1.0,
    -0.5, -0.5,  0.5,    0.0,  0.0,  1.0,    0.0, 0.0,

    -0.5,  0.5,  0.5,   -1.0,  0.0,  0.0,    1.0, 1.0,
    -0.5,  0.5, -0.5,   -1.0,  0.0,  0.0,    0.0, 1.0,
    -0.5, -0.5, -0.5,   -1.0,  0.0,  0.0,    0.0, 0.0,
    -0.5, -0.5, -0.5,   -1.0,  0.0,  0.0,    0.0, 0.0,
    -0.5, -0.5,  0.5,   -1.0,  0.0,  0.0,    1.0, 0.0,
    -0.5,  0.5,  0.5,   -1.0,  0.0,  0.0,    1.0, 1.0,

     0.5,  0.5,  0.5,    1.0,  0.0,  0.0,    0.0, 1.0,
     0.5,  0.5, -0.5,    1.0,  0.0,  0.0,    1.0, 1.0,
     0.5, -0.5, -0.5,    1.0,  0.0,  0.0,    1.0, 0.0,
     0.5, -0.5, -0.5,    1.0,  0.0,  0.0,    1.0, 0.0,
     0.5, -0.5,  0.5,    1.0,  0.0,  0.0,    0.0, 0.0,
     0.5,  0.5,  0.5,    1.0,  0.0,  0.0,    0.0, 1.0,

    -0.5, -0.5, -0.5,    0.0, -1.0,  0.0,    0.0, 1.0,
     0.5, -0.5, -0.5,    0.0, -1.0,  0.0,    1.0, 1.0,
     0.5, -0.5,  0.5,    0.0, -1.0,  0.0,    1.0, 0.0,
     0.5, -0.5,  0.5,    0.0, -1.0,  0.0,    1.0, 0.0,
    -0.5, -0.5,  0.5,    0.0, -1.0,  0.0,    0.0, 0.0,
    -0.5, -0.5, -0.5,    0.0, -1.0,  0.0,    0.0, 1.0,

    -0.5,  0.5, -0.5,    0.0,  1.0,  0.0,    0.0, 1.0,
     0.5,  0.5, -0.5,    0.0,  1.0,  0.0,    1.0, 1.0,
     0.5,  0.5,  0.5,    0.0,  1.0,  0.0,    1.0, 0.0,
     0.5,  0.5,  0.5,    0.0,  1.0,  0.0,    1.0, 0.0,
    -0.5,  0.5,  0.5,    0.0,  1.0,  0.0,    0.0, 0.0,
    -0.5,  0.5, -0.5,    0.0,  1.0,  0.0,    0.0, 1.0,
], dtype=np.float32)


def make_cube_mesh():
    return Mesh(CUBE_VERTICES)


def make_cylinder_mesh(segments=20):
    """Unit cylinder centered at origin (radius=0.5, y in [-0.5, 0.5])."""
    verts = []
    idxs = []
    # Side wall
    for i in range(segments + 1):
        u = i / segments
        ang = u * 2.0 * math.pi
        nx, nz = math.cos(ang), math.sin(ang)
        verts.extend([0.5 * nx, -0.5, 0.5 * nz, nx, 0.0, nz, u, 0.0])
        verts.extend([0.5 * nx,  0.5, 0.5 * nz, nx, 0.0, nz, u, 1.0])
    for i in range(segments):
        b = i * 2
        idxs.extend([b, b + 1, b + 3, b, b + 3, b + 2])

    # Top and bottom caps
    for y, ny in ((0.5, 1.0), (-0.5, -1.0)):
        center_idx = len(verts) // 8
        verts.extend([0.0, y, 0.0, 0.0, ny, 0.0, 0.5, 0.5])
        for i in range(segments + 1):
            ang = (i / segments) * 2.0 * math.pi
            cx, cz = 0.5 * math.cos(ang), 0.5 * math.sin(ang)
            verts.extend([cx, y, cz, 0.0, ny, 0.0, 0.5 + cx, 0.5 + cz])
        for i in range(segments):
            if ny > 0:
                idxs.extend([center_idx, center_idx + i + 2, center_idx + i + 1])
            else:
                idxs.extend([center_idx, center_idx + i + 1, center_idx + i + 2])

    return Mesh(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32))


def make_sphere_mesh(rings=16, sectors=24):
    """Unit sphere centered at origin (radius=0.5)."""
    verts = []
    idxs = []
    for r in range(rings + 1):
        v = r / rings
        phi = v * math.pi
        for s in range(sectors + 1):
            u = s / sectors
            theta = u * 2.0 * math.pi
            nx = math.sin(phi) * math.cos(theta)
            ny = math.cos(phi)
            nz = math.sin(phi) * math.sin(theta)
            verts.extend([0.5 * nx, 0.5 * ny, 0.5 * nz, nx, ny, nz, u, 1.0 - v])

    stride = sectors + 1
    for r in range(rings):
        for s in range(sectors):
            a = r * stride + s
            b = (r + 1) * stride + s
            idxs.extend([a, b, b + 1, a, b + 1, a + 1])

    return Mesh(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32))


def make_lathe_mesh(profile, sectors=28):
    """Smooth surface-of-revolution mesh around Y-axis with analytical normals.

    `profile`: list of (y, rx, rz) tuples ordered from bottom (y=-0.5) to top (y=+0.5).
      - rx controls forward/back half-depth (X), rz controls left/right half-width (Z).
    """
    n_rings = len(profile)
    verts = []
    idxs = []

    # Finite-difference slopes drx/dy, drz/dy for exact smooth normals
    slopes = []
    for i in range(n_rings):
        i0 = max(0, i - 1)
        i1 = min(n_rings - 1, i + 1)
        dy = max(1e-5, profile[i1][0] - profile[i0][0])
        drx = (profile[i1][1] - profile[i0][1]) / dy
        drz = (profile[i1][2] - profile[i0][2]) / dy
        slopes.append((drx, drz))

    for i, (y, rx, rz) in enumerate(profile):
        v = (y + 0.5)
        drx, drz = slopes[i]
        for s in range(sectors + 1):
            u = s / sectors
            th = u * 2.0 * math.pi
            ct, st = math.cos(th), math.sin(th)
            px, pz = rx * ct, rz * st

            # Ty = (drx*ct, 1, drz*st), Tth = (-rx*st, 0, rz*ct) -> N = Ty x Tth
            nx = rz * ct
            ny = -(drx * rz * ct * ct + drz * rx * st * st)
            nz = rx * st
            nlen = max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
            verts.extend([px, y, pz, nx / nlen, ny / nlen, nz / nlen, u, v])

    stride = sectors + 1
    for i in range(n_rings - 1):
        for s in range(sectors):
            a = i * stride + s
            b = (i + 1) * stride + s
            idxs.extend([a, b, b + 1, a, b + 1, a + 1])

    # Top and bottom end caps
    for end_idx, ny in ((n_rings - 1, 1.0), (0, -1.0)):
        y, rx, rz = profile[end_idx]
        if rx < 1e-4 and rz < 1e-4:
            continue
        c_idx = len(verts) // 8
        verts.extend([0.0, y, 0.0, 0.0, ny, 0.0, 0.5, 0.5])
        for s in range(sectors + 1):
            th = (s / sectors) * 2.0 * math.pi
            cx, cz = rx * math.cos(th), rz * math.sin(th)
            verts.extend([cx, y, cz, 0.0, ny, 0.0, 0.5 + cx, 0.5 + cz])
        for s in range(sectors):
            if ny > 0:
                idxs.extend([c_idx, c_idx + s + 2, c_idx + s + 1])
            else:
                idxs.extend([c_idx, c_idx + s + 1, c_idx + s + 2])

    return Mesh(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32))


def make_torso_mesh(sectors=28):
    """Athletic V-tapered martial-arts torso (unit bounds y in [-0.5, 0.5])."""
    profile = [
        (-0.50, 0.36, 0.38),  # Lower waist / obliques
        (-0.34, 0.37, 0.39),  # Taut midriff / abs
        (-0.14, 0.41, 0.43),  # Lower ribcage
        ( 0.08, 0.47, 0.48),  # Latissimus swell
        ( 0.28, 0.50, 0.52),  # Full pectoral chest & broad lats
        ( 0.42, 0.45, 0.50),  # Upper chest / clavicles
        ( 0.50, 0.32, 0.36),  # Trapezius / base of neck
    ]
    return make_lathe_mesh(profile, sectors=sectors)


def make_cranium_mesh(sectors=28):
    """Anatomical human head/hood contour (tapered jaw/chin -> cheekbones -> dome)."""
    profile = [
        (-0.50, 0.22, 0.18),  # Chin / base of jaw
        (-0.36, 0.38, 0.33),  # Jawline / mandible
        (-0.16, 0.47, 0.43),  # Cheekbones / mid-face
        ( 0.04, 0.50, 0.47),  # Brow ridge / temples
        ( 0.24, 0.49, 0.46),  # Forehead / parietal skull
        ( 0.40, 0.40, 0.38),  # Upper cranium
        ( 0.50, 0.16, 0.15),  # Crown
    ]
    return make_lathe_mesh(profile, sectors=sectors)


def make_limb_mesh(kind="bicep", sectors=24):
    """Sculpted muscular limb segment: y=+0.5 is proximal joint, y=-0.5 is distal joint."""
    if kind == "bicep":
        profile = [
            (-0.50, 0.35, 0.34),  # Elbow tendon (distal)
            (-0.28, 0.44, 0.41),  # Lower bicep/tricep
            (-0.02, 0.52, 0.47),  # Peak bicep belly + tricep horseshoe
            ( 0.25, 0.50, 0.48),  # Upper bicep / deltoid tie-in
            ( 0.50, 0.44, 0.44),  # Shoulder insertion (proximal)
        ]
    elif kind == "forearm":
        profile = [
            (-0.50, 0.31, 0.34),  # Wrist (distal)
            (-0.22, 0.36, 0.38),  # Mid forearm shaft
            ( 0.12, 0.48, 0.46),  # Brachioradialis muscle swell
            ( 0.36, 0.49, 0.47),  # Upper forearm flexors
            ( 0.50, 0.41, 0.41),  # Elbow hinge (proximal)
        ]
    elif kind == "thigh":
        profile = [
            (-0.50, 0.36, 0.36),  # Knee insertion (distal)
            (-0.24, 0.44, 0.43),  # Vastus medialis / lower quad teardrop
            ( 0.06, 0.51, 0.49),  # Mid quadriceps & hamstring sweep
            ( 0.32, 0.52, 0.51),  # Upper thigh / glute tie-in
            ( 0.50, 0.46, 0.47),  # Hip socket (proximal)
        ]
    else:  # "calf"
        profile = [
            (-0.50, 0.29, 0.29),  # Ankle / Achilles tendon (distal)
            (-0.22, 0.35, 0.34),  # Lower shin
            ( 0.10, 0.49, 0.46),  # Gastrocnemius calf muscle peak
            ( 0.34, 0.47, 0.45),  # Upper shin / tibial plateau
            ( 0.50, 0.40, 0.40),  # Knee joint (proximal)
        ]
    return make_lathe_mesh(profile, sectors=sectors)


def make_bevel_box_mesh(bevel=0.14, subdiv=6):
    """Chamfered/rounded unit box [-0.5, 0.5]^3 that catches crisp specular edge highlights."""
    b = max(0.02, min(0.45, bevel))
    h = 0.5 - b
    verts = []
    idxs = []

    # 6 cube faces: (normal_axis, sign, u_axis, v_axis, flip_winding)
    faces = [
        (2,  1.0, 0, 1, False),  # +Z
        (2, -1.0, 0, 1, True),   # -Z
        (0,  1.0, 2, 1, True),   # +X
        (0, -1.0, 2, 1, False),  # -X
        (1,  1.0, 0, 2, True),   # +Y
        (1, -1.0, 0, 2, False),  # -Y
    ]
    stride = subdiv + 1
    for ax_n, sgn, ax_u, ax_v, flip in faces:
        base = len(verts) // 8
        for iv in range(stride):
            tv = iv / subdiv
            cv = -0.5 + tv
            for iu in range(stride):
                tu = iu / subdiv
                cu = -0.5 + tu
                p = [0.0, 0.0, 0.0]
                p[ax_n] = 0.5 * sgn
                p[ax_u] = cu
                p[ax_v] = cv

                c = [max(-h, min(h, p[k])) for k in range(3)]
                dx, dy, dz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
                dl = max(1e-6, math.sqrt(dx * dx + dy * dy + dz * dz))
                nx, ny, nz = dx / dl, dy / dl, dz / dl
                vx, vy, vz = c[0] + b * nx, c[1] + b * ny, c[2] + b * nz
                verts.extend([vx, vy, vz, nx, ny, nz, tu, tv])

        for iv in range(subdiv):
            for iu in range(subdiv):
                a = base + iv * stride + iu
                d = base + (iv + 1) * stride + iu
                if flip:
                    idxs.extend([a, d, d + 1, a, d + 1, a + 1])
                else:
                    idxs.extend([a, a + 1, d + 1, a, d + 1, d])

    return Mesh(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32))


def make_curved_plate_mesh(arc_deg=136.0, thickness=0.10, top_taper=0.90, bot_taper=0.76, crown=0.06, seg_u=16, seg_v=8):
    """Curved 3D armor shell centered on +X (wraps around face/shoulders/forearms/shins)."""
    half_arc = math.radians(arc_deg * 0.5)
    r_out = 0.5
    r_in = max(0.15, r_out - thickness)
    verts = []
    idxs = []

    def sample(iu, iv, radius):
        u = iu / seg_u
        v = iv / seg_v
        y = -0.5 + v
        taper = bot_taper * (1.0 - v) + top_taper * v + crown * math.sin(v * math.pi)
        ang = (u - 0.5) * 2.0 * half_arc * taper
        ca, sa = math.cos(ang), math.sin(ang)
        return radius * ca, y, radius * sa, ca, 0.0, sa, u, v

    stride = seg_u + 1
    # Outer shell (+normal)
    b_out = len(verts) // 8
    for iv in range(seg_v + 1):
        for iu in range(stride):
            px, py, pz, nx, ny, nz, u, v = sample(iu, iv, r_out)
            verts.extend([px, py, pz, nx, ny, nz, u, v])
    for iv in range(seg_v):
        for iu in range(seg_u):
            a = b_out + iv * stride + iu
            d = b_out + (iv + 1) * stride + iu
            idxs.extend([a, d, d + 1, a, d + 1, a + 1])

    # Inner shell (-normal)
    b_in = len(verts) // 8
    for iv in range(seg_v + 1):
        for iu in range(stride):
            px, py, pz, nx, ny, nz, u, v = sample(iu, iv, r_in)
            verts.extend([px, py, pz, -nx, -ny, -nz, u, v])
    for iv in range(seg_v):
        for iu in range(seg_u):
            a = b_in + iv * stride + iu
            d = b_in + (iv + 1) * stride + iu
            idxs.extend([a, a + 1, d + 1, a, d + 1, d])

    # Top and bottom rim strips
    for iv, ny_rim, flip in ((seg_v, 1.0, False), (0, -1.0, True)):
        b_rim = len(verts) // 8
        for iu in range(stride):
            ox, oy, oz, _, _, _, u, _ = sample(iu, iv, r_out)
            ix, iy, iz, _, _, _, _, _ = sample(iu, iv, r_in)
            verts.extend([ox, oy, oz, 0.0, ny_rim, 0.0, u, 1.0])
            verts.extend([ix, iy, iz, 0.0, ny_rim, 0.0, u, 0.0])
        for iu in range(seg_u):
            k = b_rim + iu * 2
            if flip:
                idxs.extend([k, k + 2, k + 3, k, k + 3, k + 1])
            else:
                idxs.extend([k, k + 1, k + 3, k, k + 3, k + 2])

    return Mesh(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32))


def make_cone_mesh(segments=16):
    """Unit cone/spike (radius=0.5 at y=-0.5, sharp tip at y=+0.5) for Pit spikes!"""
    verts = []
    idxs = []
    slope = 0.5
    inv_len = 1.0 / math.sqrt(1.0 + slope * slope)
    for i in range(segments):
        a0 = (i / segments) * 2.0 * math.pi
        a1 = ((i + 1) / segments) * 2.0 * math.pi
        am = 0.5 * (a0 + a1)
        nx, ny, nz = math.cos(am) * inv_len, slope * inv_len, math.sin(am) * inv_len
        base = len(verts) // 8
        verts.extend([0.0, 0.5, 0.0, nx, ny, nz, 0.5, 1.0])
        verts.extend([0.5 * math.cos(a1), -0.5, 0.5 * math.sin(a1), nx, ny, nz, 1.0, 0.0])
        verts.extend([0.5 * math.cos(a0), -0.5, 0.5 * math.sin(a0), nx, ny, nz, 0.0, 0.0])
        idxs.extend([base, base + 1, base + 2])
    return Mesh(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32))


def make_ring_mesh(inner_r=0.0, outer_r=0.5, segments=32):
    """Flat XZ disc (inner_r=0) or annulus shockwave ring (inner_r>0) with radial UVs."""
    verts = []
    idxs = []
    if inner_r <= 1e-4:
        verts.extend([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0])
        for i in range(segments + 1):
            ang = (i / segments) * 2.0 * math.pi
            cx, cz = outer_r * math.cos(ang), outer_r * math.sin(ang)
            verts.extend([cx, 0.0, cz, 0.0, 1.0, 0.0, i / segments, 1.0])
        for i in range(segments):
            idxs.extend([0, i + 2, i + 1])
    else:
        for i in range(segments + 1):
            u = i / segments
            ang = u * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            verts.extend([inner_r * ca, 0.0, inner_r * sa, 0.0, 1.0, 0.0, u, 0.0])
            verts.extend([outer_r * ca, 0.0, outer_r * sa, 0.0, 1.0, 0.0, u, 1.0])
        for i in range(segments):
            b = i * 2
            idxs.extend([b, b + 2, b + 3, b, b + 3, b + 1])
    return Mesh(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32))


def make_splatter_mesh(segments=28):
    """Organic multi-lobed irregular splatter shape on XZ plane for realistic floor blood/scorch decals."""
    verts = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0]
    idxs = []
    for i in range(segments + 1):
        ang = (i / segments) * 2.0 * math.pi
        r = 0.5 * (
            0.74
            + 0.16 * math.sin(ang * 5.0 + 0.6)
            + 0.10 * math.cos(ang * 9.0 - 1.1)
            + 0.06 * math.sin(ang * 13.0)
        )
        verts.extend([r * math.cos(ang), 0.0, r * math.sin(ang), 0.0, 1.0, 0.0, i / segments, 1.0])
    for i in range(segments):
        idxs.extend([0, i + 2, i + 1])
    return Mesh(np.array(verts, dtype=np.float32), np.array(idxs, dtype=np.uint32))


def make_skybox_vao():
    """36-vertex unit cube VAO (positions only) for GL_TEXTURE_CUBE_MAP skybox."""
    sky_verts = CUBE_VERTICES.reshape(-1, 8)[:, :3].astype(np.float32).ravel() * 2.0
    vao = GL.glGenVertexArrays(1)
    vbo = GL.glGenBuffers(1)
    GL.glBindVertexArray(vao)
    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
    GL.glBufferData(GL.GL_ARRAY_BUFFER, sky_verts.nbytes, sky_verts, GL.GL_STATIC_DRAW)
    GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 3 * 4, ctypes.c_void_p(0))
    GL.glEnableVertexAttribArray(0)
    GL.glBindVertexArray(0)
    return vao


# ===========================================================================
# 5. Off-Screen Framebuffer Object (FBO) for X-Ray / Vignette Post-Processing
# ===========================================================================
class Framebuffer:
    """Off-screen color texture + depth/stencil renderbuffer + fullscreen quad."""

    def __init__(self, width, height):
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.fbo = None
        self.color_tex = None
        self.depth_tex = None
        self._build_quad()
        self._allocate(self.width, self.height)

    def _build_quad(self):
        quad = np.array([
            # pos        # uv
            -1.0,  1.0,  0.0, 1.0,
            -1.0, -1.0,  0.0, 0.0,
             1.0, -1.0,  1.0, 0.0,
            -1.0,  1.0,  0.0, 1.0,
             1.0, -1.0,  1.0, 0.0,
             1.0,  1.0,  1.0, 1.0,
        ], dtype=np.float32)
        self.quad_vao = GL.glGenVertexArrays(1)
        self.quad_vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.quad_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.quad_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, quad.nbytes, quad, GL.GL_STATIC_DRAW)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 4 * 4, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, GL.GL_FALSE, 4 * 4, ctypes.c_void_p(2 * 4))
        GL.glEnableVertexAttribArray(1)
        GL.glBindVertexArray(0)

    def _allocate(self, width, height):
        if self.fbo is not None:
            GL.glDeleteFramebuffers(1, [self.fbo])
            GL.glDeleteTextures(2, [self.color_tex, self.depth_tex])

        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)

        self.color_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.color_tex)
        # 16-bit floating-point HDR color attachment preserves >1.0 emissive radiance for Bloom & ACES!
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, self.width, self.height, 0,
            GL.GL_RGBA, GL.GL_FLOAT, None
        )
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glFramebufferTexture2D(
            GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.color_tex, 0
        )

        # Sampleable 24-bit Depth + 8-bit Stencil Texture enables both Stencil Reflections AND Bokeh DoF!
        self.depth_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.depth_tex)
        GL.glTexImage2D.wrappedOperation(
            GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH24_STENCIL8, self.width, self.height, 0,
            GL.GL_DEPTH_STENCIL, GL.GL_UNSIGNED_INT_24_8, ctypes.c_void_p(0)
        )
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glFramebufferTexture2D(
            GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_TEXTURE_2D, self.depth_tex, 0
        )

        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Framebuffer is not complete!")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    def resize(self, width, height):
        if int(width) != self.width or int(height) != self.height:
            if width > 0 and height > 0:
                self._allocate(width, height)

    def bind(self):
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, self.width, self.height)

    def unbind_and_draw(self, post_shader):
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glViewport(0, 0, self.width, self.height)
        GL.glDisable(GL.GL_DEPTH_TEST)
        post_shader.use()
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.color_tex)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.depth_tex)
        GL.glBindVertexArray(self.quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glEnable(GL.GL_DEPTH_TEST)


class ShadowMapFBO:
    """2048x2048 Hardware Depth-Only FBO for Real-Time Directional PCF Soft Shadow Mapping!"""

    def __init__(self, size: int = 2048):
        self.size = int(size)
        self.fbo = GL.glGenFramebuffers(1)
        self.depth_map = GL.glGenTextures(1)

        GL.glBindTexture(GL.GL_TEXTURE_2D, self.depth_map)
        GL.glTexImage2D.wrappedOperation(
            GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT24, self.size, self.size, 0,
            GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, ctypes.c_void_p(0)
        )
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_BORDER)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_BORDER)
        border = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        GL.glTexParameterfv(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_BORDER_COLOR, border)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glFramebufferTexture2D(
            GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self.depth_map, 0
        )
        GL.glDrawBuffer(GL.GL_NONE)
        GL.glReadBuffer(GL.GL_NONE)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("ShadowMapFBO is not complete!")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    def bind_for_writing(self):
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, self.size, self.size)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)

    def bind_texture(self, unit: int = 3):
        GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.depth_map)


# ===========================================================================
# 6. Euler-Angle Free-Fly Camera (360° 3D Arena & Photo-Mode Inspection)
# ===========================================================================
class Camera:
    def __init__(self, position=glm.vec3(0.0, 2.6, 8.5), yaw=-90.0, pitch=-8.0):
        self.position = glm.vec3(position)
        self.world_up = glm.vec3(0.0, 1.0, 0.0)
        self.yaw = yaw
        self.pitch = pitch
        self.movement_speed = 6.0
        self.mouse_sensitivity = 0.12
        self.zoom = 45.0
        self.front = glm.vec3(0.0, 0.0, -1.0)
        self.right = glm.vec3(1.0, 0.0, 0.0)
        self.up = glm.vec3(0.0, 1.0, 0.0)
        self.update_vectors()

    def get_view_matrix(self):
        return glm.lookAt(self.position, self.position + self.front, self.up)

    def update_vectors(self):
        front = glm.vec3(
            math.cos(math.radians(self.yaw)) * math.cos(math.radians(self.pitch)),
            math.sin(math.radians(self.pitch)),
            math.sin(math.radians(self.yaw)) * math.cos(math.radians(self.pitch)),
        )
        self.front = glm.normalize(front)
        self.right = glm.normalize(glm.cross(self.front, self.world_up))
        self.up = glm.normalize(glm.cross(self.right, self.front))

    def process_mouse(self, dx, dy):
        self.yaw += dx * self.mouse_sensitivity
        self.pitch = max(-85.0, min(85.0, self.pitch + dy * self.mouse_sensitivity))
        self.update_vectors()
