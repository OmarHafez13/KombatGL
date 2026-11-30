"""glutils.py - OpenGL 3.3 Core utilities for KombatGL (built on CS352 glutils.py).

Extends the course helper module with:
  - create_window(...)      : GLFW OpenGL 3.3 Core context (Lab 02)
  - Shader                  : GLSL compiler/linker + uniform helpers (Lab 04)
  - load_texture(...)       : 2D texture + mipmaps via Pillow (Lab 05)
  - load_cubemap(...)       : 6-face GL_TEXTURE_CUBE_MAP loader (Skybox)
  - Mesh + 3D primitives    : Cube, Cylinder, Sphere, Cone/Spike VAOs (Lab 03/07)
  - Framebuffer             : Off-screen FBO + fullscreen quad for X-Ray/Vignette FX
  - Camera                  : Euler-angle free-fly camera for TA 3D inspection (Lab 08)
"""
import ctypes
import math
import os

import glfw
import glm
import numpy as np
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
        self.rbo = None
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
            GL.glDeleteTextures(1, [self.color_tex])
            GL.glDeleteRenderbuffers(1, [self.rbo])

        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)

        self.color_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.color_tex)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_RGB, self.width, self.height, 0,
            GL.GL_RGB, GL.GL_UNSIGNED_BYTE, None
        )
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glFramebufferTexture2D(
            GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.color_tex, 0
        )

        self.rbo = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.rbo)
        GL.glRenderbufferStorage(
            GL.GL_RENDERBUFFER, GL.GL_DEPTH24_STENCIL8, self.width, self.height
        )
        GL.glFramebufferRenderbuffer(
            GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, self.rbo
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
        GL.glBindVertexArray(self.quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glEnable(GL.GL_DEPTH_TEST)


# ===========================================================================
# 6. Euler-Angle Free-Fly Camera (Lab 08 - for TA 360° Arena Inspection)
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
