"""make_resources.py - High-Detail Procedural Mortal Kombat PBR-Style Textures, Normal Maps & Skybox.

Generates into resources/textures/ using multi-octave fBm noise & seamless Sobel height-to-normal maps:
  1. pit_stone_diffuse / specular / normal.png   (1024px weathered temple flagstones, wet puddles & bronze frieze)
  2. pillar_diffuse / specular / normal.png      (512px veined obsidian-marble columns & carved gold bands)
  3. ninja_armor_diffuse / specular / normal.png (512px puffed diamond-quilted Kevlar/silk, stitches & rivets)
  4. ninja_cloth_diffuse / specular / normal.png (512px woven shinobi twill & sculpted cloth folds)
  5. ninja_skin_diffuse / specular.png           (512px realistic human skin micro-pores & muscle contour)
  6. reptile_skin_diffuse / specular / normal.png(512px 3D domed hexagonal Zaterran reptile scales)
  7. dark_metal_diffuse / specular.png           (512px forged brushed steel / gunmetal)
  8. sky_px/nx/py/ny/pz/nz.png                   (1024px volumetric moonlit fBm night clouds, craters & Pit mist)
"""
import math
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(HERE, "resources", "textures")


def _save_rgb(arr, filename):
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    img.save(os.path.join(TEX_DIR, filename))


def _fbm(size: int, rng, octaves=(8, 16, 32, 64, 128, 256), persistence=0.55) -> np.ndarray:
    """Fast tileable multi-octave Fractal Brownian Motion noise in [-1, +1]."""
    total = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    for freq in octaves:
        if freq > size:
            break
        # Pad with wrapped border before bicubic upsampling so tiling is seamless
        grid = rng.uniform(-1.0, 1.0, (freq, freq)).astype(np.float32)
        pad = np.pad(grid, 2, mode="wrap")
        im = Image.fromarray(((pad * 0.5 + 0.5) * 255.0).astype(np.uint8), mode="L")
        up_sz = int(round(size * (freq + 4) / freq))
        up = np.asarray(im.resize((up_sz, up_sz), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0
        margin = (up_sz - size) // 2
        layer = up[margin:margin + size, margin:margin + size]
        total += amp * layer
        amp_sum += amp
        amp *= persistence
    return total / max(amp_sum, 1e-5)


def _save_normal_map(height: np.ndarray, strength: float, filename: str):
    """Converts a tileable heightfield into an OpenGL RGB tangent-space normal map."""
    h = height.astype(np.float32)
    dh_dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    dh_dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5

    nx = -dh_dx * strength
    ny = dh_dy * strength
    nz = np.ones_like(h)
    inv_len = 1.0 / np.maximum(1e-6, np.sqrt(nx * nx + ny * ny + nz * nz))
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    rgb = np.stack([(nx * 0.5 + 0.5) * 255.0, (ny * 0.5 + 0.5) * 255.0, (nz * 0.5 + 0.5) * 255.0], axis=-1)
    _save_rgb(rgb, filename)


def make_pit_stone(rng):
    """1024px weathered temple stone flagstones with chipped edges, wet puddles, bronze frieze & normal map."""
    s = 1024
    y, x = np.mgrid[0:s, 0:s]

    macro_noise = _fbm(s, rng, octaves=(6, 12, 24, 48, 96, 192, 384), persistence=0.58)
    micro_grain = _fbm(s, rng, octaves=(64, 128, 256, 512), persistence=0.65)

    # Staggered temple flagstone masonry (4 rows x 2 wide slabs with beveled edges)
    row_h = s // 4
    brick_w = s // 2
    row_idx = y // row_h
    col_shift = (row_idx % 2) * (brick_w // 2)
    x_sh = (x + col_shift) % s
    col_idx = x_sh // brick_w

    # Per-stone subtle brightness/hue variation so slabs look hand-quarried
    slab_seed = np.sin(row_idx * 12.9898 + col_idx * 78.233) * 43758.5453
    slab_var = (slab_seed - np.floor(slab_seed)) * 18.0 - 9.0

    # Distance to nearest mortar joint for smooth chiseled stone bevels
    dy_edge = np.minimum(y % row_h, row_h - (y % row_h)).astype(np.float32)
    dx_edge = np.minimum(x_sh % brick_w, brick_w - (x_sh % brick_w)).astype(np.float32)
    # Add organic stone chipping along edges
    edge_chip = 4.5 * macro_noise
    d_joint = np.minimum(dy_edge, dx_edge) + edge_chip
    bevel = np.clip((d_joint - 5.0) / 14.0, 0.0, 1.0)
    mortar = d_joint < 5.5

    # Fine diagonal stress cracks in select stone blocks
    crack_wave = np.abs(np.sin(x * 0.018 + y * 0.011 + 2.6 * macro_noise))
    cracks = (crack_wave < 0.022) & (macro_noise > 0.12) & (~mortar)

    base = 70.0 + slab_var + 22.0 * macro_noise + 10.0 * micro_grain
    base *= (0.42 + 0.58 * (bevel ** 0.55))
    base[cracks] *= 0.48

    # Wet rain/mist puddles pooling in lower stone depressions
    puddle_mask = np.clip((0.18 - macro_noise - 0.15 * bevel) * 3.2, 0.0, 1.0) * (~mortar)

    # Moss & damp lichen in mortar crevices
    moss = np.clip((macro_noise + 0.25) * 1.4, 0.0, 1.0) * (1.0 - bevel)

    r = base * (0.91 - 0.12 * puddle_mask) * (1.0 - 0.25 * moss) + 12.0 * moss
    g = base * (0.94 - 0.10 * puddle_mask) * (1.0 - 0.05 * moss) + 26.0 * moss
    b = base * (1.06 - 0.06 * puddle_mask) * (1.0 - 0.30 * moss) + 10.0 * moss

    # Ornate carved bronze-gold temple border frieze along bridge edges
    trim = (y < 52) | (y > s - 52)
    frieze_pattern = np.sin(x * (2.0 * math.pi / 64.0)) * np.cos(y * (2.0 * math.pi / 26.0))
    frieze_relief = np.clip(frieze_pattern * 1.8, -1.0, 1.0)
    bronze = 142.0 + 28.0 * frieze_relief + 12.0 * micro_grain
    r[trim] = bronze[trim] * 1.12
    g[trim] = bronze[trim] * 0.82
    b[trim] = bronze[trim] * 0.40

    _save_rgb(np.stack([r, g, b], axis=-1), "pit_stone_diffuse.png")

    # Specular map: wet puddles & polished bronze trim gleam vividly under torches & moonlight
    spec = 42.0 + 35.0 * (0.5 + 0.5 * micro_grain) + 165.0 * puddle_mask
    spec[mortar] = 10.0
    spec[cracks] = 12.0
    spec[trim] = 215.0 + 30.0 * frieze_relief[trim]
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "pit_stone_specular.png")

    # Heightfield for normal map (stone bevels + cracks + carved bronze relief; puddles flatten height!)
    height = (bevel * 1.35 + 0.28 * macro_noise + 0.12 * micro_grain) * (1.0 - 0.75 * puddle_mask)
    height[cracks] -= 0.45
    height[trim] = 1.65 + 0.35 * frieze_relief[trim]
    _save_normal_map(height, strength=3.4, filename="pit_stone_normal.png")


def make_pillar_stone(rng):
    """512px veined dark marble temple columns with carved flutes & embossed gold rings."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    veins = _fbm(s, rng, octaves=(8, 16, 32, 64, 128), persistence=0.6)
    marble_vein = np.abs(np.sin(y * 0.025 + x * 0.015 + 3.8 * veins)) ** 0.35
    flutes = 0.5 + 0.5 * np.cos((x / s) * 2.0 * math.pi * 10.0)
    grain = _fbm(s, rng, octaves=(64, 128, 256), persistence=0.6)

    shade = 38.0 + 36.0 * (flutes ** 0.75) + 22.0 * marble_vein + 8.0 * grain
    band = ((y > 44) & (y < 82)) | ((y > s - 82) & (y < s - 44))
    rune_groove = band & (np.abs(np.sin(x * (2.0 * math.pi / 32.0)) * np.sin(y * 0.22)) > 0.68)

    r = shade * 0.94
    g = shade * 0.92
    b = shade * 1.05
    r[band] = 172.0 + 18.0 * grain[band]
    g[band] = 128.0 + 14.0 * grain[band]
    b[band] = 56.0 + 8.0 * grain[band]
    r[rune_groove] *= 0.45
    g[rune_groove] *= 0.42
    b[rune_groove] *= 0.38

    _save_rgb(np.stack([r, g, b], axis=-1), "pillar_diffuse.png")

    spec = 55.0 + 55.0 * flutes + 35.0 * marble_vein
    spec[band] = 238.0
    spec[rune_groove] = 45.0
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "pillar_specular.png")

    height = 0.95 * flutes + 0.14 * grain
    height[band] = 1.35
    height[rune_groove] = 0.75
    _save_normal_map(height, strength=3.0, filename="pillar_normal.png")


def make_ninja_armor(rng):
    """512px MK diamond-quilted Kevlar/silk tabard + double stitching + brushed metal trim + normal map."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    u = (x / s) * math.pi * 8.0
    v = (y / s) * math.pi * 8.0
    d1 = np.abs(np.sin(u + v))
    d2 = np.abs(np.sin(u - v))
    quilted = d1 * d2
    seam = (d1 < 0.085) | (d2 < 0.085)
    stitch_dash = ((x + y) // 6) % 2 == 0
    stitches = seam & stitch_dash

    weave = 5.0 * np.sin(x * 1.35) * np.sin(y * 1.35)
    wear = _fbm(s, rng, octaves=(16, 32, 64, 128), persistence=0.55)
    scratch = np.exp(-(((x - 0.62 * y - 90) % 180 - 90) ** 2) / 3.2) * (wear > 0.22)
    cloth = 166.0 + 72.0 * (quilted ** 0.50) + weave + 8.0 * wear
    cloth[seam] *= 0.58
    cloth[stitches] = 216.0
    cloth += 22.0 * scratch

    border = (x < 38) | (x > s - 38) | (y < 24) | (y > s - 24)
    inner_piping = ((x >= 38) & (x < 46)) | ((x <= s - 38) & (x > s - 46))
    aniso = 9.0 * np.sin(y * 0.85 + 0.4 * np.sin(x * 0.2))
    metal = 220.0 + aniso + 6.0 * wear
    cloth[border] = metal[border]
    cloth[inner_piping] = 92.0

    rivet_h = np.zeros((s, s), dtype=np.float32)
    for ry in range(48, s - 32, 64):
        for rx in (19, s - 19):
            dist2 = (x - rx) ** 2 + (y - ry) ** 2
            rivet = dist2 < 36
            rim = (dist2 >= 36) & (dist2 < 64)
            cloth[rivet] = 250.0
            cloth[rim] = 105.0
            rivet_h += np.clip(1.0 - dist2 / 40.0, 0.0, 1.0) * 0.85

    _save_rgb(np.repeat(cloth[..., None], 3, axis=-1), "ninja_armor_diffuse.png")

    spec = 44.0 + 42.0 * quilted + 32.0 * scratch
    spec[seam] = 12.0
    spec[border] = 242.0
    spec[inner_piping] = 155.0
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "ninja_armor_specular.png")

    height = (quilted ** 0.58) * 1.15 + 0.05 * np.sin(x * 1.35) * np.sin(y * 1.35) - 0.25 * scratch
    height[seam] = 0.08
    height[stitches] = 0.32
    height[inner_piping] = 0.55
    height[border] = 1.28 + rivet_h[border]
    _save_normal_map(height, strength=3.2, filename="ninja_armor_normal.png")


def make_ninja_cloth(rng):
    """512px woven shinobi martial-arts gi fabric with sculpted tension folds & normal map."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    twill = 8.0 * np.sin((x + y) * 1.2) + 4.5 * np.cos((x - y) * 1.2)
    fbm_fold = _fbm(s, rng, octaves=(8, 16, 32, 64), persistence=0.55)
    folds = 20.0 * np.sin(y * 0.055 + 1.4 * fbm_fold) + 12.0 * np.cos(x * 0.04 - y * 0.025)
    val = 192.0 + twill + folds + rng.normal(0.0, 3.5, (s, s))
    _save_rgb(np.repeat(val[..., None], 3, axis=-1), "ninja_cloth_diffuse.png")

    spec = 24.0 + 16.0 * (0.5 + 0.5 * np.sin(y * 0.055 + 1.4 * fbm_fold))
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "ninja_cloth_specular.png")

    height = 0.55 * np.sin(y * 0.055 + 1.4 * fbm_fold) + 0.08 * np.sin((x + y) * 1.2)
    _save_normal_map(height, strength=2.2, filename="ninja_cloth_normal.png")


def make_ninja_skin(rng):
    """512px realistic human skin micro-texture (pores, warm dermal variation & natural skin sheen)."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    muscle_contour = 12.0 * np.sin((x / s) * 2.0 * math.pi * 2.0) * np.sin((y / s) * math.pi)
    dermal = _fbm(s, rng, octaves=(16, 32, 64, 128, 256), persistence=0.6) * 8.5
    pores = rng.normal(0.0, 3.6, (s, s))
    cell = np.sin(x * 0.68) * np.cos(y * 0.68) * 3.0
    subsurface_mottling = 6.5 * np.sin(x * 0.045) * np.cos(y * 0.05) + 0.4 * dermal

    base = 218.0 + muscle_contour + pores + cell + 0.5 * dermal
    r = base + 8.5 + subsurface_mottling
    g = base - 3.0 - 0.3 * subsurface_mottling
    b = base - 10.5 - 0.6 * subsurface_mottling
    _save_rgb(np.stack([r, g, b], axis=-1), "ninja_skin_diffuse.png")

    ridge = 0.5 + 0.5 * np.sin((x / s) * 2.0 * math.pi * 2.0)
    spec = 54.0 + 38.0 * ridge + cell * 2.5 + rng.normal(0.0, 3.0, (s, s))
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "ninja_skin_specular.png")


def make_reptile_skin(rng):
    """512px overlapping hexagonal Zaterran reptilian scales + 3D domed scale normal map."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    scale_w = 22.0
    scale_h = 18.0
    row = np.floor(y / scale_h)
    fx = ((x + (row % 2) * (scale_w * 0.5)) % scale_w) / scale_w - 0.5
    fy = (y % scale_h) / scale_h - 0.5
    dist = np.sqrt((fx * 1.15) ** 2 + (fy * 1.25) ** 2)
    dome = np.clip(1.0 - (dist / 0.56) ** 2.2, 0.0, 1.0)
    crevice = dist > 0.49

    mottling = 22.0 * _fbm(s, rng, octaves=(12, 24, 48, 96), persistence=0.58)
    val = 96.0 + 134.0 * (dome ** 0.62) + mottling
    r = val * 0.60
    g = val * 1.08
    b = val * 0.54
    r[crevice] *= 0.40
    g[crevice] *= 0.46
    b[crevice] *= 0.38
    _save_rgb(np.stack([r, g, b], axis=-1), "reptile_skin_diffuse.png")

    spec = 38.0 + 202.0 * (dome ** 1.55)
    spec[crevice] = 10.0
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "reptile_skin_specular.png")

    height = (dome ** 0.72) * 1.2
    height[crevice] = 0.0
    _save_normal_map(height, strength=3.6, filename="reptile_skin_normal.png")


def make_dark_metal(rng):
    """512px forged brushed gunmetal/steel with anisotropic grain & battle nicks."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    brushed = 15.0 * np.sin(y * 1.45 + 0.5 * np.sin(x * 0.15)) + 6.0 * np.cos(x * 0.35)
    hammered = 14.0 * _fbm(s, rng, octaves=(16, 32, 64, 128), persistence=0.55)
    scratches = 26.0 * (rng.random((s, s)) > 0.993)
    metal = 178.0 + brushed + hammered + scratches + rng.normal(0.0, 4.0, (s, s))

    r = metal * 0.96
    g = metal * 0.98
    b = metal * 1.05
    _save_rgb(np.stack([r, g, b], axis=-1), "dark_metal_diffuse.png")

    spec = 180.0 + 48.0 * (0.5 + 0.5 * np.sin(y * 1.45)) + scratches * 1.6
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "dark_metal_specular.png")


def make_skybox_faces(rng):
    """6-face 1024px Moonlit Pit skybox with volumetric silver-lined fBm night clouds & lunar craters."""
    s = 1024
    faces = ["sky_px.png", "sky_nx.png", "sky_py.png", "sky_ny.png", "sky_pz.png", "sky_nz.png"]

    lin = np.linspace(-1.0, 1.0, s, dtype=np.float32)
    uu, vv = np.meshgrid(lin, -lin)

    face_dirs = [
        (np.ones_like(uu), vv, -uu),    # +X
        (-np.ones_like(uu), vv, uu),    # -X
        (uu, np.ones_like(uu), -vv),    # +Y
        (uu, -np.ones_like(uu), vv),    # -Y
        (uu, vv, np.ones_like(uu)),     # +Z
        (-uu, vv, -np.ones_like(uu)),   # -Z (Giant Full Moon!)
    ]

    moon_dir = np.array([0.0, 0.22, -0.975], dtype=np.float32)
    moon_dir /= np.linalg.norm(moon_dir)
    cloud_tex = _fbm(s, rng, octaves=(4, 8, 16, 32, 64, 128), persistence=0.58)
    crater_tex = _fbm(s, rng, octaves=(12, 24, 48, 96, 192), persistence=0.55)

    for fname, (dx, dy, dz) in zip(faces, face_dirs):
        norm = np.sqrt(dx * dx + dy * dy + dz * dz)
        nx, ny, nz = dx / norm, dy / norm, dz / norm

        up_t = np.clip(ny, 0.0, 1.0)
        down_t = np.clip(-ny, 0.0, 1.0)

        # Deep midnight indigo zenith -> atmospheric twilight horizon
        r = 28.0 * (1.0 - up_t) ** 2.2 + 6.0 * up_t
        g = 24.0 * (1.0 - up_t) ** 2.0 + 10.0 * up_t
        b = 54.0 * (1.0 - up_t) ** 1.45 + 30.0 * up_t

        # Eerie purple-crimson Netherrealm horizon glow
        horizon = np.exp(-((ny - 0.03) / 0.14) ** 2)
        r += 34.0 * horizon
        g += 12.0 * horizon
        b += 32.0 * horizon

        # Faint eerie Pit chasm mist far below the bridge
        abyss = 1.0 - np.clip(down_t * 2.1, 0.0, 1.0)
        pit_mist = np.exp(-((ny + 0.32) / 0.18) ** 2) * np.clip(cloud_tex + 0.4, 0.0, 1.0)
        r = r * abyss + 14.0 * pit_mist
        g = g * abyss + 16.0 * pit_mist
        b = b * abyss + 28.0 * pit_mist

        az = np.arctan2(nz, nx)
        mtn_h = (
            0.095
            + 0.060 * np.sin(az * 5.0 + 0.7)
            + 0.032 * np.sin(az * 13.0 + 2.1)
            + 0.016 * np.sin(az * 29.0)
            + 0.007 * np.cos(az * 53.0)
        )

        # Crisp multi-color starfield + subtle Milky Way band above horizon
        star_field = rng.random((s, s))
        stars = (star_field > 0.9989) & (ny > mtn_h + 0.015)
        twinkle = rng.uniform(165.0, 255.0, (s, s))
        warm_star = rng.uniform(0.85, 1.05, (s, s))
        r[stars] = twinkle[stars] * warm_star[stars]
        g[stars] = twinkle[stars]
        b[stars] = np.clip(twinkle[stars] * (2.0 - warm_star[stars]), 0, 255)

        # Giant Mortal Kombat Full Moon with realistic lunar Maria & craters
        cos_ang = nx * moon_dir[0] + ny * moon_dir[1] + nz * moon_dir[2]
        halo = np.clip((cos_ang - 0.85) / 0.15, 0.0, 1.0) ** 2.3
        r += 92.0 * halo
        g += 104.0 * halo
        b += 138.0 * halo

        moon_mask = np.clip((cos_ang - 0.9825) / 0.0008, 0.0, 1.0)
        if np.any(moon_mask > 0.0):
            limb_dark = np.sqrt(np.clip((cos_ang - 0.9825) / (1.0 - 0.9825), 0.0, 1.0))
            maria = np.clip(crater_tex * 0.5 + 0.5, 0.0, 1.0)
            lunar_shade = (0.76 + 0.24 * maria) * (0.82 + 0.18 * limb_dark)
            r = r * (1.0 - moon_mask) + (246.0 * lunar_shade) * moon_mask
            g = g * (1.0 - moon_mask) + (249.0 * lunar_shade) * moon_mask
            b = b * (1.0 - moon_mask) + (255.0 * lunar_shade) * moon_mask

        # Volumetric fBm night clouds with silver-blue moonlit rim scattering!
        cloud_band = np.exp(-((ny - 0.22) / 0.26) ** 2) * (ny > mtn_h - 0.02)
        cloud_density = np.clip((cloud_tex + 0.18) * 1.35, 0.0, 1.0) * cloud_band * 0.62
        silver_lining = np.clip((cos_ang - 0.72) / 0.28, 0.0, 1.0) ** 1.6 * (1.0 - cloud_density * 0.5)
        cloud_r = 16.0 + 135.0 * silver_lining
        cloud_g = 20.0 + 150.0 * silver_lining
        cloud_b = 36.0 + 185.0 * silver_lining
        r = r * (1.0 - cloud_density) + cloud_r * cloud_density
        g = g * (1.0 - cloud_density) + cloud_g * cloud_density
        b = b * (1.0 - cloud_density) + cloud_b * cloud_density

        # Layered distant mountain & ancient temple silhouettes
        far_mtn_h = mtn_h + 0.042 * (0.5 + 0.5 * np.sin(az * 8.0 - 1.2))
        far_mask = np.clip((far_mtn_h - ny) / 0.004, 0.0, 1.0) * (ny > -0.18)
        r = r * (1.0 - far_mask * 0.78) + 16.0 * (far_mask * 0.78)
        g = g * (1.0 - far_mask * 0.78) + 17.0 * (far_mask * 0.78)
        b = b * (1.0 - far_mask * 0.78) + 30.0 * (far_mask * 0.78)

        mtn_mask = np.clip((mtn_h - ny) / 0.0035, 0.0, 1.0) * (ny > -0.22)
        r = r * (1.0 - mtn_mask) + 7.0 * mtn_mask
        g = g * (1.0 - mtn_mask) + 8.0 * mtn_mask
        b = b * (1.0 - mtn_mask) + 14.0 * mtn_mask

        _save_rgb(np.stack([r, g, b], axis=-1), fname)


def make_deadpool_stone(rng):
    """512px corroded dungeon iron-stone slabs with riveted grates & glowing green acid seepage."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]
    macro = _fbm(s, rng, octaves=(8, 16, 32, 64, 128), persistence=0.58)
    micro = _fbm(s, rng, octaves=(64, 128, 256), persistence=0.62)

    row_h, brick_w = s // 4, s // 2
    row_idx = y // row_h
    x_sh = (x + (row_idx % 2) * (brick_w // 2)) % s
    dy_e = np.minimum(y % row_h, row_h - (y % row_h)).astype(np.float32)
    dx_e = np.minimum(x_sh % brick_w, brick_w - (x_sh % brick_w)).astype(np.float32)
    d_joint = np.minimum(dy_e, dx_e) + 3.0 * macro
    bevel = np.clip((d_joint - 4.0) / 10.0, 0.0, 1.0)
    mortar = d_joint < 4.5

    # Iron hazard border grate with diamond tread + acid slime pooling in joints
    trim = (y < 36) | (y > s - 36)
    tread = np.abs(np.sin(x * 0.22) * np.cos(y * 0.22))
    slime = np.clip((0.28 - bevel) * 2.4 + 0.35 * macro, 0.0, 1.0)

    base = (52.0 + 18.0 * macro + 9.0 * micro) * (0.45 + 0.55 * bevel)
    r = base * (0.86 - 0.35 * slime) + 18.0 * slime
    g = base * (0.95 - 0.10 * slime) + 92.0 * slime
    b = base * (0.84 - 0.35 * slime) + 22.0 * slime

    rust_iron = 88.0 + 38.0 * tread + 14.0 * micro
    r[trim] = rust_iron[trim] * 0.96
    g[trim] = rust_iron[trim] * 0.88
    b[trim] = rust_iron[trim] * 0.78

    _save_rgb(np.stack([r, g, b], axis=-1), "deadpool_stone_diffuse.png")

    spec = 48.0 + 145.0 * slime + 28.0 * micro
    spec[trim] = 195.0 + 40.0 * tread[trim]
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "deadpool_stone_specular.png")

    height = bevel * 1.2 + 0.22 * macro - 0.35 * mortar
    height[trim] = 1.45 + 0.35 * tread[trim]
    _save_normal_map(height, strength=3.2, filename="deadpool_stone_normal.png")


def make_glacier_ice(rng):
    """512px fractured deep-cyan glacier mirror ice with crystalline veins & carved white-jade trim."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]
    macro = _fbm(s, rng, octaves=(6, 12, 24, 48, 96, 192), persistence=0.58)
    micro = _fbm(s, rng, octaves=(64, 128, 256), persistence=0.62)

    # Intersecting crystalline ice fracture veins
    c1 = np.abs(np.sin(x * 0.022 + y * 0.015 + 2.8 * macro))
    c2 = np.abs(np.cos(x * 0.016 - y * 0.026 + 2.4 * macro))
    vein = np.exp(-((np.minimum(c1, c2)) / 0.045) ** 1.6)
    frost_patch = np.clip((macro - 0.26) * 2.4, 0.0, 1.0)

    r = 68.0 + 32.0 * macro + 135.0 * vein + 125.0 * frost_patch + 8.0 * micro
    g = 148.0 + 36.0 * macro + 92.0 * vein + 82.0 * frost_patch + 8.0 * micro
    b = 205.0 + 28.0 * macro + 48.0 * vein + 42.0 * frost_patch + 8.0 * micro

    # Carved silver-jade Lin Kuei temple border along bridge edges
    trim = (y < 34) | (y > s - 34)
    carve = np.sin(x * (2.0 * math.pi / 48.0)) * np.cos(y * (2.0 * math.pi / 18.0))
    jade = 188.0 + 28.0 * carve + 10.0 * micro
    r[trim] = jade[trim] * 0.88
    g[trim] = jade[trim] * 0.98
    b[trim] = jade[trim] * 1.06

    _save_rgb(np.stack([r, g, b], axis=-1), "glacier_ice_diffuse.png")

    # Mirror-like glacier ice specular (~220), matte on snowy frost patches (~75)
    spec = 218.0 - 135.0 * frost_patch - 35.0 * vein + 12.0 * micro
    spec[trim] = 195.0 + 30.0 * carve[trim]
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "glacier_ice_specular.png")

    height = 1.0 - 0.55 * vein + 0.25 * frost_patch + 0.08 * micro
    height[trim] = 1.45 + 0.32 * carve[trim]
    _save_normal_map(height, strength=2.6, filename="glacier_ice_normal.png")


def make_deadpool_skybox(rng):
    """6-face 512px Subterranean Dead Pool Vaulted Cavern Skybox lit by glowing green acid mist."""
    s = 512
    faces = ["sky_dp_px.png", "sky_dp_nx.png", "sky_dp_py.png", "sky_dp_ny.png", "sky_dp_pz.png", "sky_dp_nz.png"]
    lin = np.linspace(-1.0, 1.0, s, dtype=np.float32)
    uu, vv = np.meshgrid(lin, -lin)
    face_dirs = [
        (np.ones_like(uu), vv, -uu), (-np.ones_like(uu), vv, uu),
        (uu, np.ones_like(uu), -vv), (uu, -np.ones_like(uu), vv),
        (uu, vv, np.ones_like(uu)), (-uu, vv, -np.ones_like(uu)),
    ]
    rock = _fbm(s, rng, octaves=(6, 12, 24, 48, 96), persistence=0.6)

    for fname, (dx, dy, dz) in zip(faces, face_dirs):
        norm = np.sqrt(dx * dx + dy * dy + dz * dz)
        nx, ny, nz = dx / norm, dy / norm, dz / norm
        up_t = np.clip(ny, 0.0, 1.0)
        down_t = np.clip(-ny, 0.0, 1.0)
        az = np.arctan2(nz, nx)

        # Dark vaulted dungeon stone ceiling (+Y) -> eerie emerald-lit toxic cavern below (-Y)
        r = 14.0 * (1.0 - down_t) + 18.0 * down_t + 7.0 * rock
        g = 22.0 * (1.0 - down_t) + 118.0 * (down_t ** 0.75) + 14.0 * rock
        b = 16.0 * (1.0 - down_t) + 24.0 * down_t + 7.0 * rock

        # Rising toxic green horizon mist & gothic dungeon arches in background
        mist = np.exp(-((ny + 0.12) / 0.24) ** 2) * (0.65 + 0.35 * rock)
        r += 16.0 * mist
        g += 78.0 * mist
        b += 18.0 * mist

        # Distant glowing green iron-grated dungeon alcoves along the cavern walls
        arch_rep = np.cos(az * 8.0)
        in_arch = (arch_rep > 0.55) & (ny > -0.02) & (ny < 0.26 - 0.12 * (1.0 - arch_rep))
        bars = in_arch & ((np.abs(np.sin(az * 64.0)) < 0.22) | (np.abs(np.sin(ny * 45.0)) < 0.16))
        glow_win = in_arch & (~bars)
        r[glow_win] = 48.0
        g[glow_win] = 175.0 + 35.0 * rock[glow_win]
        b[glow_win] = 52.0
        r[bars], g[bars], b[bars] = 10.0, 14.0, 12.0

        # Jagged cavern stalactites hanging from upper vault
        stal = 0.42 + 0.12 * np.sin(az * 14.0) + 0.07 * np.cos(az * 31.0)
        stal_mask = np.clip((ny - stal) / 0.015, 0.0, 1.0)
        r *= (1.0 - 0.55 * stal_mask)
        g *= (1.0 - 0.55 * stal_mask)
        b *= (1.0 - 0.55 * stal_mask)

        _save_rgb(np.stack([r, g, b], axis=-1), fname)


def make_frost_skybox(rng):
    """6-face 512px Himalayan Blizzard Skybox with dancing Emerald-Violet Aurora Borealis!"""
    s = 512
    faces = ["sky_frost_px.png", "sky_frost_nx.png", "sky_frost_py.png", "sky_frost_ny.png", "sky_frost_pz.png", "sky_frost_nz.png"]
    lin = np.linspace(-1.0, 1.0, s, dtype=np.float32)
    uu, vv = np.meshgrid(lin, -lin)
    face_dirs = [
        (np.ones_like(uu), vv, -uu), (-np.ones_like(uu), vv, uu),
        (uu, np.ones_like(uu), -vv), (uu, -np.ones_like(uu), vv),
        (uu, vv, np.ones_like(uu)), (-uu, vv, -np.ones_like(uu)),
    ]
    aurora_fbm = _fbm(s, rng, octaves=(4, 8, 16, 32, 64), persistence=0.6)

    for fname, (dx, dy, dz) in zip(faces, face_dirs):
        norm = np.sqrt(dx * dx + dy * dy + dz * dz)
        nx, ny, nz = dx / norm, dy / norm, dz / norm
        up_t = np.clip(ny, 0.0, 1.0)
        down_t = np.clip(-ny, 0.0, 1.0)
        az = np.arctan2(nz, nx)

        # Crisp arctic twilight sky -> icy mist chasm below
        r = 18.0 * (1.0 - up_t) ** 1.8 + 5.0 * up_t
        g = 36.0 * (1.0 - up_t) ** 1.6 + 14.0 * up_t
        b = 68.0 * (1.0 - up_t) ** 1.3 + 38.0 * up_t

        mtn_h = (
            0.13
            + 0.085 * np.sin(az * 4.0 + 0.4)
            + 0.045 * np.cos(az * 11.0 - 1.5)
            + 0.022 * np.sin(az * 23.0)
        )

        # Bright winter stars
        stars = (rng.random((s, s)) > 0.9986) & (ny > mtn_h + 0.02)
        tw = rng.uniform(175.0, 255.0, (s, s))
        r[stars], g[stars], b[stars] = tw[stars] * 0.9, tw[stars] * 0.96, 255.0

        # Dancing Aurora Borealis Curtains across the upper sky!
        curtain_wave = np.sin(az * 6.0 + 2.8 * aurora_fbm + ny * 3.5)
        curtain = np.exp(-((curtain_wave) / 0.42) ** 2) * np.exp(-((ny - 0.38) / 0.24) ** 2) * (ny > mtn_h)
        violet_shift = np.clip((ny - 0.36) * 3.2, 0.0, 1.0)
        r += curtain * (22.0 + 105.0 * violet_shift)
        g += curtain * (175.0 * (1.0 - 0.45 * violet_shift))
        b += curtain * (145.0 + 75.0 * violet_shift)

        # Snow-capped jagged Himalayan peaks illuminated by Aurora & Moonlight!
        mtn_mask = np.clip((mtn_h - ny) / 0.0045, 0.0, 1.0) * (ny > -0.25)
        snow_cap = np.clip((ny - (mtn_h - 0.075)) / 0.055, 0.0, 1.0) * (0.65 + 0.35 * aurora_fbm)
        mr = 18.0 + 165.0 * snow_cap
        mg = 28.0 + 188.0 * snow_cap
        mb = 48.0 + 202.0 * snow_cap
        r = r * (1.0 - mtn_mask) + mr * mtn_mask
        g = g * (1.0 - mtn_mask) + mg * mtn_mask
        b = b * (1.0 - mtn_mask) + mb * mtn_mask

        # Frozen ravine mist below
        ice_fog = np.exp(-((ny + 0.20) / 0.22) ** 2)
        abyss = 1.0 - np.clip(down_t * 1.8, 0.0, 1.0)
        r = r * abyss + 28.0 * ice_fog
        g = g * abyss + 62.0 * ice_fog
        b = b * abyss + 95.0 * ice_fog

        _save_rgb(np.stack([r, g, b], axis=-1), fname)


def make_temple_marble(rng):
    """512px imperial white-violet Sky Temple marble slabs with inlaid gold Kintsugi veins & rain sheen."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]
    macro = _fbm(s, rng, octaves=(6, 12, 24, 48, 96), persistence=0.58)
    micro = _fbm(s, rng, octaves=(64, 128, 256), persistence=0.60)

    # Large imperial stone tiles + flowing marble mineral veins + gold inlays
    tile_h, tile_w = s // 2, s // 2
    dy_e = np.minimum(y % tile_h, tile_h - (y % tile_h)).astype(np.float32)
    dx_e = np.minimum(x % tile_w, tile_w - (x % tile_w)).astype(np.float32)
    d_joint = np.minimum(dy_e, dx_e)
    bevel = np.clip((d_joint - 3.0) / 8.0, 0.0, 1.0)
    grout = d_joint < 3.5

    vein_wave = np.abs(np.sin(x * 0.018 + y * 0.012 + 3.4 * macro))
    violet_vein = np.exp(-((vein_wave) / 0.085) ** 1.5)
    gold_inlay = np.exp(-((np.abs(np.cos(x * 0.014 - y * 0.019 + 2.9 * macro))) / 0.022) ** 1.8)

    base = (196.0 + 26.0 * macro + 8.0 * micro) * (0.62 + 0.38 * bevel)
    r = base * (0.98 - 0.16 * violet_vein) + 52.0 * gold_inlay
    g = base * (0.97 - 0.22 * violet_vein) + 32.0 * gold_inlay
    b = base * (1.03 - 0.05 * violet_vein) - 38.0 * gold_inlay

    # Ornate imperial gold-bronze curb border along terrace edges
    trim = (y < 36) | (y > s - 36)
    fret = np.sin(x * (2.0 * math.pi / 32.0)) * np.cos(y * (2.0 * math.pi / 16.0))
    gold_b = 188.0 + 36.0 * fret + 10.0 * micro
    r[trim] = gold_b[trim] * 1.12
    g[trim] = gold_b[trim] * 0.88
    b[trim] = gold_b[trim] * 0.38

    _save_rgb(np.stack([r, g, b], axis=-1), "temple_marble_diffuse.png")

    spec = 185.0 + 55.0 * gold_inlay - 45.0 * grout + 18.0 * micro
    spec[trim] = 228.0 + 22.0 * fret[trim]
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "temple_marble_specular.png")

    height = bevel * 1.15 - 0.40 * grout + 0.14 * gold_inlay + 0.06 * micro
    height[trim] = 1.50 + 0.34 * fret[trim]
    _save_normal_map(height, strength=2.7, filename="temple_marble_normal.png")


def make_sky_temple_skybox(rng):
    """6-face 512px High-Altitude Raiden Sky Temple Thunderhead Sea-of-Clouds Skybox!"""
    s = 512
    faces = ["sky_temple_px.png", "sky_temple_nx.png", "sky_temple_py.png", "sky_temple_ny.png", "sky_temple_pz.png", "sky_temple_nz.png"]
    lin = np.linspace(-1.0, 1.0, s, dtype=np.float32)
    uu, vv = np.meshgrid(lin, -lin)
    face_dirs = [
        (np.ones_like(uu), vv, -uu), (-np.ones_like(uu), vv, uu),
        (uu, np.ones_like(uu), -vv), (uu, -np.ones_like(uu), vv),
        (uu, vv, np.ones_like(uu)), (-uu, vv, -np.ones_like(uu)),
    ]
    cloud_fbm = _fbm(s, rng, octaves=(4, 8, 16, 32, 64), persistence=0.60)
    bolt_fbm = _fbm(s, rng, octaves=(12, 24, 48, 96), persistence=0.64)

    for fname, (dx, dy, dz) in zip(faces, face_dirs):
        norm = np.sqrt(dx * dx + dy * dy + dz * dz)
        nx, ny, nz = dx / norm, dy / norm, dz / norm
        up_t = np.clip(ny, 0.0, 1.0)
        az = np.arctan2(nz, nx)

        # Deep electric twilight indigo zenith -> warm amber-violet storm horizon
        horiz = np.exp(-((ny - 0.06) / 0.24) ** 2)
        r = 14.0 * up_t + 36.0 * (1.0 - up_t) + 78.0 * horiz
        g = 20.0 * up_t + 42.0 * (1.0 - up_t) + 48.0 * horiz
        b = 58.0 * up_t + 88.0 * (1.0 - up_t) + 72.0 * horiz

        # Towering Cumulonimbus Supercell Clouds + Internal Cyan-Electric Glow!
        supercell = np.clip((cloud_fbm + 0.22) * 1.45, 0.0, 1.0) * np.exp(-((ny - 0.18) / 0.42) ** 2)
        inner_flash = np.exp(-((np.sin(az * 5.0 + 3.2 * bolt_fbm)) / 0.14) ** 2) * supercell
        gold_rim = horiz * np.clip(1.0 - supercell * 0.65, 0.0, 1.0)

        r = r * (1.0 - supercell * 0.65) + (28.0 * supercell + 145.0 * inner_flash + 95.0 * gold_rim)
        g = g * (1.0 - supercell * 0.65) + (36.0 * supercell + 215.0 * inner_flash + 62.0 * gold_rim)
        b = b * (1.0 - supercell * 0.65) + (68.0 * supercell + 255.0 * inner_flash + 40.0 * gold_rim)

        # Endless swirling electrified sea of stormclouds below the floating temple!
        below_mask = np.clip((-ny + 0.04) / 0.18, 0.0, 1.0)
        sea_tex = 0.5 + 0.5 * cloud_fbm
        sea_glow = np.exp(-((np.cos(az * 7.0 + 2.5 * bolt_fbm)) / 0.18) ** 2) * below_mask
        sr = 22.0 + 34.0 * sea_tex + 95.0 * sea_glow
        sg = 30.0 + 46.0 * sea_tex + 185.0 * sea_glow
        sb = 56.0 + 78.0 * sea_tex + 245.0 * sea_glow
        r = r * (1.0 - below_mask) + sr * below_mask
        g = g * (1.0 - below_mask) + sg * below_mask
        b = b * (1.0 - below_mask) + sb * below_mask

        _save_rgb(np.stack([r, g, b], axis=-1), fname)


def ensure_resources():
    """Generate procedural textures, normal maps & 4 stage skyboxes if any are missing."""
    os.makedirs(TEX_DIR, exist_ok=True)
    needed = [
        "pit_stone_diffuse.png", "pit_stone_specular.png", "pit_stone_normal.png",
        "pillar_diffuse.png", "pillar_specular.png", "pillar_normal.png",
        "deadpool_stone_diffuse.png", "deadpool_stone_specular.png", "deadpool_stone_normal.png",
        "glacier_ice_diffuse.png", "glacier_ice_specular.png", "glacier_ice_normal.png",
        "temple_marble_diffuse.png", "temple_marble_specular.png", "temple_marble_normal.png",
        "ninja_armor_diffuse.png", "ninja_armor_specular.png", "ninja_armor_normal.png",
        "ninja_cloth_diffuse.png", "ninja_cloth_specular.png", "ninja_cloth_normal.png",
        "ninja_skin_diffuse.png", "ninja_skin_specular.png",
        "reptile_skin_diffuse.png", "reptile_skin_specular.png", "reptile_skin_normal.png",
        "dark_metal_diffuse.png", "dark_metal_specular.png",
        "sky_nz.png", "sky_dp_nz.png", "sky_frost_nz.png", "sky_temple_nz.png",
    ]
    if all(os.path.exists(os.path.join(TEX_DIR, f)) for f in needed):
        return
    generate_all()


def generate_all():
    os.makedirs(TEX_DIR, exist_ok=True)
    rng = np.random.default_rng(42)
    make_pit_stone(rng)
    make_pillar_stone(rng)
    make_deadpool_stone(rng)
    make_glacier_ice(rng)
    make_temple_marble(rng)
    make_ninja_armor(rng)
    make_ninja_cloth(rng)
    make_ninja_skin(rng)
    make_reptile_skin(rng)
    make_dark_metal(rng)
    make_skybox_faces(rng)
    make_deadpool_skybox(rng)
    make_frost_skybox(rng)
    make_sky_temple_skybox(rng)
    print(f"[make_resources] Generated all 4 stage texture sets, normal maps & skyboxes in {TEX_DIR}")


if __name__ == "__main__":
    generate_all()
