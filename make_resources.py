"""make_resources.py - Procedural Mortal Kombat textures & cubemap skybox.

Follows the exact style of CS352's resources/make_resources.py (NumPy + Pillow,
zero external asset downloads needed!).

Generates into resources/textures/:
  1. pit_stone_diffuse.png + pit_stone_specular.png  (wet ancient temple flagstones + bronze trim)
  2. pillar_diffuse.png    + pillar_specular.png     (carved obsidian/stone temple pillars)
  3. ninja_armor_diffuse.png + ninja_armor_specular.png (quilted MK ninja vest + shiny metallic border)
  4. sky_px/nx/py/ny/pz/nz.png                       (6-face Moonlit Pit cubemap skybox!)
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(HERE, "resources", "textures")


def _save_rgb(arr, filename):
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    img.save(os.path.join(TEX_DIR, filename))


def make_pit_stone(rng):
    """Ancient dark stone bridge blocks with wet moss crevices & shiny bronze border."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    # Layered stone grain + weathering noise
    n1 = np.sin(x * 0.045 + 1.8 * np.sin(y * 0.03)) * 12.0
    n2 = rng.normal(0.0, 9.0, (s, s))
    base = 68.0 + n1 + n2

    # Brick/flagstone mortar grid (staggered rows)
    row_h = s // 4
    brick_w = s // 2
    row_idx = y // row_h
    x_shifted = (x + (row_idx % 2) * (brick_w // 2)) % s
    mortar = (y % row_h < 6) | (x_shifted % brick_w < 6)

    r = base * 0.92
    g = base * 0.94
    b = base * 1.04

    # Darken mortar joints
    r[mortar] *= 0.35
    g[mortar] *= 0.38
    b[mortar] *= 0.42

    # Metallic bronze-iron decorative trim along top/bottom edges of bridge tiles
    trim = (y < 26) | (y > s - 26)
    bronze = 135.0 + rng.normal(0.0, 10.0, (s, s))
    r[trim] = bronze[trim] * 1.08
    g[trim] = bronze[trim] * 0.80
    b[trim] = bronze[trim] * 0.42

    diffuse = np.stack([r, g, b], axis=-1)
    _save_rgb(diffuse, "pit_stone_diffuse.png")

    # Specular map: bronze trim + wet stone patches shine under moonlight & torches; mortar is matte (0)
    wet_patch = 0.5 + 0.5 * np.sin(x * 0.025) * np.cos(y * 0.03)
    spec = 55.0 + 95.0 * (wet_patch ** 2) + rng.normal(0.0, 8.0, (s, s))
    spec[mortar] = 8.0
    spec[trim] = 225.0
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "pit_stone_specular.png")


def make_pillar_stone(rng):
    """Fluted temple column stone with glowing gold-iron bands."""
    s = 256
    y, x = np.mgrid[0:s, 0:s]
    flutes = 0.5 + 0.5 * np.cos((x / s) * 2.0 * math.pi * 8.0)
    grain = rng.normal(0.0, 7.0, (s, s))
    shade = 52.0 + 34.0 * flutes + grain

    band = ((y > 24) & (y < 42)) | ((y > s - 42) & (y < s - 24))
    r = shade * 0.95
    g = shade * 0.92
    b = shade * 1.02
    r[band] = 155.0
    g[band] = 115.0
    b[band] = 55.0

    _save_rgb(np.stack([r, g, b], axis=-1), "pillar_diffuse.png")

    spec = 40.0 + 35.0 * flutes
    spec[band] = 230.0
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "pillar_specular.png")


def make_ninja_armor(rng):
    """High-detail MK diamond-quilted Kevlar/silk tabard + double stitching + brushed metal trim."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    # Crisp diamond quilting with recessed stitch grooves
    u = (x / s) * math.pi * 8.0
    v = (y / s) * math.pi * 8.0
    d1 = np.abs(np.sin(u + v))
    d2 = np.abs(np.sin(u - v))
    quilted = d1 * d2
    seam = (d1 < 0.085) | (d2 < 0.085)
    stitch_dash = ((x + y) // 6) % 2 == 0
    stitches = seam & stitch_dash

    # Fine silk-ballistic cross-weave + subtle battle wear scratches
    weave = 4.5 * np.sin(x * 1.3) * np.sin(y * 1.3)
    scratch = np.exp(-(((x - 0.62 * y - 90) % 180 - 90) ** 2) / 3.5) * (rng.random((s, s)) > 0.65)
    cloth = 166.0 + 70.0 * (quilted ** 0.52) + weave + rng.normal(0.0, 3.5, (s, s))
    cloth[seam] *= 0.62
    cloth[stitches] = 212.0
    cloth += 18.0 * scratch

    # Brushed metallic harness border + rivet studs along left/right edges
    border = (x < 38) | (x > s - 38) | (y < 24) | (y > s - 24)
    inner_piping = ((x >= 38) & (x < 46)) | ((x <= s - 38) & (x > s - 46))
    aniso = 8.0 * np.sin(y * 0.85 + 0.4 * np.sin(x * 0.2))
    metal = 218.0 + aniso + rng.normal(0.0, 5.0, (s, s))
    cloth[border] = metal[border]
    cloth[inner_piping] = 95.0

    # Rivets along side trim
    for ry in range(48, s - 32, 64):
        for rx in (19, s - 19):
            dist2 = (x - rx) ** 2 + (y - ry) ** 2
            rivet = dist2 < 36
            rim = (dist2 >= 36) & (dist2 < 64)
            cloth[rivet] = 248.0
            cloth[rim] = 110.0

    _save_rgb(np.repeat(cloth[..., None], 3, axis=-1), "ninja_armor_diffuse.png")

    spec = 42.0 + 38.0 * quilted + 25.0 * scratch
    spec[seam] = 14.0
    spec[border] = 238.0
    spec[inner_piping] = 150.0
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "ninja_armor_specular.png")


def make_ninja_cloth(rng):
    """Woven shinobi martial-arts gi fabric with subtle tension folds & matte sheen."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    # Diagonal twill weave + natural cloth fold undulations
    twill = 7.5 * np.sin((x + y) * 1.15) + 4.5 * np.cos((x - y) * 1.15)
    folds = 18.0 * np.sin(y * 0.055 + 0.9 * np.sin(x * 0.03)) + 10.0 * np.cos(x * 0.04 - y * 0.025)
    val = 192.0 + twill + folds + rng.normal(0.0, 4.5, (s, s))
    _save_rgb(np.repeat(val[..., None], 3, axis=-1), "ninja_cloth_diffuse.png")

    spec = 24.0 + 14.0 * (0.5 + 0.5 * np.sin(y * 0.055)) + rng.normal(0.0, 2.5, (s, s))
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "ninja_cloth_specular.png")


def make_ninja_skin(rng):
    """Realistic human skin micro-texture (pores, warm dermal variation & natural skin sheen)."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    # Subtle muscle fiber / tendon contour along vertical limb axis (y) + fine skin pores
    muscle_contour = 12.0 * np.sin((x / s) * 2.0 * math.pi * 2.0) * np.sin((y / s) * math.pi)
    pores = rng.normal(0.0, 4.2, (s, s))
    cell = np.sin(x * 0.65) * np.cos(y * 0.65) * 3.0
    subsurface_mottling = 5.5 * np.sin(x * 0.045) * np.cos(y * 0.05)

    base = 218.0 + muscle_contour + pores + cell
    r = base + 8.0 + subsurface_mottling
    g = base - 3.0 - 0.3 * subsurface_mottling
    b = base - 10.0 - 0.6 * subsurface_mottling
    _save_rgb(np.stack([r, g, b], axis=-1), "ninja_skin_diffuse.png")

    # Natural perspiration / skin oil sheen along muscle ridges, darker in pore crevices
    ridge = 0.5 + 0.5 * np.sin((x / s) * 2.0 * math.pi * 2.0)
    spec = 52.0 + 36.0 * ridge + cell * 2.5 + rng.normal(0.0, 3.5, (s, s))
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "ninja_skin_specular.png")


def make_reptile_skin(rng):
    """Overlapping hexagonal Zaterran reptilian scales with glossy wet specular highlights."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    # Staggered hexagonal scale grid
    scale_w = 22.0
    scale_h = 18.0
    row = np.floor(y / scale_h)
    fx = ((x + (row % 2) * (scale_w * 0.5)) % scale_w) / scale_w - 0.5
    fy = (y % scale_h) / scale_h - 0.5
    dist = np.sqrt((fx * 1.15) ** 2 + (fy * 1.25) ** 2)
    dome = np.clip(1.0 - (dist / 0.56) ** 2.2, 0.0, 1.0)
    crevice = dist > 0.49

    mottling = 18.0 * np.sin(x * 0.035) * np.cos(y * 0.04) + rng.normal(0.0, 4.5, (s, s))
    val = 95.0 + 132.0 * (dome ** 0.65) + mottling
    r = val * 0.62
    g = val * 1.06
    b = val * 0.56
    r[crevice] *= 0.42
    g[crevice] *= 0.48
    b[crevice] *= 0.40
    _save_rgb(np.stack([r, g, b], axis=-1), "reptile_skin_diffuse.png")

    spec = 35.0 + 195.0 * (dome ** 1.6)
    spec[crevice] = 12.0
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "reptile_skin_specular.png")


def make_dark_metal(rng):
    """Forged brushed gunmetal/steel for gauntlets, greaves, faceplates, buckles & blades."""
    s = 512
    y, x = np.mgrid[0:s, 0:s]

    brushed = 14.0 * np.sin(y * 1.4 + 0.5 * np.sin(x * 0.15)) + 6.0 * np.cos(x * 0.35)
    hammered = 9.0 * np.sin(x * 0.09) * np.cos(y * 0.09)
    scratches = 22.0 * (rng.random((s, s)) > 0.994)
    metal = 178.0 + brushed + hammered + scratches + rng.normal(0.0, 4.5, (s, s))

    r = metal * 0.96
    g = metal * 0.98
    b = metal * 1.04
    _save_rgb(np.stack([r, g, b], axis=-1), "dark_metal_diffuse.png")

    spec = 175.0 + 45.0 * (0.5 + 0.5 * np.sin(y * 1.4)) + scratches * 1.5
    _save_rgb(np.repeat(spec[..., None], 3, axis=-1), "dark_metal_specular.png")


def make_skybox_faces(rng):
    """6-face Moonlit Pit night skybox (+X, -X, +Y, -Y, +Z, -Z) with giant full moon & silhouettes."""
    s = 1024
    faces = ["sky_px.png", "sky_nx.png", "sky_py.png", "sky_ny.png", "sky_pz.png", "sky_nz.png"]

    # Direction vectors for each cubemap face so gradients & stars wrap seamlessly!
    lin = np.linspace(-1.0, 1.0, s)
    uu, vv = np.meshgrid(lin, -lin)  # vv: +1 top to -1 bottom

    face_dirs = [
        (np.ones_like(uu), vv, -uu),    # +X (Right)
        (-np.ones_like(uu), vv, uu),    # -X (Left)
        (uu, np.ones_like(uu), -vv),    # +Y (Top)
        (uu, -np.ones_like(uu), vv),    # -Y (Bottom / Pit Abyss)
        (uu, vv, np.ones_like(uu)),     # +Z (Front)
        (-uu, vv, -np.ones_like(uu)),   # -Z (Back - Giant MK Full Moon!)
    ]

    moon_dir = np.array([0.0, 0.22, -0.975])
    moon_dir /= np.linalg.norm(moon_dir)

    for fname, (dx, dy, dz) in zip(faces, face_dirs):
        norm = np.sqrt(dx * dx + dy * dy + dz * dz)
        nx, ny, nz = dx / norm, dy / norm, dz / norm

        # Midnight indigo zenith -> misty purple-crimson horizon -> pitch-black Pit chasm below
        up_t = np.clip(ny, 0.0, 1.0)
        down_t = np.clip(-ny, 0.0, 1.0)

        r = 26.0 * (1.0 - up_t) ** 2.2 + 8.0 * up_t
        g = 22.0 * (1.0 - up_t) ** 2.0 + 12.0 * up_t
        b = 48.0 * (1.0 - up_t) ** 1.4 + 34.0 * up_t

        # Subtle eerie purple/crimson mist right along horizon
        horizon = np.exp(-((ny - 0.03) / 0.14) ** 2)
        r += 28.0 * horizon
        g += 10.0 * horizon
        b += 26.0 * horizon

        # Deep abyss below bridge
        Abyss = 1.0 - np.clip(down_t * 2.2, 0.0, 1.0)
        r *= Abyss
        g *= Abyss
        b *= Abyss

        # Distant jagged mountain silhouettes around the Pit horizon
        az = np.arctan2(nz, nx)
        mtn_h = (
            0.09
            + 0.055 * np.sin(az * 5.0 + 0.7)
            + 0.030 * np.sin(az * 13.0 + 2.1)
            + 0.015 * np.sin(az * 29.0)
        )
        # Anti-aliased mountain silhouette blend
        mtn_mask = np.clip((mtn_h - ny) / 0.004, 0.0, 1.0) * (ny > -0.18)
        r = r * (1.0 - mtn_mask) + 8.0 * mtn_mask
        g = g * (1.0 - mtn_mask) + 9.0 * mtn_mask
        b = b * (1.0 - mtn_mask) + 15.0 * mtn_mask

        # Crisp stars above mountains
        star_field = rng.random((s, s))
        stars = (star_field > 0.9991) & (ny > mtn_h + 0.02)
        twinkle = rng.uniform(160.0, 255.0, (s, s))
        r[stars] = twinkle[stars]
        g[stars] = twinkle[stars]
        b[stars] = 255.0

        # Giant iconic Mortal Kombat Full Moon on the -Z backdrop (smooth anti-aliased edge!)
        cos_ang = nx * moon_dir[0] + ny * moon_dir[1] + nz * moon_dir[2]
        halo = np.clip((cos_ang - 0.88) / 0.12, 0.0, 1.0) ** 2.2
        r += 85.0 * halo
        g += 95.0 * halo
        b += 125.0 * halo

        moon_mask = np.clip((cos_ang - 0.9830) / 0.0009, 0.0, 1.0)
        if np.any(moon_mask > 0.0):
            craters = 0.88 + 0.08 * np.sin(nx * 38.0) * np.cos(ny * 34.0) + 0.04 * np.sin((nx + ny) * 85.0)
            mr = 238.0 * craters
            mg = 242.0 * craters
            mb = 252.0 * craters
            r = r * (1.0 - moon_mask) + mr * moon_mask
            g = g * (1.0 - moon_mask) + mg * moon_mask
            b = b * (1.0 - moon_mask) + mb * moon_mask

        img = Image.fromarray(np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8))
        # Add subtle drifting night clouds on side/front/back faces
        if fname not in ("sky_py.png", "sky_ny.png"):
            draw = ImageDraw.Draw(img, "RGBA")
            for k in range(5):
                cy = int(s * (0.30 + 0.06 * k))
                cx = int((k * 137) % s)
                draw.ellipse([cx - 140, cy - 16, cx + 140, cy + 16], fill=(18, 20, 34, 48))
        img.save(os.path.join(TEX_DIR, fname))


def ensure_resources():
    """Generate procedural textures if not already present."""
    os.makedirs(TEX_DIR, exist_ok=True)
    needed = [
        "pit_stone_diffuse.png",
        "pit_stone_specular.png",
        "pillar_diffuse.png",
        "pillar_specular.png",
        "ninja_armor_diffuse.png",
        "ninja_armor_specular.png",
        "ninja_cloth_diffuse.png",
        "ninja_cloth_specular.png",
        "ninja_skin_diffuse.png",
        "ninja_skin_specular.png",
        "reptile_skin_diffuse.png",
        "reptile_skin_specular.png",
        "dark_metal_diffuse.png",
        "dark_metal_specular.png",
        "sky_nz.png",
    ]
    if all(os.path.exists(os.path.join(TEX_DIR, f)) for f in needed):
        return
    generate_all()


def generate_all():
    os.makedirs(TEX_DIR, exist_ok=True)
    rng = np.random.default_rng(42)
    make_pit_stone(rng)
    make_pillar_stone(rng)
    make_ninja_armor(rng)
    make_ninja_cloth(rng)
    make_ninja_skin(rng)
    make_reptile_skin(rng)
    make_dark_metal(rng)
    make_skybox_faces(rng)
    print(f"[make_resources] Generated procedural MK textures & skybox in {TEX_DIR}")


if __name__ == "__main__":
    generate_all()
