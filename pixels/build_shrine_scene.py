"""Hand-crafted Ghibli-inspired GBA pixel-art assets for the Symposion Nightly Shrine.

Follows the hand-painted character craft of `gerege` (20x26 GBA chibi sprites with
material-tinted dark outlines, upper-left warm lighting, rosy cheeks, blinking & breathing
frames) and the layered pixel-art world pipeline of `llano` (NumPy + Pillow crisp pixel
buffers, rich warm twilight/nocturnal color ramps, zero muddy blur).

Generates crisp pixel-art PNG assets into `ordos/site/symposion/shrine/assets/`:
  - `bg_shrine.png`      (320x180 nocturnal Ghibli hillside courtyard base scene)
  - `foliage_frames.png` (320x180 x 4 frames strip: swaying olive canopy & Song pine boughs)
  - `eidolon.png`        (20x26 x 4 frames: idle, breathe, blink, talk — Athenian chibi)
  - `zhaohun.png`        (20x26 x 4 frames: idle, breathe, blink, talk — Song scholar chibi)
  - `virgilio.png`       (20x26 x 4 frames: idle, breathe, blink, talk — Florentine poet chibi)
  - `owl.png`            (14x14 x 4 frames: perched Shrine-Keeper owl — idle, puff, blink, hoot)
  - `table_scroll.png`   (48x28 x 4 frames: center scroll table + flickering brass lamp + tea steam)
  - `preview_3x.png`     (960x540 composed preview for visual inspection)
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image

OUT_DIR = Path("/Users/daidalos/Development/ordos/site/symposion/shrine/assets")
W, H = 320, 180


def h_noise(x: int, y: int, seed: int = 13) -> float:
    n = (x * 374761393 + y * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def blend_px(buf: np.ndarray, x: int, y: int, rgba: tuple[int, int, int, int]) -> None:
    h, w = buf.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return
    a = rgba[3]
    if a <= 0:
        return
    if a >= 255:
        buf[y, x] = rgba
        return
    dst = buf[y, x].astype(np.float32)
    sa = a / 255.0
    da = dst[3] / 255.0
    oa = sa + da * (1.0 - sa)
    if oa <= 1e-6:
        return
    out_rgb = (np.array(rgba[:3], dtype=np.float32) * sa + dst[:3] * da * (1.0 - sa)) / oa
    buf[y, x, :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    buf[y, x, 3] = int(round(oa * 255))


def fill_rect(buf: np.ndarray, x0: int, y0: int, w: int, h: int, rgba: tuple[int, int, int, int]) -> None:
    for y in range(y0, y0 + h):
        for x in range(x0, x0 + w):
            blend_px(buf, x, y, rgba)


def fill_ellipse(buf: np.ndarray, cx: float, cy: float, rx: float, ry: float, color_fn) -> None:
    for y in range(int(cy - ry - 1), int(cy + ry + 2)):
        for x in range(int(cx - rx - 1), int(cx + rx + 2)):
            nx = (x - cx) / max(0.5, rx)
            ny = (y - cy) / max(0.5, ry)
            if nx * nx + ny * ny <= 1.0:
                c = color_fn(x, y, nx, ny)
                if c is not None:
                    blend_px(buf, x, y, c)


def draw_thick_line(buf: np.ndarray, x0: float, y0: float, x1: float, y1: float, r: float, color_fn) -> None:
    steps = max(4, int(math.hypot(x1 - x0, y1 - y0) * 2))
    for i in range(steps + 1):
        t = i / steps
        cx = x0 + (x1 - x0) * t
        cy = y0 + (y1 - y0) * t
        for y in range(int(cy - r - 1), int(cy + r + 2)):
            for x in range(int(cx - r - 1), int(cx + r + 2)):
                if math.hypot(x - cx, y - cy) <= r:
                    c = color_fn(x, y, (x - cx) / max(0.5, r), t)
                    if c is not None:
                        blend_px(buf, x, y, c)


def lerp_col(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float, a: int = 255) -> tuple[int, int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
        a,
    )


def ramp_col(ramp: list[tuple[int, int, int]], t: float, a: int = 255) -> tuple[int, int, int, int]:
    t = max(0.0, min(1.0, t))
    idx = t * (len(ramp) - 1)
    i0 = int(math.floor(idx))
    i1 = min(len(ramp) - 1, i0 + 1)
    return lerp_col(ramp[i0], ramp[i1], idx - i0, a)


def paint_grid(lines: list[str], pal: dict[str, tuple[int, int, int, int]], w: int, h: int) -> np.ndarray:
    buf = np.zeros((h, w, 4), dtype=np.uint8)
    for y, row in enumerate(lines):
        if y >= h:
            break
        for x, ch in enumerate(row):
            if x >= w or ch in (".", " "):
                continue
            buf[y, x] = pal[ch]
    return buf


def blit(dst: np.ndarray, src: np.ndarray, ox: int, oy: int) -> None:
    sh, sw = src.shape[:2]
    for y in range(sh):
        for x in range(sw):
            if src[y, x, 3] > 0:
                blend_px(dst, ox + x, oy + y, tuple(int(v) for v in src[y, x]))


# ---------------------------------------------------------------------------
# Hand-painted GBA Chibi Character Sprites (inspired by gerege/pixels/keeper.px)
# ---------------------------------------------------------------------------

def build_eidolon_sheet() -> np.ndarray:
    """20x26 x 4 frames: Athenian philosopher chibi in cream & terracotta himation + olive wreath."""
    pal = {
        "K": (36, 26, 40, 255),
        "k": (58, 42, 54, 255),
        "h": (88, 64, 70, 255),
        "H": (128, 96, 94, 255),
        "G": (170, 134, 120, 255),
        "e": (44, 78, 52, 255),
        "E": (96, 146, 90, 255),
        "v": (152, 198, 124, 255),
        "T": (156, 102, 76, 255),
        "S": (218, 166, 126, 255),
        "s": (248, 208, 166, 255),
        "p": (236, 138, 128, 255),
        "W": (140, 128, 114, 255),
        "w": (216, 206, 188, 255),
        "c": (246, 238, 222, 255),
        "C": (255, 252, 242, 255),
        "R": (118, 44, 34, 255),
        "r": (178, 76, 52, 255),
        "o": (216, 106, 72, 255),
        "O": (244, 148, 102, 255),
        "y": (232, 186, 86, 255),
        "n": (92, 60, 42, 255),
        "N": (146, 104, 70, 255),
    }
    idle = [
        "....................",
        "......KKKKKK........",
        "....KKhHGGHhKK......",
        "...KeEvvEEvEeKK.....",
        "..KevEHHGGHHEevK....",
        "..KhHHhhhhhhHHhK....",
        "..KhHhhsssshhhkK....",
        "..KhSssssssssSkK....",
        "..KhssKssssKssSK....",
        "..KhpsKssssKspSK....",
        "..KhTsssSSsssTkK....",
        "...KKTsshhssTKK.....",
        "....KKThhhKTKK......",
        "....WWCCOOooRR......",
        "...WCCcOOooRorR.....",
        "...WCccOoorRorR.....",
        "..TsWccOorRorrTs....",
        "..STWcyOorRorRST....",
        "...WWccOoorRorR.....",
        "...WwccOOoororR.....",
        "...WwwccOoorrrR.....",
        "...WwwwccoorrRR.....",
        "....WWwwwwwWWW......",
        ".....nNN..nNN.......",
        ".....nnn..nnn.......",
        "....................",
    ]
    breathe = (["...................."] + idle[:14] + idle[15:26])[:26]
    blink = list(idle)
    blink[8] = "..KhssssssssssSK...."
    blink[9] = "..KhpsKKssKKspSK...."
    talk = list(idle)
    talk[10] = "..KhTsssKKsssTkK...."
    talk[15] = "...WCccOoorRorRy...."
    talk[16] = "..TsWccOorRorRsO...."
    talk[17] = "..STWcyOorRorRTo...."

    frames = []
    for f in (idle, breathe, blink, talk):
        b = paint_grid(f, pal, 20, 26)
        # Subtle grounding shadow under sandals
        for sx in range(4, 16):
            if b[24, sx, 3] == 0:
                blend_px(b, sx, 24, (24, 18, 28, 95))
            blend_px(b, sx, 25, (24, 18, 28, 105))
        frames.append(b)
    return np.concatenate(frames, axis=1)


def build_zhaohun_sheet() -> np.ndarray:
    """20x26 x 4 frames: Song Dynasty scholar-monk chibi in jade-celadon robes & scholar cap."""
    pal = {
        "K": (28, 24, 38, 255),
        "k": (44, 40, 56, 255),
        "h": (66, 62, 82, 255),
        "H": (104, 100, 124, 255),
        "G": (146, 144, 166, 255),
        "T": (152, 100, 76, 255),
        "S": (218, 168, 128, 255),
        "s": (248, 212, 172, 255),
        "p": (236, 140, 134, 255),
        "D": (34, 62, 58, 255),
        "d": (58, 102, 92, 255),
        "b": (90, 148, 130, 255),
        "B": (132, 192, 168, 255),
        "L": (182, 226, 204, 255),
        "w": (246, 240, 224, 255),
        "W": (198, 192, 176, 255),
        "O": (134, 86, 36, 255),
        "y": (228, 174, 76, 255),
        "Y": (252, 218, 126, 255),
        "n": (46, 42, 48, 255),
        "N": (86, 82, 92, 255),
    }
    idle = [
        "....................",
        "......KKKKKK........",
        ".....KhHGGHhK.......",
        "....KKhHHHHhKK......",
        "..KKkhhhhhhhhkKK....",
        "..KkkhkkkkkkhkkK....",
        "...KhsssssssskK.....",
        "...KhsSssssSskK.....",
        "...KhssKssKssSK.....",
        "...KhpsKssKspSK.....",
        "...KhTssSSssTkK.....",
        "....KKTssssTKK......",
        ".....KKTTTTKK.......",
        "....DLBbwWbBLD......",
        "...DLBbwwWbbbdD.....",
        "..DLBbbbwWbbbbdD....",
        "..DLBbbOYYybbbdD....",
        "..TsBbbOyyObbbST....",
        "..DLBbbbyybbbbdD....",
        "...DLBbbbybbbbdD....",
        "...DdBbbbybbbbdD....",
        "...DddbbbbbbdddD....",
        "....DDdddddddDD.....",
        ".....nNN..nNN.......",
        ".....nnn..nnn.......",
        "....................",
    ]
    breathe = (["...................."] + idle[:14] + idle[15:26])[:26]
    blink = list(idle)
    blink[8] = "...KhssssssssSK....."
    blink[9] = "...KhpsKKsKKpSK....."
    talk = list(idle)
    talk[10] = "...KhTssKKssTkK....."
    talk[16] = "..TsBbbOYYybbbdD...."
    talk[17] = "..DLBbbOyyObbbST...."

    frames = []
    for f in (idle, breathe, blink, talk):
        b = paint_grid(f, pal, 20, 26)
        for sx in range(4, 16):
            if b[24, sx, 3] == 0:
                blend_px(b, sx, 24, (20, 26, 28, 95))
            blend_px(b, sx, 25, (20, 26, 28, 105))
        frames.append(b)
    return np.concatenate(frames, axis=1)


def build_virgilio_sheet() -> np.ndarray:
    """20x26 x 4 frames: Florentine poet chibi in crimson hood, laurel, holding open book."""
    pal = {
        "K": (36, 22, 34, 255),
        "q": (106, 26, 36, 255),
        "Q": (162, 42, 52, 255),
        "r": (206, 66, 66, 255),
        "R": (238, 114, 98, 255),
        "e": (46, 86, 54, 255),
        "E": (104, 158, 92, 255),
        "v": (160, 210, 128, 255),
        "T": (154, 100, 76, 255),
        "S": (218, 166, 128, 255),
        "s": (248, 210, 170, 255),
        "p": (236, 136, 128, 255),
        "w": (252, 246, 230, 255),
        "W": (214, 202, 178, 255),
        "u": (98, 62, 38, 255),
        "y": (238, 192, 92, 255),
        "n": (66, 44, 34, 255),
        "N": (118, 82, 56, 255),
    }
    idle = [
        "....................",
        "......qqqqqq........",
        "....qqrRRRRrqq......",
        "...qeEvvEEvEeqq.....",
        "..qevErrrrRReevq....",
        "..qrRrrrrrrrrQQq....",
        "..qrRsssssssrQQq....",
        "..qrSsssssssSQQq....",
        "..qrssKssssKssQq....",
        "..qrpsKssssKspQq....",
        "..qrTsssSSsssTQq....",
        "...qqTssssssTqq.....",
        "....qqrTTTTQqq......",
        "...qRRrrrrrrQQq.....",
        "..qRRrrrrrrrrQQq....",
        "..qRruwwyywwurQq....",
        "..qTsuwwWWwwusTq....",
        "..qRruwwWWwwurQq....",
        "..qRruuuuuuuurQq....",
        "...qRrrrrrrrrQq.....",
        "...qQrrrrrrrrQq.....",
        "...qQQrrrrrrQQq.....",
        "....qqQQQQQQqq......",
        ".....nNN..nNN.......",
        ".....nnn..nnn.......",
        "....................",
    ]
    breathe = (["...................."] + idle[:14] + idle[15:26])[:26]
    blink = list(idle)
    blink[8] = "..qrssssssssssQq...."
    blink[9] = "..qrpsKKssKKspQq...."
    talk = list(idle)
    talk[15] = "..qRruwWyywwurQq...."
    talk[16] = "..qTsuwwyyWwusTq...."

    frames = []
    for f in (idle, breathe, blink, talk):
        b = paint_grid(f, pal, 20, 26)
        for sx in range(4, 16):
            if b[24, sx, 3] == 0:
                blend_px(b, sx, 24, (24, 18, 28, 95))
            blend_px(b, sx, 25, (24, 18, 28, 105))
        frames.append(b)
    return np.concatenate(frames, axis=1)


def build_owl_sheet() -> np.ndarray:
    """14x14 x 4 frames: Tiny Ghibli Shrine-Keeper owl perched on the 5-Gate roof."""
    pal = {
        "K": (42, 34, 48, 255),
        "d": (92, 78, 86, 255),
        "m": (146, 128, 126, 255),
        "l": (198, 182, 168, 255),
        "w": (244, 236, 218, 255),
        "Y": (254, 216, 98, 255),
        "o": (224, 146, 62, 255),
    }
    idle = [
        "..............",
        "...KK....KK...",
        "..KmlKKKKlmK..",
        "..KmllllllmK..",
        "..KlwYwKwYlK..",
        "..KlwwKowwlK..",
        "..KmmwwwwmmK..",
        "..KdmlwwlmdK..",
        "..KdmwwwwmdK..",
        "..KddmwwmddK..",
        "...KKddddKK...",
        "....Ko..oK....",
        "..............",
        "..............",
    ]
    blink = list(idle)
    blink[4] = "..KlKKKKKKlK.."
    puff = [".............."] + idle[0:11] + [idle[11], ".............."]
    hoot = list(idle)
    hoot[5] = "..KlwwKoKwlK.."
    hoot[6] = "..KmmwKowmmK.."
    frames = [paint_grid(f, pal, 14, 14) for f in (idle, puff, blink, hoot)]
    return np.concatenate(frames, axis=1)


def build_table_scroll_sheet() -> np.ndarray:
    """48x28 x 4 frames: Warm cedar table, glowing Shared Shrine Scroll, cinnabar seal & flickering lamp."""
    frames = []
    wood_ramp = [(66, 40, 26), (112, 68, 42), (156, 102, 62), (200, 144, 92)]
    for fi in range(4):
        buf = np.zeros((28, 48, 4), dtype=np.uint8)
        fill_ellipse(buf, 24, 23.5, 22, 4.2, lambda x, y, nx, ny: (16, 18, 30, 130))
        for lx in (6, 38):
            fill_rect(buf, lx, 16, 4, 8, (88, 52, 32, 255))
            fill_rect(buf, lx + 1, 16, 2, 7, (134, 84, 52, 255))
            blend_px(buf, lx, 24, (48, 28, 20, 255))
            blend_px(buf, lx + 3, 24, (48, 28, 20, 255))
        fill_rect(buf, 3, 11, 42, 7, (58, 34, 22, 255))
        for y in range(12, 17):
            for x in range(4, 44):
                t = 0.78 - 0.10 * (y - 12) + (h_noise(x, y, 7) - 0.5) * 0.12
                blend_px(buf, x, y, ramp_col(wood_ramp, t))
        fill_rect(buf, 4, 17, 40, 2, (92, 54, 34, 255))

        # Unrolled glowing Shared Shrine Scroll
        fill_rect(buf, 11, 11, 26, 6, (94, 78, 58, 255))
        fill_rect(buf, 12, 11, 24, 5, (250, 242, 218, 255))
        fill_rect(buf, 12, 11, 24, 1, (255, 252, 240, 255))
        for rx in (10, 36):
            fill_rect(buf, rx, 10, 2, 7, (120, 74, 42, 255))
            blend_px(buf, rx, 10, (194, 142, 86, 255))
        for ix in (15, 16, 18, 19, 20, 23, 24, 26):
            blend_px(buf, ix, 13, (88, 76, 66, 255))
        for ix in (15, 17, 18, 21, 22, 25):
            blend_px(buf, ix, 14, (112, 98, 84, 255))
        fill_rect(buf, 31, 13, 2, 2, (196, 48, 52, 255))

        # Terracotta kylix (left) + steaming celadon teacup (right)
        fill_rect(buf, 6, 11, 3, 3, (196, 94, 62, 255))
        blend_px(buf, 7, 11, (242, 162, 114, 255))
        fill_rect(buf, 39, 11, 3, 3, (110, 166, 146, 255))
        blend_px(buf, 40, 11, (186, 228, 208, 255))
        sy = 9 - (fi % 3)
        sx = 40 + (1 if fi in (1, 2) else 0)
        blend_px(buf, sx, sy, (230, 242, 246, 165))
        blend_px(buf, 40 + (0 if fi % 2 == 0 else 1), sy - 2, (230, 242, 246, 105))

        # Flickering brass oil lamp with crisp pixel halo
        fill_rect(buf, 22, 8, 4, 3, (148, 98, 46, 255))
        fill_rect(buf, 23, 8, 2, 2, (222, 172, 84, 255))
        fx = 23 + (1 if fi in (1, 3) else 0)
        fh = 3 if fi in (0, 2) else 2
        glow_r = 9.0 + (1.0 if fi in (0, 2) else -0.5)
        fill_ellipse(
            buf, 24, 7, glow_r, glow_r * 0.72,
            lambda x, y, nx, ny: (255, 204, 100, 56 if math.hypot(nx, ny) < 0.65 else (26 if (x + y) % 2 == 0 else 0)),
        )
        fill_rect(buf, 23, 8 - fh, 2, fh, (254, 156, 48, 255))
        blend_px(buf, fx, 7 - (1 if fh == 3 else 0), (255, 246, 184, 255))
        frames.append(buf)
    return np.concatenate(frames, axis=1)


# ---------------------------------------------------------------------------
# Painterly Pixel-Art Foliage & Crisp Ghibli Cloud Helpers
# ---------------------------------------------------------------------------

def draw_pixel_cloud(buf: np.ndarray, cx: int, cy: int, lobes: list[tuple[int, int, int, int]]) -> None:
    """Crisp Ghibli twilight pixel cloud (zero muddy blur — clean stepped highlight + body + shadow)."""
    mask = np.zeros((H, W), dtype=bool)
    for dx, dy, rx, ry in lobes:
        for y in range(cy + dy - ry, cy + dy + ry + 1):
            for x in range(cx + dx - rx, cx + dx + rx + 1):
                if 0 <= x < W and 0 <= y < H:
                    if ((x - (cx + dx)) / max(1, rx)) ** 2 + ((y - (cy + dy)) / max(1, ry)) ** 2 <= 1.0:
                        mask[y, x] = True
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return
    ymin, ymax = ys.min(), ys.max()
    for y, x in zip(ys, xs):
        t = (y - ymin) / max(1, ymax - ymin)
        if t < 0.28:
            c = (164, 162, 198, 175)
        elif t < 0.68:
            c = (118, 120, 160, 165)
        else:
            c = (78, 84, 124, 155)
        blend_px(buf, int(x), int(y), c)


def draw_leafy_bough(buf: np.ndarray, puffs: list[tuple[float, float, float, float]], ramp: list[tuple[int, int, int]], seed: int) -> None:
    """Organic multi-puff Ghibli pixel foliage cluster with scalloped leaf edge & dappled moonlight."""
    # Compute bounding box
    x0 = max(0, int(min(p[0] - p[2] for p in puffs) - 2))
    x1 = min(W - 1, int(max(p[0] + p[2] for p in puffs) + 2))
    y0 = max(0, int(min(p[1] - p[3] for p in puffs) - 2))
    y1 = min(H - 1, int(max(p[1] + p[3] for p in puffs) + 2))
    cy_avg = sum(p[1] for p in puffs) / len(puffs)
    cx_avg = sum(p[0] for p in puffs) / len(puffs)

    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.float32)
    mask[:] = 9.0
    for px, py, rx, ry in puffs:
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                nx = (x - px) / max(1.0, rx)
                ny = (y - py) / max(1.0, ry)
                # Scalloped pixel leaf teeth
                tooth = (h_noise(x // 2, y // 2, seed) - 0.5) * 0.34
                d = nx * nx + ny * ny + tooth
                if d < mask[y - y0, x - x0]:
                    mask[y - y0, x - x0] = d

    inside = mask <= 1.0
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            iy, ix = y - y0, x - x0
            if not inside[iy, ix]:
                continue
            # Check 4-neighbor boundary for crisp 1px dark leaf outline
            edge = (
                iy == 0 or iy == y1 - y0 or ix == 0 or ix == x1 - x0
                or not inside[iy - 1, ix] or not inside[iy + 1, ix]
                or not inside[iy, ix - 1] or not inside[iy, ix + 1]
            )
            if edge:
                blend_px(buf, x, y, (*ramp[0], 255))
                continue
            # Organic clumped leaf-pad shading (bright upper-left rim, cozy deep underside)
            nx = (x - cx_avg) / 26.0
            ny = (y - cy_avg) / 18.0
            dapple = 0.24 if h_noise(x // 2, y // 2, seed + 19) > 0.66 else (-0.12 if h_noise(x, y, seed + 23) < 0.24 else 0.0)
            lit = 0.52 - 0.26 * nx - 0.44 * ny + dapple
            # Quantize softly into 4 crisp GBA shade steps!
            step = int(max(0, min(len(ramp) - 1, round(lit * (len(ramp) - 1)))))
            blend_px(buf, x, y, (*ramp[step], 255))


def build_background() -> np.ndarray:
    buf = np.zeros((H, W, 4), dtype=np.uint8)

    # 1. Warm Ghibli Twilight Indigo-to-Rose-Dusk Sky
    sky_stops = [
        (22, 28, 56),
        (34, 46, 82),
        (56, 68, 110),
        (94, 92, 134),
        (140, 116, 142),
    ]
    for y in range(96):
        t = y / 95.0
        for x in range(W):
            dith = 0.018 if ((x + y) % 2 == 0) else -0.018
            buf[y, x] = ramp_col(sky_stops, t + dith)

    # Crisp Ghibli pixel clouds
    draw_pixel_cloud(buf, 84, 30, [(-12, 2, 12, 3), (0, 0, 15, 4), (14, 2, 11, 3)])
    draw_pixel_cloud(buf, 244, 24, [(-14, 2, 12, 3), (0, 0, 16, 4), (13, 1, 10, 3)])

    # Glowing Pixel Crescent Moon + dithered ring
    mx, my = 66, 24
    for y in range(my - 14, my + 15):
        for x in range(mx - 14, mx + 15):
            d = math.hypot(x - mx, y - my)
            if 8.2 < d <= 13.5 and (x + y) % 2 == 0:
                blend_px(buf, x, y, (255, 242, 186, 42 if d < 10.5 else 20))
    for y in range(my - 10, my + 11):
        for x in range(mx - 10, mx + 11):
            d1 = math.hypot(x - mx, y - my)
            d2 = math.hypot(x - (mx + 4.0), y - (my - 1.5))
            if d1 <= 8.2 and d2 >= 6.8:
                blend_px(buf, x, y, (255, 248, 212, 255) if d1 < 7.0 else (240, 212, 142, 255))

    # 2. Distant Layered Mountain Silhouettes + Cozy Hillside Treeline behind the garden wall!
    for x in range(W):
        y_far = int(72 - 16 * math.exp(-((x - 246) / 54.0) ** 2) - 11 * math.exp(-((x - 74) / 68.0) ** 2) + 2.5 * math.sin(x * 0.045))
        for y in range(max(0, y_far), 100):
            t = (y - y_far) / 28.0
            blend_px(buf, x, y, lerp_col((58, 66, 102), (44, 52, 82), t))
        y_mid = int(83 - 10 * math.exp(-((x - 42) / 52.0) ** 2) - 12 * math.exp(-((x - 282) / 58.0) ** 2) + 2 * math.sin(x * 0.08 + 1.2))
        for y in range(max(0, y_mid), 106):
            t = (y - y_mid) / 24.0
            blend_px(buf, x, y, lerp_col((38, 56, 68), (28, 44, 52), t))

    # Rolling Ghibli garden hedge & bamboo/cypress silhouettes tucking naturally behind the stone wall!
    hedge_ramp = [(20, 38, 38), (32, 58, 50), (48, 82, 62), (72, 108, 76)]
    for hx, hy, hrx, hry, sd in [
        (36, 90, 22, 9, 301), (66, 89, 18, 8, 302), (96, 88, 17, 10, 303),
        (224, 88, 18, 10, 304), (254, 89, 20, 9, 305), (284, 90, 22, 9, 306),
    ]:
        draw_leafy_bough(buf, [(hx, hy, hrx, hry), (hx - 7, hy + 2, hrx * 0.65, hry * 0.7), (hx + 7, hy + 2, hrx * 0.65, hry * 0.7)], hedge_ramp, sd)

    # 3. Cozy Hillside Meadow & Grass (y = 94..180)
    grass_ramp = [(32, 54, 46), (48, 82, 62), (68, 112, 76), (98, 144, 92)]
    for y in range(94, H):
        for x in range(W):
            n = h_noise(x // 2, y // 2, 21) * 0.35 + h_noise(x, y, 29) * 0.18
            t = 0.24 + 0.32 * ((y - 94) / 86.0) + n
            buf[y, x] = ramp_col(grass_ramp, t)

    # Low mossy stone garden wall (y = 93..106)
    stone_ramp = [(54, 56, 68), (94, 96, 108), (138, 138, 146), (186, 182, 178)]
    for y in range(93, 106):
        for x in range(18, 302):
            if 106 <= x <= 214:
                continue
            row_i = (y - 93) // 4
            if (y - 93) % 4 == 0 or ((x + row_i * 6) % 12) == 0:
                blend_px(buf, x, y, (46, 48, 58, 255))
            else:
                st_t = 0.42 + 0.24 * (1.0 - (y - 93) / 13.0) + (h_noise(x // 4, y // 4, 33) - 0.5) * 0.25
                blend_px(buf, x, y, ramp_col(stone_ramp, st_t))
        for mx0 in (28, 56, 86, 224, 258, 286):
            if y in (93, 94, 95):
                for dx in range(-4, 5):
                    if h_noise(mx0 + dx, y, 41) > 0.35:
                        blend_px(buf, mx0 + dx, y, (92, 142, 86, 255) if y == 93 else (58, 102, 66, 255))

    # Moonlit cobblestone courtyard terrace
    tile_ramp = [(74, 70, 74), (118, 110, 106), (158, 146, 134), (198, 182, 158)]
    for y in range(104, 166):
        for x in range(46, 274):
            nx = (x - 160) / 112.0
            ny = (y - 134) / 31.0
            d = nx * nx + ny * ny
            if d > 1.0:
                continue
            if d > 0.93:
                blend_px(buf, x, y, (68, 64, 68, 255))
                continue
            row_i = (y - 104) // 6
            warmth = max(0.0, 1.0 - math.hypot((x - 160) / 76.0, (y - 128) / 26.0))
            if (y - 104) % 6 == 0 or ((x + row_i * 5) % 11) == 0:
                blend_px(buf, x, y, lerp_col((54, 52, 60), (96, 76, 56), warmth * 0.7))
            else:
                bt = 0.34 + 0.36 * warmth + (h_noise(x // 6, y // 4, 51) - 0.5) * 0.24
                c = ramp_col(tile_ramp, bt)
                if warmth > 0.15:
                    c = lerp_col(c[:3], (244, 194, 112), warmth * 0.36)
                blend_px(buf, x, y, c)

    # Stepping stones in front
    for sx, sy, srx, sry in [(160, 167, 10, 3.2), (176, 172, 9, 3.0), (144, 172, 8, 2.8)]:
        fill_ellipse(buf, sx, sy, srx, sry, lambda x, y, nx, ny: (146, 138, 126, 255) if nx * nx + ny * ny < 0.72 else (70, 66, 68, 255))

    # 4. Cozy Wooden 5-Gate Shrine Pavilion with Upturned Ghibli Tiled Eaves!
    fill_rect(buf, 108, 99, 104, 8, (60, 58, 68, 255))
    fill_rect(buf, 110, 100, 100, 5, (148, 144, 146, 255))
    fill_rect(buf, 110, 100, 100, 2, (194, 188, 182, 255))
    fill_rect(buf, 116, 72, 88, 28, (54, 42, 48, 255))
    fill_rect(buf, 120, 75, 80, 24, (98, 74, 58, 255))
    # Warm softly glowing inner shoji window
    for y in range(78, 96):
        for x in range(142, 178):
            wt = 1.0 - abs(x - 160) / 24.0
            blend_px(buf, x, y, lerp_col((188, 122, 58), (250, 210, 128), wt * 0.85))
    for lx in (150, 160, 170):
        fill_rect(buf, lx, 78, 1, 18, (88, 56, 38, 255))
    for ly in (84, 90):
        fill_rect(buf, 142, ly, 36, 1, (88, 56, 38, 255))

    # 4 vermilion-cedar pillars
    for px0 in (115, 138, 178, 200):
        fill_rect(buf, px0, 68, 5, 32, (74, 34, 28, 255))
        fill_rect(buf, px0 + 1, 69, 3, 30, (146, 62, 44, 255))
        fill_rect(buf, px0 + 1, 69, 1, 30, (194, 94, 64, 255))
    fill_rect(buf, 106, 67, 108, 5, (70, 40, 28, 255))
    fill_rect(buf, 108, 68, 104, 3, (148, 94, 58, 255))

    # Concave sweeping Ghibli shrine roof with gracefully upturned corner eaves!
    roof_ramp = [(36, 44, 62), (58, 72, 94), (86, 104, 126), (126, 146, 168)]
    for y in range(47, 68):
        prog = (y - 47) / 20.0
        half_w = int(34 + prog * 28 + (prog ** 2.6) * 10)
        for x in range(160 - half_w, 160 + half_w + 1):
            # Subtle upward curve right at the outer tips of the eaves
            dist_edge = abs(x - 160) / max(1, half_w)
            lift = int(2 * max(0.0, (dist_edge - 0.80) / 0.20) ** 1.4) if prog > 0.72 else 0
            ry = y - lift
            rib = 0.14 if (x % 5 == 0) else (-0.06 if (x % 5 == 2) else 0.0)
            t = 0.72 - prog * 0.42 - ((x - 160) / max(1, half_w)) * 0.16 + rib
            if y == 47 or y == 67 or x in (160 - half_w, 160 + half_w):
                blend_px(buf, x, ry, (30, 34, 48, 255))
            else:
                blend_px(buf, x, ry, ramp_col(roof_ramp, t))
    fill_rect(buf, 124, 45, 72, 3, (112, 82, 48, 255))
    fill_rect(buf, 126, 46, 68, 1, (220, 182, 110, 255))
    for fx in (122, 196):
        fill_rect(buf, fx, 43, 3, 4, (198, 156, 86, 255))
    # Shrine name plaque under center beam
    fill_rect(buf, 154, 68, 12, 6, (54, 34, 26, 255))
    fill_rect(buf, 155, 69, 10, 4, (224, 180, 96, 255))

    # 5. Woven Cushions for Eidolon (West) and Zhaohun (East)
    fill_ellipse(buf, 114, 134, 15, 6.5, lambda x, y, nx, ny: (92, 44, 34, 255) if nx * nx + ny * ny > 0.76 else lerp_col((184, 86, 56), (232, 138, 86), 0.5 - 0.5 * ny))
    fill_ellipse(buf, 206, 134, 15, 6.5, lambda x, y, nx, ny: (38, 62, 58, 255) if nx * nx + ny * ny > 0.76 else lerp_col((78, 126, 110), (132, 186, 160), 0.5 - 0.5 * ny))

    # 6. Garden Stone Water Basin (Right) + Glowing Stone Lantern (Left)
    fill_ellipse(buf, 258, 141, 14, 6.5, lambda x, y, nx, ny: (62, 64, 74, 255) if nx * nx + ny * ny > 0.72 else (136, 136, 144, 255))
    fill_ellipse(buf, 258, 139, 10, 4.2, lambda x, y, nx, ny: lerp_col((58, 112, 136), (144, 204, 224), 0.55 - 0.45 * nx))
    fill_rect(buf, 266, 133, 8, 2, (98, 142, 74, 255))
    fill_rect(buf, 272, 129, 2, 12, (74, 114, 58, 255))

    fill_rect(buf, 59, 124, 7, 13, (96, 94, 102, 255))
    fill_rect(buf, 57, 117, 11, 7, (124, 120, 126, 255))
    fill_rect(buf, 59, 118, 7, 5, (254, 212, 116, 255))
    fill_rect(buf, 55, 114, 15, 3, (76, 74, 84, 255))
    fill_rect(buf, 58, 112, 9, 2, (118, 116, 124, 255))
    fill_ellipse(buf, 62, 120, 16, 12, lambda x, y, nx, ny: (255, 200, 96, 38 if math.hypot(nx, ny) < 0.65 else (18 if (x + y) % 2 == 0 else 0)))

    # 7. Cozy Stone Garden Bench for Virgilio
    fill_ellipse(buf, 232, 165, 20, 4, lambda x, y, nx, ny: (20, 32, 28, 120))
    fill_rect(buf, 214, 158, 36, 7, (62, 58, 66, 255))
    fill_rect(buf, 215, 156, 34, 4, (166, 158, 148, 255))
    fill_rect(buf, 215, 156, 34, 1, (210, 200, 184, 255))
    fill_rect(buf, 218, 160, 5, 6, (108, 102, 104, 255))
    fill_rect(buf, 241, 160, 5, 6, (108, 102, 104, 255))

    # 8. Organic Branching Tree Trunks with Ground Shadows & Flared Roots!
    bark_ramp = [(46, 34, 30), (86, 66, 54), (124, 96, 76), (160, 128, 100)]
    # Ground cast shadows under trees
    fill_ellipse(buf, 28, 134, 24, 7, lambda x, y, nx, ny: (18, 34, 30, 110))
    fill_ellipse(buf, 290, 133, 24, 7, lambda x, y, nx, ny: (18, 34, 30, 110))

    # Left gnarled Olive trunk + two real forking limbs + root flares
    for y in range(74, 134):
        cx_t = 24 + 3.5 * math.sin((y - 74) * 0.065)
        flare = 4.5 * max(0.0, (y - 118) / 16.0) ** 1.6
        w_t = 4.5 + (y - 74) * 0.045 + flare
        for x in range(int(cx_t - w_t), int(cx_t + w_t + 1)):
            nx = (x - cx_t) / max(1.0, w_t)
            if abs(nx) > 0.88:
                blend_px(buf, x, y, (*bark_ramp[0], 255))
            else:
                blend_px(buf, x, y, ramp_col(bark_ramp, 0.56 - 0.44 * nx + (h_noise(x, y, 71) - 0.5) * 0.16))
    draw_thick_line(buf, 24, 80, 12, 58, 3.2, lambda x, y, nx, t: ramp_col(bark_ramp, 0.52 - 0.4 * nx))
    draw_thick_line(buf, 26, 78, 48, 62, 3.0, lambda x, y, nx, t: ramp_col(bark_ramp, 0.52 - 0.4 * nx))

    # Right sculpted Song Pine trunk + sweeping limbs + root flares
    for y in range(70, 133):
        cx_t = 294 - 4.5 * math.sin((y - 70) * 0.06)
        flare = 4.5 * max(0.0, (y - 117) / 16.0) ** 1.6
        w_t = 4.2 + (y - 70) * 0.045 + flare
        for x in range(int(cx_t - w_t), int(cx_t + w_t + 1)):
            nx = (x - cx_t) / max(1.0, w_t)
            if abs(nx) > 0.88:
                blend_px(buf, x, y, (*bark_ramp[0], 255))
            else:
                blend_px(buf, x, y, ramp_col(bark_ramp, 0.46 - 0.44 * nx + (h_noise(x, y, 73) - 0.5) * 0.16))
    draw_thick_line(buf, 294, 76, 268, 60, 2.8, lambda x, y, nx, t: ramp_col(bark_ramp, 0.48 - 0.4 * nx))
    draw_thick_line(buf, 296, 74, 304, 52, 2.6, lambda x, y, nx, t: ramp_col(bark_ramp, 0.48 - 0.4 * nx))

    # 9. Cozy Foreground Leafy Bushes & Night Wildflowers
    bush_ramp = [(24, 48, 40), (42, 78, 56), (68, 114, 74), (112, 160, 96)]
    draw_leafy_bough(buf, [(14, 158, 16, 11), (28, 164, 14, 9), (44, 170, 15, 9)], bush_ramp, 81)
    draw_leafy_bough(buf, [(302, 160, 17, 11), (286, 166, 15, 9), (272, 172, 14, 8)], bush_ramp, 83)
    for fx, fy, fc in [
        (14, 155, (252, 224, 136, 255)), (27, 162, (244, 158, 160, 255)), (44, 168, (252, 228, 150, 255)),
        (285, 166, (244, 158, 160, 255)), (300, 158, (252, 224, 136, 255)), (76, 158, (236, 240, 210, 255)),
    ]:
        blend_px(buf, fx, fy, fc)
        blend_px(buf, fx + 1, fy, fc)
        blend_px(buf, fx, fy + 1, fc)

    return buf


def build_foliage_strip() -> np.ndarray:
    """4 frames of organic scalloped Ghibli olive & pine canopies swaying gently in the night breeze."""
    olive_ramp = [(32, 54, 46), (58, 94, 74), (94, 136, 104), (140, 180, 136)]
    pine_ramp = [(22, 44, 42), (38, 72, 64), (62, 108, 88), (98, 148, 114)]
    frames = []
    offsets = [0, 1, 0, -1]
    for fi, dx in enumerate(offsets):
        buf = np.zeros((H, W, 4), dtype=np.uint8)
        d2 = dx if fi % 2 else 0
        # Multi-puff natural Olive crown (left)
        draw_leafy_bough(
            buf,
            [
                (14 + dx, 54, 20, 12),
                (30 + d2, 40, 20, 12),
                (48 + dx, 56, 18, 11),
                (62 + dx, 47, 13, 9),
                (22 + dx, 63, 15, 9),
            ],
            olive_ramp,
            101,
        )
        # Multi-tier sculpted Song Pine crown (right)
        draw_leafy_bough(
            buf,
            [
                (298 - dx, 48, 22, 11),
                (282 - d2, 36, 19, 10),
                (264 - dx, 58, 18, 9),
                (252 - dx, 47, 13, 8),
                (308 - dx, 59, 14, 8),
            ],
            pine_ramp,
            201,
        )
        frames.append(buf)
    return np.concatenate(frames, axis=1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bg = build_background()
    foliage = build_foliage_strip()
    eid = build_eidolon_sheet()
    zh = build_zhaohun_sheet()
    virg = build_virgilio_sheet()
    owl = build_owl_sheet()
    tbl = build_table_scroll_sheet()

    Image.fromarray(bg, "RGBA").save(OUT_DIR / "bg_shrine.png")
    Image.fromarray(foliage, "RGBA").save(OUT_DIR / "foliage_frames.png")
    Image.fromarray(eid, "RGBA").save(OUT_DIR / "eidolon.png")
    Image.fromarray(zh, "RGBA").save(OUT_DIR / "zhaohun.png")
    Image.fromarray(virg, "RGBA").save(OUT_DIR / "virgilio.png")
    Image.fromarray(owl, "RGBA").save(OUT_DIR / "owl.png")
    Image.fromarray(tbl, "RGBA").save(OUT_DIR / "table_scroll.png")

    comp = bg.copy()
    blit(comp, foliage[:, :W], 0, 0)
    # Twinkling stars preview
    for sx, sy in [(22, 16), (112, 14), (142, 24), (196, 16), (222, 32), (288, 14), (168, 12)]:
        blend_px(comp, sx, sy, (255, 248, 214, 220))
    # 5 glowing gate lanterns under eaves
    for gi in range(5):
        lx = 126 + gi * 17
        fill_rect(comp, lx, 72, 1, 3, (62, 46, 38, 255))
        fill_rect(comp, lx - 2, 75, 5, 6, (254, 198, 96, 255))
        fill_rect(comp, lx - 1, 76, 3, 4, (255, 240, 174, 255))
    blit(comp, owl[:, :14], 153, 35)
    blit(comp, eid[:, :20], 104, 111)
    blit(comp, zh[:, :20], 196, 111)
    blit(comp, tbl[:, :48], 136, 115)
    blit(comp, virg[:, :20], 222, 132)

    img_3x = Image.fromarray(comp, "RGBA").resize((W * 3, H * 3), Image.Resampling.NEAREST)
    img_3x.save(OUT_DIR / "preview_3x.png")
    print(f"Wrote Pass-2 Ghibli pixel-art Shrine assets -> {OUT_DIR}")


if __name__ == "__main__":
    main()
