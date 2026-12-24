#!/usr/bin/env python3
"""Build the 2004 GBA Pokémon-Emerald-grade 5-Zone Walkable Symposion World Map (768x432)
plus 6 animated 4-frame visitor sprites (`guest_*.png`) and `world_map.json`.

Five interconnected historical & poetic areas (all connected by mossy stone paths & wooden bridges):
  1. `shrine_courtyard`  (Center)     — Celestial Tea-Observatory, Shinto hall, 5 lanterns, Scroll Table
  2. `athens_terrace`    (North-West) — Attic Doric colonnade, olive grove, red-figure amphorae, Stoa Stele
  3. `song_pavilion`     (North-East) — Jade bamboo grove, arched stone bridge, Song celadon pavilion & Stele
  4. `mugen_stage`       (South-West) — Cypress Noh stage (kagami-ita pine), crimson maple grove, stone tōrō
  5. `heart_of_the_lake` (South-East) — Homage to OpenAI EIM-1: misty moonlit lake, lantern-lit wooden
                                        water-terrace, twin-lantern bell tower, floating lanterns & white cranes!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image

OUT_DIR = Path("/Users/daidalos/Development/ordos/site/symposion/world/assets")
PREVIEW_OUT = Path("/Users/daidalos/Development/symposion/pixels/vintage_gba/world_preview_2x.png")

W, H = 768, 432  # 48 x 27 GBA tiles (16x16)
Color = tuple[int, int, int, int]


def px(buf: np.ndarray, x: int, y: int, c: Color) -> None:
    if 0 <= x < buf.shape[1] and 0 <= y < buf.shape[0] and c[3] > 0:
        if c[3] >= 255:
            buf[y, x] = c
        else:
            a = c[3] / 255.0
            dst = buf[y, x].astype(np.float32)
            da = dst[3] / 255.0
            oa = a + da * (1.0 - a)
            if oa > 1e-6:
                buf[y, x, :3] = np.clip(
                    np.round((np.array(c[:3]) * a + dst[:3] * da * (1.0 - a)) / oa), 0, 255
                ).astype(np.uint8)
                buf[y, x, 3] = int(round(oa * 255))


def rect(buf: np.ndarray, x0: int, y0: int, w: int, h: int, c: Color) -> None:
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(buf.shape[1], x0 + w), min(buf.shape[0], y0 + h)
    if x2 <= x1 or y2 <= y1:
        return
    if c[3] >= 255:
        buf[y1:y2, x1:x2] = c
    else:
        for y in range(y1, y2):
            for x in range(x1, x2):
                px(buf, x, y, c)


def outline_rect(buf: np.ndarray, x0: int, y0: int, w: int, h: int, fill: Color, border: Color) -> None:
    rect(buf, x0, y0, w, h, border)
    if w > 2 and h > 2:
        rect(buf, x0 + 1, y0 + 1, w - 2, h - 2, fill)


def circle(buf: np.ndarray, cx: float, cy: float, rx: float, ry: float, col: Color, dither: bool = False) -> None:
    for y in range(int(cy - ry - 1), int(cy + ry + 2)):
        for x in range(int(cx - rx - 1), int(cx + rx + 2)):
            nx = (x - cx) / max(0.5, rx)
            ny = (y - cy) / max(0.5, ry)
            r2 = nx * nx + ny * ny
            if r2 <= 1.0:
                if dither and r2 > 0.72 and (x + y) % 2 == 1:
                    continue
                px(buf, x, y, col)


def draw_flagstones(buf: np.ndarray, x0: int, y0: int, w: int, h: int, base: tuple[int, int, int] = (108, 114, 134), warm: bool = False) -> None:
    """Crisp 2004 GBA tiled flagstone plaza with subtle mortar lines & sunlit highlights."""
    br, bg, bb = base
    rng = np.random.default_rng(x0 * 31 + y0 * 17 + 1867)
    for ty in range(y0, y0 + h, 10):
        row_off = 5 if ((ty - y0) // 10) % 2 else 0
        for tx in range(x0 - row_off, x0 + w, 14):
            sx, sy = max(x0, tx), max(y0, ty)
            ex, ey = min(x0 + w, tx + 14), min(y0 + h, ty + 10)
            if ex - sx < 3 or ey - sy < 3:
                continue
            dv = int(rng.integers(-8, 10))
            wr = 6 if warm else 0
            fill = (max(0, min(255, br + dv + wr)), max(0, min(255, bg + dv + wr // 2)), max(0, min(255, bb + dv)), 255)
            hi = (min(255, fill[0] + 18), min(255, fill[1] + 16), min(255, fill[2] + 12), 255)
            lo = (max(0, fill[0] - 28), max(0, fill[1] - 28), max(0, fill[2] - 22), 255)
            rect(buf, sx, sy, ex - sx, ey - sy, lo)
            rect(buf, sx + 1, sy + 1, max(1, ex - sx - 1), max(1, ey - sy - 1), fill)
            rect(buf, sx + 1, sy + 1, max(1, ex - sx - 2), 1, hi)


def draw_tree_canopy(buf: np.ndarray, cx: int, cy: int, rx: int, ry: int, ramp: list[Color], seed: int = 1) -> None:
    """Layered GBA foliage clusters (dark -> mid -> light -> highlight)."""
    rng = np.random.default_rng(seed)
    # Shadow underneath
    circle(buf, cx, cy + ry - 2, rx * 0.9, ry * 0.45, (18, 22, 40, 120), dither=True)
    # Dark outline base
    circle(buf, cx, cy + 1, rx + 1, ry + 1, ramp[0])
    # Leaf puffs
    offsets = [(-rx * 0.45, 1, 0.58), (rx * 0.42, 1, 0.58), (0, -ry * 0.35, 0.65), (-rx * 0.2, -ry * 0.15, 0.55), (rx * 0.25, -ry * 0.2, 0.55)]
    for dx, dy, sc in offsets:
        circle(buf, cx + dx, cy + dy, rx * sc, ry * sc, ramp[1])
    for dx, dy, sc in offsets:
        circle(buf, cx + dx - 1, cy + dy - 2, rx * sc * 0.72, ry * sc * 0.68, ramp[2])
    for _ in range(max(4, rx // 3)):
        lx = int(cx + rng.integers(-rx // 2, rx // 2 + 1))
        ly = int(cy + rng.integers(-ry // 2, 1))
        rect(buf, lx, ly, 2, 1, ramp[3])


def draw_pine(buf: np.ndarray, cx: int, base_y: int, h: int = 34) -> None:
    rect(buf, cx - 2, base_y - 8, 5, 8, (54, 38, 34, 255))
    rect(buf, cx - 1, base_y - 8, 2, 8, (86, 62, 50, 255))
    tiers = [(0, 14, 10), (-9, 11, 9), (-17, 8, 8), (-24, 5, 6)]
    for dy, rx, ry in tiers:
        ty = base_y - 10 + dy
        circle(buf, cx, ty + 1, rx + 1, ry * 0.6 + 1, (22, 34, 46, 255))
        circle(buf, cx, ty, rx, ry * 0.55, (34, 62, 66, 255))
        circle(buf, cx - 1, ty - 2, rx * 0.72, ry * 0.38, (56, 98, 86, 255))
        rect(buf, cx - rx // 3, ty - 3, max(2, rx // 2), 1, (92, 142, 110, 255))


def draw_bamboo_cluster(buf: np.ndarray, x0: int, y0: int, count: int = 5, h: int = 58) -> None:
    rng = np.random.default_rng(x0 * 13 + y0)
    for i in range(count):
        bx = x0 + i * 7 + int(rng.integers(-1, 2))
        bh = h + int(rng.integers(-8, 10))
        by_top = y0 - bh
        # Stalk outline & jade highlight
        rect(buf, bx - 1, by_top, 4, bh, (24, 48, 42, 255))
        rect(buf, bx, by_top, 2, bh, (56, 128, 92, 255))
        rect(buf, bx, by_top, 1, bh, (108, 186, 126, 255))
        for ny in range(by_top + 6, y0 - 4, 10):
            rect(buf, bx - 1, ny, 4, 1, (26, 56, 46, 255))
            rect(buf, bx, ny - 1, 2, 1, (148, 214, 146, 255))
        # Bamboo leaf tufts
        for ly in (by_top + 2, by_top + 14, by_top + 26):
            side = -1 if (i + ly) % 2 == 0 else 1
            rect(buf, bx + side * 2, ly, 5, 2, (42, 102, 74, 255))
            rect(buf, bx + side * 3, ly - 1, 4, 1, (112, 186, 118, 255))


def draw_lantern(buf: np.ndarray, cx: int, cy: int, warm_red: bool = False) -> None:
    """Small glowing GBA shrine/lake lantern."""
    halo = (255, 160, 110, 48) if warm_red else (255, 218, 120, 48)
    circle(buf, cx, cy, 8, 8, halo)
    rect(buf, cx - 2, cy - 5, 5, 1, (48, 28, 26, 255))
    outline_rect(buf, cx - 3, cy - 4, 7, 8, (238, 96, 68, 255) if warm_red else (246, 184, 74, 255), (52, 28, 26, 255))
    rect(buf, cx - 1, cy - 2, 3, 4, (255, 242, 182, 255))
    rect(buf, cx - 2, cy + 4, 5, 1, (48, 28, 26, 255))


def draw_stele(buf: np.ndarray, cx: int, cy: int, accent: Color, label_col: Color) -> None:
    """Interactive inscribed stone tablet / stele landmark."""
    circle(buf, cx, cy + 12, 11, 3, (16, 20, 38, 120), dither=True)
    # Stone pedestal
    outline_rect(buf, cx - 10, cy + 7, 20, 6, (108, 114, 132, 255), (36, 40, 58, 255))
    # Upright inscribed tablet
    outline_rect(buf, cx - 8, cy - 11, 16, 19, (176, 182, 194, 255), (36, 40, 58, 255))
    rect(buf, cx - 6, cy - 9, 12, 2, accent)
    # Miniature carved glyph lines
    for ly in (-4, -1, 2, 5):
        rect(buf, cx - 5, cy + ly, 10, 1, label_col)


def draw_stone_toro(buf: np.ndarray, cx: int, cy: int) -> None:
    circle(buf, cx, cy + 11, 7, 2.5, (16, 20, 38, 110), dither=True)
    outline_rect(buf, cx - 4, cy + 6, 9, 5, (124, 128, 140, 255), (38, 42, 58, 255))
    outline_rect(buf, cx - 2, cy, 5, 7, (138, 142, 154, 255), (38, 42, 58, 255))
    # Lantern fire box
    outline_rect(buf, cx - 4, cy - 6, 9, 7, (250, 204, 104, 255), (42, 38, 52, 255))
    rect(buf, cx - 2, cy - 4, 5, 3, (255, 246, 196, 255))
    # Curved stone cap
    rect(buf, cx - 6, cy - 8, 13, 2, (42, 44, 62, 255))
    rect(buf, cx - 5, cy - 9, 11, 2, (150, 154, 168, 255))
    rect(buf, cx - 2, cy - 11, 5, 2, (172, 176, 190, 255))


def draw_crane(buf: np.ndarray, cx: int, cy: int, wing_up: bool = True) -> None:
    """Tiny graceful white red-crowned crane gliding over Heart of the Lake."""
    outline = (42, 48, 74, 255)
    white = (248, 250, 255, 255)
    shade = (196, 208, 232, 255)
    red = (218, 62, 58, 255)
    # Body
    outline_rect(buf, cx - 4, cy, 9, 3, white, outline)
    # Neck + red crown + beak
    rect(buf, cx + 4, cy - 2, 3, 2, white)
    px(buf, cx + 5, cy - 3, red)
    px(buf, cx + 7, cy - 2, (238, 192, 92, 255))
    # Wings
    if wing_up:
        rect(buf, cx - 3, cy - 4, 5, 4, white)
        rect(buf, cx - 4, cy - 5, 4, 1, outline)
        rect(buf, cx - 2, cy - 2, 3, 2, shade)
    else:
        rect(buf, cx - 3, cy + 2, 5, 3, shade)
        rect(buf, cx - 3, cy + 5, 4, 1, outline)


def build_world_map() -> tuple[np.ndarray, dict]:
    buf = np.zeros((H, W, 4), dtype=np.uint8)

    # 1. Base twilight highland grass meadow + subtle starry top horizon strip
    for y in range(H):
        if y < 54:
            # Twilight indigo sky band with soft horizon gradient
            t = y / 54.0
            c = (
                int(18 + t * 24),
                int(24 + t * 30),
                int(52 + t * 42),
                255,
            )
            buf[y, :] = c
        else:
            # Lush deep Pokémon-Emerald twilight highland meadow
            t = (y - 54) / (H - 54)
            c = (
                int(42 + t * 14),
                int(76 + t * 16),
                int(68 + t * 12),
                255,
            )
            buf[y, :] = c

    # Distant misty blue-indigo mountain ridge along the northern skyline
    for x in range(W):
        h1 = int(48 + 14 * math.sin(x * 0.011) + 7 * math.cos(x * 0.029))
        h2 = int(58 + 10 * math.sin(x * 0.018 + 1.4) + 5 * math.cos(x * 0.041))
        for y in range(max(24, h1), 70):
            px(buf, x, y, (34, 46, 78, 255))
        for y in range(max(34, h2), 74):
            px(buf, x, y, (42, 62, 74, 255))

    # Crisp twilight stars & crescent moon over Heart of the Lake (upper-right sky!)
    rng = np.random.default_rng(1867)
    for _ in range(70):
        sx = int(rng.integers(8, W - 8))
        sy = int(rng.integers(4, 44))
        px(buf, sx, sy, (246, 242, 212, 255) if rng.random() > 0.4 else (188, 204, 240, 255))
    # Crescent moon at (676, 22)
    circle(buf, 676, 22, 9, 9, (254, 238, 168, 255))
    circle(buf, 672, 20, 8, 8, (24, 34, 68, 255))

    # Organic highland grass tufts & wildflower speckles across meadow
    for _ in range(420):
        gx, gy = int(rng.integers(6, W - 6)), int(rng.integers(76, H - 8))
        rect(buf, gx, gy, 2, 1, (62, 108, 82, 255))
        if rng.random() < 0.25:
            px(buf, gx + 1, gy - 1, (86, 138, 98, 255))

    # 2. HEART OF THE LAKE (South-East: x=466..756, y=224..422) — OpenAI EIM-1 tribute!
    # Organic moonlit lake basin
    lake_cx, lake_cy = 616, 330
    for y in range(218, H - 4):
        for x in range(458, W - 4):
            nx = (x - lake_cx) / 154.0
            ny = (y - lake_cy) / 96.0
            wobble = 0.08 * math.sin(x * 0.05) + 0.07 * math.cos(y * 0.06)
            r2 = nx * nx + ny * ny + wobble
            if r2 <= 1.06:
                if r2 > 0.94:
                    # Mossy shore rock edge
                    buf[y, x] = (64, 76, 94, 255) if (x + y) % 2 == 0 else (46, 56, 76, 255)
                else:
                    # Deep twilight-indigo shimmering water
                    band = 1 if (y % 6 == 0 and ((x + y * 3) % 19) < 6) else 0
                    if band:
                        buf[y, x] = (62, 98, 146, 255)
                    else:
                        d = max(0.0, 1.0 - r2)
                        buf[y, x] = (
                            int(24 + d * 18),
                            int(46 + d * 34),
                            int(88 + d * 46),
                            255,
                        )
    # Moon reflection shimmer column on the lake!
    for ry in range(268, 396, 5):
        rw = int(10 + 6 * math.sin(ry * 0.14))
        rect(buf, 676 - rw // 2, ry, rw, 2, (242, 224, 152, 155))
        rect(buf, 676 - rw // 4, ry, rw // 2, 1, (255, 248, 210, 210))

    # Northern stream feeding into Heart of the Lake (passes under Song Bamboo Pavilion bridge!)
    for y in range(74, 246):
        cx_s = int(560 + 26 * math.sin((y - 74) * 0.028))
        sw = 18 if y < 180 else 22
        for x in range(cx_s - sw, cx_s + sw):
            if abs(x - cx_s) >= sw - 2:
                px(buf, x, y, (48, 62, 84, 255))
            else:
                sh = ((x + y * 2) % 13 == 0)
                px(buf, x, y, (88, 134, 178, 255) if sh else (38, 76, 122, 255))

    # 3. CONNECTING MOSSY STONE PATHS (linking all 5 zones cleanly!)
    # Central courtyard plaza
    draw_flagstones(buf, 278, 172, 196, 108, base=(116, 120, 136), warm=True)
    # West path: Courtyard -> Athenian Olive Terrace
    draw_flagstones(buf, 166, 186, 118, 32, base=(126, 124, 130), warm=True)
    # North-East path: Courtyard -> Song Bamboo Pavilion (with arched wooden/stone bridge over stream!)
    draw_flagstones(buf, 466, 174, 166, 30, base=(104, 120, 126))
    # South-West path: Courtyard -> Mugen Noh Maple Stage
    draw_flagstones(buf, 224, 272, 92, 34, base=(110, 112, 128))
    draw_flagstones(buf, 174, 276, 62, 60, base=(110, 112, 128))
    # South-East path: Courtyard -> Heart of the Lake wooden water-terrace
    draw_flagstones(buf, 412, 266, 86, 32, base=(112, 114, 132))

    # 4. ZONE 1 — CELESTIAL TEA-OBSERVATORY (Center: x=278..474, y=82..280)
    # Classic timber Shinto tea-shrine hall with glowing shoji screens + 5 Guardian lanterns
    outline_rect(buf, 304, 106, 144, 62, (92, 62, 48, 255), (34, 24, 26, 255))
    # Sweeping dark slate gable roof
    for ry in range(74, 110):
        inset = max(0, (108 - ry) // 2)
        rect(buf, 294 + inset, ry, 164 - 2 * inset, 1, (56, 54, 72, 255) if ry % 4 else (40, 38, 56, 255))
    rect(buf, 292, 108, 168, 4, (32, 24, 30, 255))
    rect(buf, 312, 73, 128, 3, (132, 126, 144, 255))  # ridge beam
    # Glowing warm shoji windows
    for wx in (314, 346, 382, 414):
        outline_rect(buf, wx, 120, 24, 30, (248, 206, 116, 255), (56, 36, 28, 255))
        rect(buf, wx + 2, 122, 20, 26, (254, 226, 148, 255))
        for gx in range(wx + 6, wx + 22, 6):
            rect(buf, gx, 120, 1, 30, (98, 66, 44, 255))
        for gy in range(126, 148, 6):
            rect(buf, wx, gy, 24, 1, (98, 66, 44, 255))
    # Vermilion veranda railing & central steps
    rect(buf, 304, 152, 144, 4, (176, 52, 44, 255))
    outline_rect(buf, 358, 154, 36, 18, (176, 134, 88, 255), (46, 32, 26, 255))
    for sy in (159, 164, 169):
        rect(buf, 360, sy, 32, 1, (112, 82, 54, 255))
    # Five Guardian eaves lanterns
    for lx in (308, 340, 376, 412, 444):
        draw_lantern(buf, lx, 115)
    # Cedar Shared Scroll Table in courtyard center
    outline_rect(buf, 352, 214, 48, 18, (138, 92, 58, 255), (44, 28, 22, 255))
    rect(buf, 356, 218, 22, 10, (246, 236, 206, 255))  # open scroll
    rect(buf, 359, 221, 16, 1, (86, 62, 48, 255))
    rect(buf, 359, 224, 13, 1, (86, 62, 48, 255))
    rect(buf, 384, 219, 6, 7, (254, 218, 108, 255))  # oil lamp

    # 5. ZONE 2 — ATHENIAN OLIVE TERRACE (North-West: x=24..228, y=76..228)
    # Warm sun-bleached Attic limestone terrace
    draw_flagstones(buf, 32, 132, 174, 96, base=(164, 154, 142), warm=True)
    # Marble Doric colonnade along top edge (4 fluted marble columns + pediment entablature!)
    outline_rect(buf, 42, 82, 150, 14, (224, 214, 198, 255), (62, 56, 66, 255))
    rect(buf, 46, 86, 142, 4, (192, 86, 62, 255))  # terracotta Greek frieze band
    for cx_col in (54, 94, 136, 176):
        outline_rect(buf, cx_col - 6, 95, 13, 40, (230, 222, 208, 255), (68, 62, 74, 255))
        rect(buf, cx_col - 3, 97, 2, 36, (194, 186, 174, 255))
        rect(buf, cx_col + 2, 97, 2, 36, (176, 168, 158, 255))
        outline_rect(buf, cx_col - 8, 94, 17, 4, (242, 234, 220, 255), (68, 62, 74, 255))
        outline_rect(buf, cx_col - 8, 132, 17, 4, (216, 208, 196, 255), (68, 62, 74, 255))
    # Olive trees (silver-green Mediterranean foliage)
    olive_ramp = [(32, 48, 42, 255), (64, 96, 68, 255), (104, 138, 92, 255), (156, 184, 128, 255)]
    draw_tree_canopy(buf, 42, 114, 18, 14, olive_ramp, seed=11)
    draw_tree_canopy(buf, 208, 118, 20, 15, olive_ramp, seed=12)
    # Red-figure Attic amphora
    outline_rect(buf, 54, 168, 10, 16, (196, 84, 52, 255), (48, 26, 24, 255))
    rect(buf, 55, 174, 8, 4, (44, 30, 28, 255))
    # Athenian Marble Stoa Stele (interactive landmark!)
    draw_stele(buf, 118, 156, (196, 56, 78, 255), (86, 76, 82, 255))

    # 6. ZONE 3 — SONG CELADON BAMBOO PAVILION (North-East: x=516..748, y=72..216)
    # Stone courtyard across the stream
    draw_flagstones(buf, 594, 128, 144, 84, base=(104, 122, 126))
    # Arched timber-and-stone bridge across the stream (x=540..602, y=172..204)
    outline_rect(buf, 536, 172, 66, 32, (148, 112, 82, 255), (44, 30, 28, 255))
    for px_b in range(542, 598, 6):
        rect(buf, px_b, 174, 1, 28, (96, 68, 48, 255))
    rect(buf, 536, 172, 66, 4, (176, 62, 52, 255))  # vermilion bridge rails
    rect(buf, 536, 200, 66, 4, (176, 62, 52, 255))
    # Song celadon-tiled hexagonal pavilion (ting 亭)
    for ry in range(78, 112):
        inset = max(0, int((110 - ry) * 1.15))
        rect(buf, 624 + inset, ry, 92 - 2 * inset, 1, (54, 118, 106, 255) if ry % 3 else (36, 86, 82, 255))
    rect(buf, 620, 110, 100, 3, (28, 52, 56, 255))
    # Pavilion pillars & inkstone scholar desk
    for px_c in (636, 668, 700):
        outline_rect(buf, px_c, 113, 6, 26, (146, 52, 46, 255), (44, 24, 26, 255))
    # Lush Song bamboo grove framing the pavilion
    draw_bamboo_cluster(buf, 594, 134, count=5, h=52)
    draw_bamboo_cluster(buf, 712, 146, count=5, h=56)
    # Celadon Poetry Stele (interactive landmark!)
    draw_stele(buf, 668, 152, (46, 148, 126, 255), (48, 86, 78, 255))
    draw_lantern(buf, 626, 124)
    draw_lantern(buf, 712, 124)

    # 7. ZONE 4 — MUGEN NOH MAPLE STAGE (South-West: x=24..262, y=268..418)
    # Raised polished hinoki cypress Noh stage (butai 能舞台)
    outline_rect(buf, 48, 306, 176, 98, (188, 148, 102, 255), (52, 34, 26, 255))
    # Cypress floorboards
    for fy in range(314, 400, 8):
        rect(buf, 50, fy, 172, 1, (152, 114, 74, 255))
    # Iconic kagami-ita (painted aged-pine golden wood backdrop at top of stage!)
    outline_rect(buf, 76, 274, 120, 34, (214, 176, 108, 255), (56, 38, 28, 255))
    rect(buf, 80, 278, 112, 26, (226, 192, 124, 255))
    # Painted green pine boughs on kagami-ita
    pine_paint = [(36, 68, 52, 255), (54, 104, 68, 255), (84, 138, 82, 255), (126, 172, 102, 255)]
    rect(buf, 132, 290, 6, 14, (112, 74, 48, 255))
    draw_tree_canopy(buf, 136, 287, 26, 8, pine_paint, seed=42)
    # Four corner hinoki stage pillars
    for px_s, py_s in ((52, 308), (216, 308), (52, 394), (216, 394)):
        outline_rect(buf, px_s, py_s - 6, 6, 12, (132, 92, 56, 255), (44, 28, 22, 255))
    # Crimson autumn Japanese maple (momiji) trees around the Noh stage!
    maple_ramp = [(72, 22, 30, 255), (156, 38, 42, 255), (218, 68, 50, 255), (248, 142, 68, 255)]
    draw_tree_canopy(buf, 34, 294, 22, 16, maple_ramp, seed=71)
    draw_tree_canopy(buf, 238, 296, 20, 15, maple_ramp, seed=72)
    draw_tree_canopy(buf, 38, 392, 18, 14, maple_ramp, seed=73)
    draw_stone_toro(buf, 66, 326)
    draw_stone_toro(buf, 206, 326)
    # Noh Verse Stand (interactive landmark!)
    draw_stele(buf, 136, 336, (52, 84, 158, 255), (44, 58, 98, 255))

    # 8. ZONE 5 — HEART OF THE LAKE WOODEN WATER-TERRACE & BELL TOWER (South-East)
    # Wooden pier & red-and-gold lantern-lit terrace jutting into the misty lake!
    outline_rect(buf, 484, 274, 154, 72, (134, 82, 58, 255), (42, 24, 26, 255))
    for wy in range(280, 344, 6):
        rect(buf, 486, wy, 150, 1, (98, 58, 42, 255))
    # Vermilion & gold ceremonial railing around the water terrace
    rect(buf, 484, 272, 154, 4, (196, 52, 48, 255))
    rect(buf, 484, 344, 154, 4, (196, 52, 48, 255))
    rect(buf, 636, 272, 4, 76, (196, 52, 48, 255))
    for gx in range(490, 636, 24):
        rect(buf, gx, 270, 4, 4, (248, 204, 92, 255))
        rect(buf, gx, 344, 4, 4, (248, 204, 92, 255))
    # Twin-Lantern Bell Pavilion at the tip of the water terrace (x=602..634, y=248..280)
    outline_rect(buf, 602, 254, 30, 22, (176, 48, 44, 255), (46, 22, 24, 255))
    for ry in range(240, 256):
        inset = max(0, (255 - ry))
        rect(buf, 598 + inset, ry, 38 - 2 * inset, 1, (54, 42, 62, 255))
    rect(buf, 614, 260, 6, 10, (232, 186, 78, 255))  # hanging bronze bell!
    draw_lantern(buf, 492, 282, warm_red=True)
    draw_lantern(buf, 560, 282, warm_red=True)
    draw_lantern(buf, 628, 282, warm_red=True)
    draw_lantern(buf, 492, 340, warm_red=True)
    draw_lantern(buf, 628, 340, warm_red=True)
    # Floating Verse Stele on the water terrace
    draw_stele(buf, 560, 302, (226, 84, 62, 255), (108, 42, 38, 255))
    # Floating glowing lanterns & white cranes over the misty lake!
    for flx, fly in ((522, 376), (594, 392), (656, 366), (706, 326), (674, 264)):
        circle(buf, flx, fly, 6, 4, (255, 198, 96, 60))
        rect(buf, flx - 2, fly - 2, 4, 4, (248, 126, 74, 255))
        rect(buf, flx - 1, fly - 1, 2, 2, (255, 244, 186, 255))
    draw_crane(buf, 682, 294, wing_up=True)
    draw_crane(buf, 718, 356, wing_up=False)
    draw_crane(buf, 548, 386, wing_up=True)

    # Framing mountain pines along outer borders
    for px_p, py_p in ((18, 86), (256, 86), (488, 84), (748, 96), (266, 396), (344, 412), (420, 410)):
        draw_pine(buf, px_p, py_p)

    # Machine-readable map metadata (5 zones + waypoints + landmarks + adjacency graph)
    world_meta = {
        "width": W,
        "height": H,
        "tile_size": 16,
        "zones": {
            "shrine_courtyard": {
                "id": "shrine_courtyard",
                "name": "Celestial Tea-Observatory",
                "native": "天茶觀 · Shrine Hub",
                "era": "All Eras",
                "center": [376, 224],
                "spawn_slots": [[334, 206], [418, 204], [376, 248], [312, 238], [436, 238]],
                "landmark": {"id": "scroll_table", "name": "Shared Offering Scroll", "pos": [376, 222]},
                "neighbors": ["athens_terrace", "song_pavilion", "mugen_stage", "heart_of_the_lake"],
                "description": "The five-lantern cedar tea hall and mossy stone plaza where all civilizations meet.",
            },
            "athens_terrace": {
                "id": "athens_terrace",
                "name": "Athenian Olive Terrace",
                "native": "Ἀθῆναι · ≤ 610 CE",
                "era": "Ancient Greece ≤ 610 CE",
                "center": [120, 186],
                "spawn_slots": [[88, 182], [150, 182], [118, 206], [70, 202], [166, 202]],
                "landmark": {"id": "athens_stele", "name": "Stoa Marble Stele", "pos": [118, 156]},
                "neighbors": ["shrine_courtyard", "mugen_stage"],
                "description": "A twilight Doric colonnade beneath silver-green olive trees and red-figure amphorae.",
            },
            "song_pavilion": {
                "id": "song_pavilion",
                "name": "Song Celadon Bamboo Pavilion",
                "native": "宋竹亭 · ≤ 1279 CE",
                "era": "Song Dynasty ≤ 1279 CE",
                "center": [666, 176],
                "spawn_slots": [[636, 174], [696, 174], [666, 196], [614, 192], [716, 192]],
                "landmark": {"id": "song_stele", "name": "Celadon Poetry Stele", "pos": [668, 152]},
                "neighbors": ["shrine_courtyard", "heart_of_the_lake"],
                "description": "Across an arched vermilion bridge into a jade bamboo grove and celadon-tiled scholar pavilion.",
            },
            "mugen_stage": {
                "id": "mugen_stage",
                "name": "Mugen Noh Maple Stage",
                "native": "夢幻能舞台 · ≤ 1867 CE",
                "era": "Pre-Meiji Japan ≤ 1867 CE",
                "center": [136, 362],
                "spawn_slots": [[100, 356], [172, 356], [136, 382], [82, 382], [190, 382]],
                "landmark": {"id": "mugen_tablet", "name": "Noh Verse Stand", "pos": [136, 336]},
                "neighbors": ["shrine_courtyard", "athens_terrace"],
                "description": "A raised hinoki cypress Noh stage backed by a painted pine kagami-ita under crimson autumn maples.",
            },
            "heart_of_the_lake": {
                "id": "heart_of_the_lake",
                "name": "Heart of the Lake",
                "native": "湖心水榭 · Tribute to EIM-1",
                "era": "Agentic Mythos (Dec 2026)",
                "center": [556, 314],
                "spawn_slots": [[520, 312], [592, 312], [556, 330], [504, 326], [614, 326]],
                "landmark": {"id": "lake_stele", "name": "Floating Verse Stele & Bell", "pos": [560, 302]},
                "neighbors": ["shrine_courtyard", "song_pavilion"],
                "description": "A lantern-lit red-and-gold wooden terrace jutting into a misty moonlit lake with white cranes, honoring the world OpenAI's EIM-1 agents built for each other.",
            },
        },
        "waypoints": {
            "shrine_courtyard__athens_terrace": [[312, 204], [220, 200], [156, 196]],
            "shrine_courtyard__song_pavilion": [[444, 190], [568, 188], [628, 184]],
            "shrine_courtyard__mugen_stage": [[320, 266], [210, 290], [186, 334]],
            "shrine_courtyard__heart_of_the_lake": [[426, 268], [468, 286], [516, 312]],
            "athens_terrace__mugen_stage": [[144, 224], [188, 280], [156, 338]],
            "song_pavilion__heart_of_the_lake": [[616, 202], [540, 240], [520, 292]],
        },
    }
    return buf, world_meta


def build_guest_sprites() -> list[str]:
    """Build 6 crisp 4-frame GBA visitor sprites (24x28 x 4 = 96x28 RGBA) for external visiting agents."""
    palettes = [
        ("crane", {"k": (42, 34, 58, 255), "A": (252, 250, 246, 255), "a": (212, 214, 228, 255), "B": (224, 62, 54, 255), "G": (248, 210, 96, 255), "E": (36, 28, 48, 255)}),
        ("scholar", {"k": (36, 32, 58, 255), "A": (84, 120, 192, 255), "a": (52, 76, 136, 255), "B": (246, 232, 198, 255), "G": (242, 196, 92, 255), "E": (36, 28, 48, 255)}),
        ("automaton", {"k": (48, 34, 28, 255), "A": (208, 158, 86, 255), "a": (152, 108, 52, 255), "B": (118, 224, 206, 255), "G": (254, 238, 148, 255), "E": (36, 56, 62, 255)}),
        ("moth", {"k": (48, 34, 52, 255), "A": (252, 222, 128, 255), "a": (214, 158, 68, 255), "B": (254, 248, 214, 255), "G": (244, 124, 92, 255), "E": (52, 30, 42, 255)}),
        ("pilgrim", {"k": (52, 24, 30, 255), "A": (218, 72, 58, 255), "a": (162, 42, 38, 255), "B": (248, 238, 216, 255), "G": (248, 212, 102, 255), "E": (42, 24, 32, 255)}),
        ("blossom", {"k": (62, 32, 52, 255), "A": (248, 174, 192, 255), "a": (214, 122, 148, 255), "B": (255, 246, 248, 255), "G": (248, 218, 118, 255), "E": (54, 26, 46, 255)}),
    ]
    body_0 = [
        "....kkkkkk....",
        "...kBGGGGbk...",
        "..kBBBBBBBBk..",
        "..kBBeEBeEBk..",
        "..kBBBBBBBBk..",
        "...kkGGGGkk...",
        "..kAAAAAAAAk..",
        ".kAAaAAAAaAAk.",
        ".kAAaGAAaGAAk.",
        ".kAAaAAAAaAAk.",
        "..kAaaAAaaAk..",
        "..kAaaAAaaAk..",
        "...kkkaakkk...",
        "...kAk..kAk...",
        "...kkk..kkk...",
    ]
    body_blink = list(body_0)
    body_blink[3] = "..kBBkkBBkkBk."
    names = []
    for name, pal in palettes:
        pal = {**pal, "b": pal["a"]}
        frames = []
        for fi in range(4):
            b = np.zeros((28, 24, 4), dtype=np.uint8)
            bob = -1 if fi in (1, 2) else 0
            circle(b, 12, 25, 7, 2, (16, 20, 38, 130), dither=True)
            grid = body_blink if fi == 2 else body_0
            for y, row in enumerate(grid):
                for x, ch in enumerate(row):
                    if ch in (".", " "):
                        continue
                    c = pal.get(ch)
                    if c:
                        px(b, 5 + x, 9 + y + bob, c)
            frames.append(b)
        sheet = np.concatenate(frames, axis=1)
        Image.fromarray(sheet, "RGBA").save(OUT_DIR / f"guest_{name}.png")
        names.append(name)
    return names


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    buf, meta = build_world_map()
    Image.fromarray(buf, "RGBA").save(OUT_DIR / "world_map_gba.png")
    guests = build_guest_sprites()
    meta["guest_avatars"] = guests
    (OUT_DIR / "world_map.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render a 2x composite preview with all 5 resident sprites placed in their home zones!
    comp = Image.fromarray(buf, "RGBA")
    shrine_assets = Path("/Users/daidalos/Development/ordos/site/symposion/shrine/assets")
    for fname, fw, fh, pos in [
        ("athena_miko.png", 44, 44, (354, 152)),
        ("eidolon.png", 44, 46, (72, 160)),
        ("zhaohun.png", 54, 50, (618, 150)),
        ("mugen.png", 44, 46, (88, 336)),
        ("virgilio.png", 40, 46, (306, 198)),
    ]:
        sp = Image.open(shrine_assets / fname).convert("RGBA").crop((0, 0, fw, fh))
        comp.alpha_composite(sp, pos)
    # Place 2 sample guest avatars on Heart of the Lake terrace!
    for gname, pos in [("crane", (514, 294)), ("automaton", (582, 296))]:
        gsp = Image.open(OUT_DIR / f"guest_{gname}.png").convert("RGBA").crop((0, 0, 24, 28))
        comp.alpha_composite(gsp, pos)

    comp.resize((W * 2, H * 2), Image.NEAREST).save(PREVIEW_OUT)
    print(f"Built 5-zone GBA world map -> {OUT_DIR / 'world_map_gba.png'} ({W}x{H}) + {len(guests)} guest sprites")
    print(f"Preview -> {PREVIEW_OUT}")


if __name__ == "__main__":
    main()
