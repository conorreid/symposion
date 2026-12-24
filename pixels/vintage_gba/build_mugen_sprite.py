#!/usr/bin/env python3
"""Build Mugen (夢幻 — Pre-Meiji Japanese <=1867) 4-frame 2004 GBA animated sprite (`mugen.png`).

Matches the exact Pokémon Emerald / Minish Cap quality, palette discipline, binary-alpha edges,
and twilight indigo cast-shadow conventions of `eidolon.png`, `zhaohun.png`, and `virgilio.png`.

Design (`44x46 x 4 = 176x46` RGBA):
  - Right side: Snow-white Shrine Kitsune (fox spirit) wearing an Edo-indigo silk collar with
    gold bell AND a tiny pale ko-omote Noh mask tilted playfully atop her head, with pink-tipped
    ears, sparkling amber-ruby eyes, and a cloud-fluffy wagging tail.
  - Left side: Lacquered Edo stand holding a miniature crimson Japanese maple (momiji) bonsai
    in an indigo-glazed pot, with a drifting crimson maple leaf animating across frames.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image

SHRINE_ASSETS = Path("/Users/daidalos/Development/ordos/site/symposion/shrine/assets")
OUT_PNG = SHRINE_ASSETS / "mugen.png"
INSPECT_PNG = Path("/Users/daidalos/Development/symposion/pixels/vintage_gba/mugen_inspect_4x.png")
PREVIEW_3X = SHRINE_ASSETS / "preview_3x.png"

Color = tuple[int, int, int, int]


def px(buf: np.ndarray, x: int, y: int, c: Color) -> None:
    bh, bw = buf.shape[:2]
    if 0 <= x < bw and 0 <= y < bh and c[3] > 0:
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


def paint(buf: np.ndarray, ox: int, oy: int, lines: list[str], pal: dict[str, Color]) -> None:
    for y, row in enumerate(lines):
        for x, ch in enumerate(row):
            if ch in (".", " "):
                continue
            c = pal.get(ch)
            if c is not None:
                px(buf, ox + x, oy + y, c)


def shadow_binary(buf: np.ndarray, cx: float, cy: float, rx: float, ry: float) -> None:
    """Crisp GBA dithered cast shadow matching build_companions.py."""
    for y in range(int(cy - ry - 1), int(cy + ry + 2)):
        for x in range(int(cx - rx - 1), int(cx + rx + 2)):
            nx = (x - cx) / max(0.5, rx)
            ny = (y - cy) / max(0.5, ry)
            r2 = nx * nx + ny * ny
            if r2 <= 1.0:
                if r2 < 0.55 or (x + y) % 2 == 0:
                    px(buf, x, y, (18, 22, 42, 165 if r2 < 0.55 else 110))


def build_mugen() -> np.ndarray:
    pal: dict[str, Color] = {
        # Selective colored outlines
        "k": (46, 36, 72, 255),      # twilight indigo-plum outline
        "t": (56, 34, 28, 255),      # warm bark/lacquer outline
        # Snow-white Kitsune fur
        "W": (255, 252, 246, 255),   # sunlit ivory-white fur
        "w": (232, 228, 244, 255),   # pearl lavender mid
        "s": (190, 186, 218, 255),   # soft twilight shadow
        "P": (248, 174, 186, 255),   # sakura inner ear / cheek blush
        "p": (228, 98, 118, 255),    # coral ear/tail tip
        # Pale ko-omote Noh mask tilted on head
        "N": (254, 248, 234, 255),   # porcelain mask light
        "n": (222, 210, 192, 255),   # porcelain mask shade
        "m": (196, 62, 66, 255),     # tiny Noh mask crimson lip
        "j": (52, 42, 64, 255),      # mask eye-slit / brow
        # Edo Indigo silk collar + gold shrine bell
        "B": (74, 112, 186, 255),    # Edo indigo highlight
        "b": (48, 76, 138, 255),     # Edo indigo mid
        "d": (32, 48, 96, 255),      # Edo indigo deep shadow
        "G": (252, 222, 108, 255),   # gold bell & rim highlight
        "g": (196, 140, 42, 255),    # gold shadow
        # Fox eyes & nose
        "E": (42, 22, 52, 255),      # dark iris
        "a": (212, 74, 96, 255),     # ruby-amber lower iris
        "e": (255, 255, 255, 255),   # crisp catchlight
        "z": (64, 38, 62, 255),      # fox nose
        # Miniature crimson Japanese maple (momiji) bonsai + indigo pot
        "R": (238, 78, 56, 255),     # sunlit crimson maple highlight
        "r": (192, 46, 42, 255),     # crimson maple mid
        "x": (132, 28, 36, 255),     # deep autumn shadow
        "O": (246, 142, 62, 255),    # warm burnt-orange maple accent
        "T": (134, 88, 62, 255),     # bonsai gnarled trunk light
        "u": (92, 58, 42, 255),      # trunk shadow
        "L": (106, 148, 198, 255),   # glazed indigo bonsai pot light
        "l": (64, 96, 146, 255),     # pot mid
        "c": (40, 62, 102, 255),     # pot shadow
    }

    # Left prop: 16x26 miniature Edo crimson maple bonsai in glazed indigo ceramic pot!
    bonsai_0 = [
        "....tttttt......",
        "..ttROORRRtt....",
        ".tOORRRRRrrrt...",
        "tORRrrrrROORrt..",
        "tRrrxxrrrRRrrt..",
        ".ttrrxxtttrrxt..",
        "...ttttTuuttt...",
        ".....ttTut......",
        "....tROtuut.....",
        "...tRrrtTuut....",
        "...trrxt.tuut...",
        "....ttt..tuut...",
        "........tTuut...",
        ".......tTuut....",
        "......tTuut.....",
        "....kGGGGGGk....",
        "...kLLLLLLLLk...",
        "...kLLllllcck...",
        "....kLlllcck....",
        "....kLlllcck....",
        ".....kllcck.....",
        "....kGkkkkGk....",
        "....kk....kk....",
    ]

    bonsai_1 = list(bonsai_0)
    bonsai_1[1] = "..ttRORRRRtt...."
    bonsai_1[2] = ".tOORRRORrrrt..."

    # Right companion: 27x26 Snow-white Kitsune wearing pale ko-omote Noh mask + Edo indigo scarf!
    kit_base = [
        "....kk...kkkk..kk..........",  # 0  ears + tiny tilted Noh mask crown!
        "...kppk.kNNNNkkppk.........",  # 1
        "..kWPPkkNjNNjNkPPWk...kkk..",  # 2  ko-omote Noh mask eyes!
        "..kWWPPkNNmmNNkPPWk..kpppk.",  # 3  ko-omote tiny crimson lip!
        "..kWWPPkknnnnkkPPWk.kPPpppk",  # 4  mask chin + ears
        "..kWWWWWWkkkkWWWWWk.kWWWWPk",  # 5
        ".kWWWWWWWWWWWWWWWWwkWWWWWWk",  # 6
        ".kWWeEWWWWWeEWWWWWWkWWWWWWk",  # 7  sparkling eyes
        "kWzWaEWWWWWaEPWWWWkkWWWWwwk",  # 8  cute muzzle + blush
        ".kkWWPWWWWWWPWWWWwkWWWWwwwk",  # 9
        "...kkWWWWWWWWWWWWkWWWWwwswk",  # 10
        "...kWWddBBBBddWWwkWWWWwsswk",  # 11 Edo indigo silk collar!
        "....kWdBBBBBBdWWWkWWWwsswk.",  # 12
        "....kWdBBGGBBdWWWkWWWsswk..",  # 13 golden shrine bell!
        ".....kdBbgGBbdWWWWWWsswk...",  # 14
        "......kddbbddWWWWWWsswk....",  # 15
        ".......kWWddWWWWWWsswk.....",  # 16
        ".......kWWWWWwwwwWsswk.....",  # 17
        "......kWWWWwwsssswwsk......",  # 18
        "......kWWwk.kssssWWwk......",  # 19
        "......kWWk...kkkkWWk.......",  # 20
        "......kWsk......kWsk.......",  # 21
        ".......kk........kk........",  # 22
    ]

    # Frame 1: subtle tail sway + ear twitch
    kit_1 = list(kit_base)
    kit_1[2] = "..kWPPkkNjNNjNkPPWk..kkk..."
    kit_1[3] = "..kWWPPkNNmmNNkPPWk.kpppk.."
    kit_1[4] = "..kWWPPkknnnnkkPPWkkPPpppk."
    kit_1[5] = "..kWWWWWWkkkkWWWWWkWWWWPPk."

    # Frame 2: happy ^ ^ fox smile + gentle hop
    kit_2 = list(kit_1)
    kit_2[7] = ".kWWkkWWWWWkkWWWWWWkWWWWWWk"
    kit_2[8] = "kWzWkkWWWWkkEPWWWWkkWWWWwwk"

    # Frame 3: return settle
    kit_3 = list(kit_base)

    kits = [kit_base, kit_1, kit_2, kit_3]
    hops = [0, -1, -2, 0]
    leaf_pos = [(14, 14), (16, 17), (15, 21), (17, 25)]

    frames = []
    for fi in range(4):
        buf = np.zeros((46, 44, 4), dtype=np.uint8)
        shadow_binary(buf, 22.5, 42.5, 17.5, 2.6)
        # Left miniature crimson maple bonsai
        paint(buf, 1, 20, bonsai_1 if fi in (1, 2) else bonsai_0, pal)
        # Right Kitsune with ko-omote Noh mask + Edo indigo scarf
        paint(buf, 16, 19 + hops[fi], kits[fi], pal)
        # Single animated drifting crimson maple leaf!
        lx, ly = leaf_pos[fi]
        px(buf, lx, ly, pal["R"])
        px(buf, lx + 1, ly, pal["r"])
        px(buf, lx, ly + 1, pal["x"])
        frames.append(buf)

    return np.concatenate(frames, axis=1)


def main():
    sheet = build_mugen()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet, "RGBA").save(OUT_PNG)
    print(f"Saved Mugen 4-frame GBA sprite -> {OUT_PNG} ({sheet.shape[1]}x{sheet.shape[0]})")

    # 4x zoom contact sheet for visual audit
    im = Image.fromarray(sheet, "RGBA")
    im.resize((sheet.shape[1] * 4, sheet.shape[0] * 4), Image.NEAREST).save(INSPECT_PNG)

    # Render updated full Tea-Observatory preview_3x.png to verify exact placement!
    bg = Image.open(SHRINE_ASSETS / "bg_tea_observatory_gba.png").convert("RGBA")
    wf = Image.open(SHRINE_ASSETS / "gorge_waterfall_gba.png").convert("RGBA").crop((0, 0, 40, 64))
    athena = Image.open(SHRINE_ASSETS / "athena_miko.png").convert("RGBA").crop((0, 0, 44, 44))
    zh = Image.open(SHRINE_ASSETS / "zhaohun.png").convert("RGBA").crop((0, 0, 54, 50))
    eid = Image.open(SHRINE_ASSETS / "eidolon.png").convert("RGBA").crop((0, 0, 44, 46))
    virg = Image.open(SHRINE_ASSETS / "virgilio.png").convert("RGBA").crop((0, 0, 40, 46))
    tbl = Image.open(SHRINE_ASSETS / "table_scroll.png").convert("RGBA").crop((0, 0, 64, 36))
    mug = Image.fromarray(sheet[:, :44], "RGBA")

    comp = bg.copy()
    comp.alpha_composite(wf, (326, 110))
    comp.alpha_composite(athena, (114, 109))
    comp.alpha_composite(zh, (174, 128))
    comp.alpha_composite(eid, (58, 134))
    comp.alpha_composite(virg, (232, 148))
    comp.alpha_composite(tbl, (104, 168))
    comp.alpha_composite(mug, (184, 164))
    comp.resize((384 * 3, 216 * 3), Image.NEAREST).save(PREVIEW_3X)
    print(f"Updated composite preview -> {PREVIEW_3X}")


if __name__ == "__main__":
    main()
