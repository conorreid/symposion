#!/usr/bin/env python3
"""Extract crisp chroma-keyed 2004 GBA overworld sprite sheets (residents + guests)."""
from collections import deque
from pathlib import Path
from PIL import Image

BRAIN = Path("/Users/daidalos/.gemini/antigravity-cli/brain/1b7f1c90-181d-43ae-9b11-80c8aeb6bb7f")
WORLD_ASSETS = Path("/Users/daidalos/Development/ordos/site/symposion/world/assets")
SPRITES_DIR = WORLD_ASSETS / "sprites"
SPRITES_DIR.mkdir(parents=True, exist_ok=True)


def is_magenta(r: int, g: int, b: int, strict: bool = True) -> bool:
    if strict:
        return r > 175 and b > 165 and g < 110 and (r - g) > 75 and (b - g) > 65
    # Fringe pass for JPEG edge pixels touching already-transparent background
    return r > 125 and b > 120 and g < 120 and (r - g) > 32 and (b - g) > 28


def extract_cell(img: Image.Image, box: tuple[int, int, int, int], target_h: int = 26, frame_w: int = 28, frame_h: int = 30) -> Image.Image:
    cell = img.crop(box).convert("RGBA")
    w, h = cell.size
    px = cell.load()

    # 1. Flood-fill pure magenta background from all 4 borders (never touches interior pinks/reds!)
    bg = [[False] * w for _ in range(h)]
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            r, g, b, _ = px[x, y]
            if is_magenta(r, g, b, strict=True) and not bg[y][x]:
                bg[y][x] = True
                q.append((x, y))
    for y in range(h):
        for x in (0, w - 1):
            r, g, b, _ = px[x, y]
            if is_magenta(r, g, b, strict=True) and not bg[y][x]:
                bg[y][x] = True
                q.append((x, y))

    while q:
        cx, cy = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not bg[ny][nx]:
                r, g, b, _ = px[nx, ny]
                if is_magenta(r, g, b, strict=True):
                    bg[ny][nx] = True
                    q.append((nx, ny))

    # 1b. Also mark enclosed pure chroma-key magenta pockets (e.g. between bird legs)
    for y in range(h):
        for x in range(w):
            if not bg[y][x]:
                r, g, b, _ = px[x, y]
                if r > 205 and b > 195 and g < 75:
                    bg[y][x] = True

    # 2. Remove 2-pass JPEG magenta fringe pixels adjacent to background
    for _ in range(2):
        newly = []
        for y in range(h):
            for x in range(w):
                if bg[y][x]:
                    continue
                if any(0 <= x + dx < w and 0 <= y + dy < h and bg[y + dy][x + dx] for dx, dy in ((1,0),(-1,0),(0,1),(0,-1))):
                    r, g, b, _ = px[x, y]
                    if is_magenta(r, g, b, strict=False):
                        newly.append((x, y))
        for x, y in newly:
            bg[y][x] = True

    # Apply transparency + subtle despill on dark outline pixels touching bg
    for y in range(h):
        for x in range(w):
            if bg[y][x]:
                px[x, y] = (0, 0, 0, 0)
            else:
                if any(0 <= x + dx < w and 0 <= y + dy < h and bg[y + dy][x + dx] for dx, dy in ((1,0),(-1,0),(0,1),(0,-1))):
                    r, g, b, a = px[x, y]
                    if r > g + 25 and b > g + 25:
                        # Clamp magenta spill into clean dark charcoal outline
                        m = min(r, g, b)
                        px[x, y] = (min(r, m + 28), g, min(b, m + 28), a)

    # 3. Tight crop to non-transparent bbox
    bbox = cell.getbbox()
    if not bbox:
        raise ValueError("Empty sprite cell")
    cropped = cell.crop(bbox)
    cw, ch = cropped.size
    scale = min((frame_w - 2) / cw, target_h / ch)
    nw = max(8, int(round(cw * scale)))
    nh = max(8, int(round(ch * scale)))

    # Crisp resize keeping clean alpha (threshold alpha > 110 for crisp pixel-art edges!)
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)
    rpx = resized.load()
    for y in range(nh):
        for x in range(nw):
            r, g, b, a = rpx[x, y]
            if a < 115:
                rpx[x, y] = (0, 0, 0, 0)
            else:
                # Re-clean any edge magenta tint introduced by Lanczos
                if r > g + 35 and b > g + 30 and a < 230:
                    rpx[x, y] = (40, 34, 42, 255)
                else:
                    rpx[x, y] = (r, g, b, 255)

    # 4. Build clean 4-frame GBA sprite sheet (112x30):
    # frame 0: stand; frame 1: gentle step-up (-1px); frame 2: stand; frame 3: gentle step-up (-1px, subtle 1px squash)
    sheet = Image.new("RGBA", (frame_w * 4, frame_h), (0, 0, 0, 0))
    ox = (frame_w - nw) // 2
    oy = frame_h - nh - 1
    offsets = [(0, 0), (0, -1), (0, 0), (0, -1)]
    for fi, (dx, dy) in enumerate(offsets):
        sheet.paste(resized, (fi * frame_w + ox + dx, max(0, oy + dy)), resized)
    return sheet


def main():
    # 1. Residents 2x2 sheet
    res_img = Image.open(BRAIN / "gba_spirit_companions_sheet_1798156166149.jpg")
    rw, rh = res_img.size
    res_cells = {
        "eidolon":  (0, 0, rw // 2, rh // 2),
        "zhaohun":  (rw // 2, 0, rw, rh // 2),
        "mugen":    (0, rh // 2, rw // 2, rh),
        "virgilio": (rw // 2, rh // 2, rw, rh),
    }
    for name, box in res_cells.items():
        sh = extract_cell(res_img, box, target_h=24, frame_w=28, frame_h=28)
        sh.save(SPRITES_DIR / f"{name}.png")
        print(f"Saved sprites/{name}.png {sh.size}")

    # 2. Guests 3x2 sheet
    g_img = Image.open(BRAIN / "gba_traveler_spritesheet_1798156161216.jpg")
    gw, gh = g_img.size
    cw, ch = gw // 3, gh // 2
    g_cells = {
        "crane":     (0, 0, cw, ch),
        "scholar":   (cw, 0, cw * 2, ch),
        "automaton": (cw * 2, 0, gw, ch),
        "moth":      (0, ch, cw, gh),
        "pilgrim":   (cw, ch, cw * 2, gh),
        "blossom":   (cw * 2, ch, gw, gh),
    }
    for name, box in g_cells.items():
        sh = extract_cell(g_img, box, target_h=26, frame_w=28, frame_h=30)
        sh.save(WORLD_ASSETS / f"guest_{name}.png")
        print(f"Saved guest_{name}.png {sh.size}")

    # 3. Render 3x preview over Heart of the Lake to verify zero magenta halo & perfect scale!
    bg = Image.open(WORLD_ASSETS / "zones" / "heart_of_the_lake.png").convert("RGBA").crop((80, 110, 440, 310))
    athena = Image.open("/Users/daidalos/Development/ordos/site/symposion/shrine/assets/athena_miko.png").convert("RGBA").crop((0, 0, 44, 44)).resize((25, 25), Image.Resampling.NEAREST)
    sprites_to_show = [("athena", athena)]
    for name in ("eidolon", "zhaohun", "mugen", "virgilio"):
        im = Image.open(SPRITES_DIR / f"{name}.png").convert("RGBA").crop((0, 0, 28, 28))
        sprites_to_show.append((name, im))
    for name in ("crane", "scholar", "automaton", "moth", "pilgrim", "blossom"):
        im = Image.open(WORLD_ASSETS / f"guest_{name}.png").convert("RGBA").crop((0, 0, 28, 30))
        sprites_to_show.append((name, im))

    for i, (nm, sp) in enumerate(sprites_to_show):
        x = 18 + (i % 6) * 56
        y = 32 if i < 6 else 118
        bg.paste(sp, (x, y), sp)
    preview = bg.resize((bg.width * 3, bg.height * 3), Image.Resampling.NEAREST)
    preview.save("/Users/daidalos/Development/symposion/pixels/vintage_gba/sprites_on_lake_preview.png")
    print("Saved sprites_on_lake_preview.png")


if __name__ == "__main__":
    main()
