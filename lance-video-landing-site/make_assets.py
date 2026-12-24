#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = ["pillow>=13.0"]
# ///
"""Makes the landing site's images from the screenshots in docs/screenshots/.

Run it again whenever those screenshots change:

    uv run lance-video-landing-site/make_assets.py

It writes assets/: the Search, Scene cards, Mind map, Ingest, and Database UI screenshots
in both dark and light themes (WebP), the SVG/PNG icons, and the 1200x630 Open Graph card.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

SITE = Path(__file__).resolve().parent
DOCS_SHOTS = SITE.parent / "docs" / "screenshots"
ASSETS = SITE / "assets"

SHOTS = [
    "search-dark",
    "search-light",
    "scene-cards-dark",
    "scene-cards-light",
    "mindmap-dark",
    "mindmap-light",
    "ingest-dark",
    "ingest-light",
    "database-dark",
    "database-light",
]

# Matching the neutral Gradio dark/light theme.
DARK_BG = (0x1B, 0x1B, 0x1D)
BORDER = (0x32, 0x32, 0x36)
PRIMARY = (0xE8, 0xE8, 0xE6)
ACCENT = (0xA1, 0xA1, 0xAA)
TEXT = (0xE8, 0xE8, 0xE6)
TEXT_SOFT = (0xB5, 0xB5, 0xB8)
WHITE = (0xFF, 0xFF, 0xFF)
MUTED = (0x9E, 0x9E, 0x9E)


def save_webp(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, "WEBP", quality=90, method=6)
    kb = path.stat().st_size // 1024
    print(f"{path.relative_to(SITE)}  {image.width}x{image.height}  {kb} KB")


# Geometric lance-video emblem on a 64x64 rounded square: a crisp stylized
# play arrow shaped like a tilted lance tip with a subtle notch on the left
# edge, styled in the same calm neutral palette as the Gradio web UI.
PLAY_LANCE = [
    (18.0, 14.0),
    (51.0, 32.0),
    (18.0, 50.0),
    (25.0, 32.0),
]

STRIP_BARS = [
    (11.0, 17.0, 15.0, 24.0),
    (11.0, 28.5, 15.0, 35.5),
    (11.0, 40.0, 15.0, 47.0),
]


def icon_svg() -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in PLAY_LANCE)
    bars = "\n".join(
        f'  <rect x="{x0:.0f}" y="{y0:.0f}" width="{x1 - x0:.0f}" '
        f'height="{y1 - y0:.0f}" rx="1.5" fill="#a1a1aa"/>'
        for x0, y0, x1, y1 in STRIP_BARS
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">\n'
        '  <rect x="0.75" y="0.75" width="62.5" height="62.5" rx="13.25" '
        'fill="#1b1b1d" stroke="#323236" stroke-width="1.5"/>\n'
        f"{bars}\n"
        f'  <polygon points="{pts}" fill="#e8e8e6"/>\n'
        "</svg>\n"
    )


def draw_icon(size: int) -> Image.Image:
    """Supersampled raster version of icon_svg()."""
    scale = size * 4 / 64
    big = Image.new("RGBA", (size * 4, size * 4), (0, 0, 0, 0))
    draw = ImageDraw.Draw(big)
    draw.rounded_rectangle(
        (0, 0, size * 4 - 1, size * 4 - 1),
        radius=14 * scale,
        fill=DARK_BG,
        outline=BORDER,
        width=max(1, round(1.5 * scale)),
    )
    for x0, y0, x1, y1 in STRIP_BARS:
        draw.rounded_rectangle(
            (x0 * scale, y0 * scale, x1 * scale, y1 * scale),
            radius=1.5 * scale,
            fill=ACCENT,
        )
    draw.polygon([(x * scale, y * scale) for x, y in PLAY_LANCE], fill=PRIMARY)
    return big.resize((size, size), Image.Resampling.LANCZOS)


def load_font(spec: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        path = subprocess.run(
            ["fc-match", "-f", "%{file}", spec],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return ImageFont.truetype(path, size)
    except OSError, subprocess.CalledProcessError:
        return ImageFont.load_default(size)


def og_image() -> Image.Image:
    """1200x630 Open Graph preview card matching the neutral dark palette."""
    card = Image.new("RGB", (1200, 630), DARK_BG)
    shot = Image.open(DOCS_SHOTS / "search-dark.png").convert("RGB")
    shot = shot.crop((0, 0, shot.width, shot.width * 5 // 8))
    shot = shot.resize((800, 500), Image.Resampling.LANCZOS)
    x, y = 516, 130
    shadow = Image.new("L", card.size, 0)
    ImageDraw.Draw(shadow).rounded_rectangle(
        (x, y + 16, x + 800, y + 516),
        radius=12,
        fill=200,
    )
    card.paste((0, 0, 0), (0, 0), shadow.filter(ImageFilter.GaussianBlur(28)))
    mask = Image.new("L", shot.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, 799, 499), radius=12, fill=255)
    card.paste(shot, (x, y), mask)
    ImageDraw.Draw(card).rounded_rectangle(
        (x, y, x + 800, y + 500),
        radius=12,
        outline=(0x3A, 0x3A, 0x3D),
        width=2,
    )

    icon = draw_icon(88)
    card.paste(icon, (68, 86), icon)
    draw = ImageDraw.Draw(card)
    draw.text((68, 198), "lance-video", font=load_font("DejaVu Sans:bold", 58), fill=TEXT)
    body = load_font("DejaVu Sans:bold", 34)
    for i, line in enumerate(["Search your videos", "by speech & sight", "in LanceDB"]):
        draw.text((70, 308 + i * 48), line, font=body, fill=WHITE if i == 2 else TEXT_SOFT)
    draw.text(
        (70, 508),
        "CLI & Web UI · Local or S3",
        font=load_font("DejaVu Sans", 22),
        fill=MUTED,
    )
    return card


def main() -> None:
    if ASSETS.exists():
        shutil.rmtree(ASSETS)
    ASSETS.mkdir(parents=True)

    for name in SHOTS:
        src = DOCS_SHOTS / f"{name}.png"
        shot = Image.open(src)
        save_webp(shot, ASSETS / f"{name}.webp")

    (ASSETS / "favicon.svg").write_text(icon_svg(), encoding="utf-8")
    draw_icon(64).save(ASSETS / "favicon.png")
    draw_icon(180).save(ASSETS / "apple-touch-icon.png")
    og_image().save(ASSETS / "og-image.png", optimize=True)
    print("assets/favicon.svg, favicon.png, apple-touch-icon.png, og-image.png")


if __name__ == "__main__":
    main()
