"""Dopíše české texty do stažených meme šablon (memes/templates) → memes/hotove/."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
TPL = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "templates"
OUT = HERE / "hotove"
OUT.mkdir(exist_ok=True)
def _font(*names):
    """Najde font v systému (Windows/Linux/macOS); jinak použije DejaVu Sans Bold z matplotlibu."""
    from matplotlib import font_manager
    for n in names:
        for d in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/msttcorefonts", "/Library/Fonts",
                  "/System/Library/Fonts/Supplemental"):
            p = Path(d) / n
            if p.exists():
                return str(p)
    return font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))


IMPACT = _font("impact.ttf", "Impact.ttf")
ARIAL_B = _font("arialbd.ttf", "Arial Bold.ttf")


def wrap(draw, text, font, max_w):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split():
            t = (cur + " " + w).strip()
            if draw.textlength(t, font=font) <= max_w or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def put(img, box, text, meme=True, max_size=90, color=None, align="center"):
    """Vepíše text do boxu (x0, y0, x1, y1) s největším písmem, které se vejde."""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    path = IMPACT if meme else ARIAL_B
    for size in range(max_size, 8, -2):
        f = ImageFont.truetype(path, size)
        lines = wrap(d, text, f, w)
        lh = int(size * 1.15)
        if lh * len(lines) <= h and all(d.textlength(l, font=f) <= w for l in lines):
            break
    y = y0 + (h - lh * len(lines)) / 2
    stroke = max(2, size // 22) if meme else 0
    for l in lines:
        tw = d.textlength(l, font=f)
        x = x0 + (w - tw) / 2 if align == "center" else x0
        d.text((x, y), l, font=f, fill=color or ("white" if meme else "black"),
               stroke_width=stroke, stroke_fill="black")
        y += lh


def load(name, scale=1.0):
    im = Image.open(TPL / name).convert("RGB")
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    return im


def add_caption_bar(im, text, height_ratio=0.22):
    """Bílý pruh nad obrázkem s černým textem (klasický „caption“ formát)."""
    bar = int(im.height * height_ratio)
    new = Image.new("RGB", (im.width, im.height + bar), "white")
    new.paste(im, (0, bar))
    put(new, (int(im.width * 0.04), int(bar * 0.1), int(im.width * 0.96), int(bar * 0.9)), text,
        meme=False, max_size=120)
    return new


# 1 ─ This is fine ─────────────────────────────────────────────────────────────
im = load("fine.jpg", scale=3)
d = ImageDraw.Draw(im)
d.rectangle((374 * 3, 26 * 3, 532 * 3, 58 * 3), fill="white")          # přemazat „THIS IS FINE.“
put(im, (382 * 3, 24 * 3, 530 * 3, 60 * 3), "To je v pohodě.", meme=False, max_size=70)
im = add_caption_bar(im, "Když otevřeš dataset a hodnoty chybí, absence jsou −1 a věk je 0", 0.30)
im.save(OUT / "1_this_is_fine.jpg", quality=92)

# 1b ─ This is fine – PCA ──────────────────────────────────────────────────────
im = load("fine.jpg", scale=3)
d = ImageDraw.Draw(im)
d.rectangle((374 * 3, 26 * 3, 532 * 3, 58 * 3), fill="white")
put(im, (382 * 3, 24 * 3, 530 * 3, 60 * 3), "To je v pohodě.", meme=False, max_size=70)
im = add_caption_bar(im, "Když ti PCA řekne, že první komponenta vysvětluje 10,7 % rozptylu", 0.30)
im.save(OUT / "1b_this_is_fine_pca.jpg", quality=92)

# 2 ─ Drake ─────────────────────────────────────────────────────────────────────
im = load("drake.jpg")
put(im, (640, 60, 1160, 540), "Předpokládat normální rozdělení", meme=False, max_size=90)
put(im, (640, 660, 1160, 1140), "Shapiro–Wilk zamítne normalitu → neparametrické testy všude", meme=False, max_size=90)
im.save(OUT / "2_drake.jpg", quality=92)

# 3 ─ Distracted boyfriend ──────────────────────────────────────────────────────
im = load("boyfriend.jpg")
put(im, (130, 560, 560, 760), "Random Forest", max_size=80)
put(im, (560, 380, 900, 520), "My", max_size=90)
put(im, (880, 600, 1190, 780), "Lineární regrese", max_size=70)
im = add_caption_bar(im, "…a pak oba modely vyjdou úplně stejně", 0.16)
im.save(OUT / "3_distracted_boyfriend.jpg", quality=92)

# 4 ─ Is this a pigeon ─────────────────────────────────────────────────────────
im = load("pigeon.jpg")
put(im, (60, 880, 760, 1080), "Student VMM", max_size=110)
put(im, (1080, 500, 1560, 680), "silueta 0,07", max_size=100)
put(im, (40, 1200, 1547, 1410), "Jsou tohle shluky?", max_size=140)
im.save(OUT / "4_is_this_a_pigeon.jpg", quality=92)

# 5 ─ Expanding brain ──────────────────────────────────────────────────────────
im = load("brain.jpg")
rows = [(15, 290), (315, 595), (620, 875), (900, 1190)]
texts = ["Korelace znamená kauzalitu",
         "Korelace neznamená kauzalitu",
         "Ale v grafu to vypadá tak přesvědčivě",
         "„Souvislosti, ne příčiny (observační data)“"]
for (y0, y1), t in zip(rows, texts):
    put(im, (20, y0, 405, y1), t, meme=False, max_size=56)
im.save(OUT / "5_expanding_brain.jpg", quality=92)

# 6 ─ Two buttons ──────────────────────────────────────────────────────────────
im = load("buttons.jpg", scale=2)
s = 2
for (cx, cy, bw, bh, ang), t in zip([(150, 150, 170, 70, 10), (335, 100, 130, 60, 10)],
                                    ["Smazat odlehlé hodnoty", "Nechat odlehlé hodnoty"]):
    lay = Image.new("RGBA", (bw * s, bh * s), (0, 0, 0, 0))
    put(lay, (0, 0, bw * s, bh * s), t, meme=False, max_size=40)
    lay = lay.rotate(ang, expand=True, resample=Image.BICUBIC)
    im.paste(lay, (cx * s - lay.width // 2, cy * s - lay.height // 2), lay)
put(im, (40 * s, 760 * s, 560 * s, 870 * s), "Datový analytik ve 2 ráno", max_size=70)
im.save(OUT / "6_two_buttons.jpg", quality=92)

print("hotovo:", sorted(p.name for p in OUT.iterdir()))
