from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
ROOT = Path(__file__).resolve().parent
NAMES = ["Fuego", "Agua", "Tierra", "Aire", "Otros"]
SYMBOLS = {"v1": ["△","∼","◇","ϟ","Otros"], "v2": ["△","∼","○","×","Otros"]}

def prepare(image):
    # Componer transparencia sobre blanco, igual que el lienzo.
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    white.alpha_composite(rgba)
    ink = ImageOps.invert(white.convert("L"))
    bbox = ink.point(lambda x: 255 if x > 32 else 0).getbbox()
    out = Image.new("L", (32, 32))
    if bbox:
        im = ImageOps.contain(ink.crop(bbox), (26, 26))
        out.paste(im, ((32-im.width)//2, (32-im.height)//2))
    return np.asarray(out, dtype="float32").reshape(1,1024)/255

def decision(scores, threshold=.85, margin=.20):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (5,) or not np.isfinite(scores).all():
        raise ValueError("Salida incompatible: se esperan cinco puntuaciones finitas.")
    i = int(scores.argmax())
    gap = float(np.sort(scores)[-1]-np.sort(scores)[-2])
    return i, gap, bool(i != 4 and scores[i] >= threshold and gap >= margin)
