import os

from PIL import Image, ImageOps

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ArabicHandwrittenLetters")
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ArabicHandwrittenLetters_inverted")

EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def main():
    if os.path.exists(DST) and any(os.scandir(DST)):
        print(f"Inverted dataset already exists at {DST}")
        return

    n = 0
    for root, dirs, files in os.walk(SRC):
        rel = os.path.relpath(root, SRC)
        out_dir = os.path.join(DST, rel) if rel != "." else DST
        os.makedirs(out_dir, exist_ok=True)
        for name in files:
            if not name.lower().endswith(EXTS):
                continue
            src_path = os.path.join(root, name)
            img = Image.open(src_path).convert("RGB")
            ImageOps.invert(img).save(os.path.join(out_dir, name), quality=95)
            n += 1

    print(f"Inverted {n} images into {DST}")


if __name__ == "__main__":
    main()
