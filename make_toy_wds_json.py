import os, glob, tarfile, io, json
from PIL import Image

IMG_DIR = "/root/autodl-tmp/projects/flowtok_carflow/datasets/toy_images"
OUT_TAR = "/root/autodl-tmp/projects/flowtok_carflow/datasets/toy_wds/shard-000000.tar"
os.makedirs(os.path.dirname(OUT_TAR), exist_ok=True)

imgs = sorted([p for p in glob.glob(os.path.join(IMG_DIR, "*"))
               if p.lower().endswith((".jpg",".jpeg",".png",".webp"))])
assert imgs, f"No images found in {IMG_DIR}"

def to_jpeg_bytes_and_hw(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    return buf.getvalue(), h, w

with tarfile.open(OUT_TAR, "w") as tar:
    for i, p in enumerate(imgs):
        key = f"{i:08d}"
        jpg, h, w = to_jpeg_bytes_and_hw(p)
        txt = os.path.splitext(os.path.basename(p))[0]
        meta = json.dumps({
            "caption": txt, "text": txt, "prompt": txt,
            "original_height": h, "original_width": w
        }).encode("utf-8")

        ti = tarfile.TarInfo(name=f"{key}.jpg");  ti.size = len(jpg)
        tar.addfile(ti, io.BytesIO(jpg))

        ti = tarfile.TarInfo(name=f"{key}.json"); ti.size = len(meta)
        tar.addfile(ti, io.BytesIO(meta))

print("Wrote:", OUT_TAR, "count:", len(imgs))
