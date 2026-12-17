"""Unpack dataset_raw (zips + npz) into  <out>/<class>/<source>__<name>.png  and write a manifest with provenance.
Class folders 'opens'/'shorts' are normalised to 'open'/'short'. npz images keep their native size (e.g. 52x52).
Usage: python tools/prepare_raw.py --raw dataset_raw --out dataset_prepared"""
import argparse, re, zipfile, collections
from pathlib import Path
import numpy as np, cv2, pandas as pd

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
CLS = {"opens": "open", "shorts": "short"}

def safe(s): return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:60]

def save_png(path, img):
    ok, buf = cv2.imencode(".png", img); assert ok; path.write_bytes(buf.tobytes())

def to_u8(a):
    if a.dtype == np.uint8: return a
    a = a.astype(np.float64)
    if a.max() <= 1.0 + 1e-6: a = a * 255.0           # 0..1 floats
    return np.clip(a, 0, 255).round().astype(np.uint8)

def main(raw, out):
    raw, out = Path(raw), Path(out); rows = []
    for arc in sorted(p for p in raw.rglob("*") if p.is_file()):
        rel = arc.relative_to(raw).parts
        if len(rel) < 2: print("skip (not in a class folder):", arc); continue
        cls = CLS.get(rel[0], rel[0]); (out / cls).mkdir(parents=True, exist_ok=True)
        src = "carinthia" if arc.stem.lower().startswith("carinthia") else safe(arc.stem)
        archive = safe(arc.stem)
        if arc.suffix.lower() == ".zip":
            with zipfile.ZipFile(arc) as z:
                for n in sorted(z.namelist()):
                    if n.endswith("/") or Path(n).suffix.lower() not in EXT or "__MACOSX" in n: continue
                    img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_UNCHANGED)
                    if img is None: print("unreadable:", arc.name, n); continue
                    if img.ndim == 3 and img.shape[2] == 4: img = img[:, :, :3]
                    img = to_u8(img); h, w = img.shape[:2]
                    p = out / cls / f"{src}__{archive}__{safe(Path(n).stem)}.png"; save_png(p, img)
                    rows.append(dict(path=str(p), cls=cls, source=src, archive=archive, member=n, w=w, h=h))
        elif arc.suffix.lower() == ".npz":
            d = np.load(arc, allow_pickle=False); ims = d["images"]
            print(f"{arc.name}: {ims.shape} {ims.dtype} range {ims.min():.3f}..{ims.max():.3f}")
            m = ims.max() <= 1.0 + 1e-6
            for i, a in enumerate(ims):
                u = np.clip(a * 255.0 if m else a, 0, 255).round().astype(np.uint8)
                p = out / cls / f"{src}__{archive}__{i:04d}.png"; save_png(p, u)
                rows.append(dict(path=str(p), cls=cls, source=src, archive=archive, member=f"{arc.name}[{i}]", w=u.shape[1], h=u.shape[0]))
        else: print("skip:", arc)
    df = pd.DataFrame(rows); df["source_family"] = np.where(df.source == "carinthia", "carinthia", "other")
    df.to_csv(out / "raw_manifest.csv", index=False)
    print(f"\n{len(df)} images -> {out}\n"); print(pd.crosstab(df.cls, df.source_family, margins=True).to_string())
    print("\nnative size (w x h) by source:")
    for s, g in df.groupby("source"):
        print(f"  {s:28s} n={len(g):3d}  w {g.w.min()}-{g.w.max()}  h {g.h.min()}-{g.h.max()}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--out", default="dataset_prepared")
    a = ap.parse_args(); main(a.raw, a.out)
