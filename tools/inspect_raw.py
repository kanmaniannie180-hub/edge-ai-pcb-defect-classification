import sys, zipfile, collections, numpy as np
from pathlib import Path
root = Path(sys.argv[1])
for p in sorted(root.rglob("*")):
    if not p.is_file(): continue
    rel = p.relative_to(root); mb = p.stat().st_size / 1e6
    if p.suffix.lower() == ".zip":
        try:
            names = [n for n in zipfile.ZipFile(p).namelist() if not n.endswith("/")]
            ext = collections.Counter(Path(n).suffix.lower() for n in names)
            top = collections.Counter(n.split("/")[0] for n in names)
            print(f"{rel} | {mb:.1f} MB | {len(names)} files | ext {dict(ext)} | top {dict(top.most_common(4))}")
            print("    e.g.", names[:3])
        except Exception as e:
            print(rel, "ZIP ERROR", e)
    elif p.suffix.lower() == ".npz":
        try:
            d = np.load(p, allow_pickle=False)
            if mb < 400:
                print(f"{rel} | {mb:.1f} MB | npz: " + ", ".join(f"{k}{d[k].shape}{d[k].dtype}" for k in d.files[:6]))
            else:
                print(f"{rel} | {mb:.1f} MB | npz keys: {d.files[:6]}")
        except Exception as e:
            print(rel, "NPZ ERROR", e)
    else:
        print(rel, f"{mb:.1f} MB")
