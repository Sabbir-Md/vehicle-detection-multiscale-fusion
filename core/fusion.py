"""Confidence-weighted fusion of vehicle boxes across three input sizes."""
import json
from collections import defaultdict
import numpy as np

SIZES = (640, 960, 1280)
FUSION_IOU = 0.55

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fuse(paths, ids):
    """Group around each highest remaining score, using one vote per input size."""
    groups = defaultdict(list)
    for size, path in paths.items():
        rows = read(path)
        if not rows or any(p["image_id"] not in ids for p in rows):
            raise ValueError(f"Empty or incompatible predictions in {path}")
        for p in rows:
            x, y, w, h = p["bbox"]
            if w > 0 and h > 0 and p["category_id"] in (3, 4, 6, 8):
                groups[p["image_id"]].append(
                    [size, p["score"], p["category_id"], x, y, x+w, y+h])

    fused = []
    for image_id, rows in groups.items():
        a = np.array(sorted(rows, key=lambda v: -v[1]), dtype=float)
        if not np.isfinite(a).all() or np.any((a[:, 1] <= 0) | (a[:, 1] > 1)):
            raise ValueError(f"Invalid prediction for image {image_id}")
        while len(a):
            lo, hi = a[:, 3:5], a[:, 5:7]
            d = np.minimum(hi, hi[0]) - np.maximum(lo, lo[0])
            inter = np.prod(d.clip(min=0), axis=1)
            area = np.prod(hi-lo, axis=1)
            match = inter >= FUSION_IOU * (area + area[0] - inter)
            cluster = a[match]
            votes = cluster[np.unique(cluster[:, 0], return_index=True)[1]]
            x, y, X, Y = np.average(votes[:, 3:], axis=0, weights=votes[:, 1])
            # A missing scale contributes zero to the score. The evaluator
            # merges the anchor's COCO subtype into the vehicle class.
            fused.append(dict(image_id=image_id, category_id=int(a[0, 2]),
                              bbox=[float(z) for z in (x, y, X-x, Y-y)],
                              score=float(votes[:, 1].sum()/len(SIZES))))
            a = a[~match]
    return fused
