"""Generate the three streams of predictions used by fusion."""
import json
from .fusion import SIZES

YOLO_TO_COCO = {2: 3, 3: 4, 5: 6, 7: 8}


def coco_detections(result, image_id):
    boxes = result.boxes
    for coords, confidence, class_id in zip(
        boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()
    ):
        x1, y1, x2, y2 = coords
        yield {
            "image_id": image_id,
            "category_id": YOLO_TO_COCO[int(class_id)],
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "score": confidence,
        }



def infer(root, output, ids, weights):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    subset = root / "data/coco_subset"
    meta = json.loads((subset/"instances_val2017_subset.json").read_text(encoding="utf-8"))
    files = {i["id"]: i["file_name"] for i in meta["images"]}
    paths = {}
    for size in SIZES:
        rows = []
        for n, k in enumerate(sorted(ids), 1):
            result = model.predict(source=str(subset/"images"/files[k]), imgsz=size,
                                   conf=0.001, iou=0.7, classes=list(YOLO_TO_COCO),
                                   device="cpu", verbose=False)[0]
            rows.extend(coco_detections(result, k))
            if n % 50 == 0:
                print(f"Processing {size} px input, {n}/400", flush=True)
        paths[size] = output / f"input_{size}.json"
        paths[size].write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
    return paths
