"""Evaluate a fixed, single-class COCO vehicle detection experiment."""

import json

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

VEHICLE_CATEGORIES = {3, 4, 6, 8}
VEHICLE_ID = 1
MATCH_IOU = 0.50


def make_coco(dataset):
    coco = COCO()
    coco.dataset = dataset
    coco.createIndex()
    return coco


def load_ground_truth(project):
    data = json.loads((project / "data/coco_subset/instances_val2017_subset.json").read_text(encoding="utf-8"))
    image_ids = [int(line) for line in (project / "image_ids.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(image_ids) != len(set(image_ids)) or set(image_ids) != {image["id"] for image in data["images"]}:
        raise ValueError("The annotations and the fixed image list disagree.")

    annotations = [
        {**item, "category_id": VEHICLE_ID}
        for item in data["annotations"]
        if item["category_id"] in VEHICLE_CATEGORIES
    ]
    categories = [{"id": VEHICLE_ID, "name": "vehicle"}]
    return make_coco({
        "info": data.get("info", {}),
        "images": data["images"],
        "annotations": annotations,
        "categories": categories,
    })


def evaluate_file(ground_truth, prediction_path, max_detections):
    predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
    vehicles = [
        {**item, "category_id": VEHICLE_ID}
        for item in predictions
        if item["category_id"] in VEHICLE_CATEGORIES
    ]
    if not {item["image_id"] for item in vehicles} <= ground_truth.imgs.keys():
        raise ValueError(f"Found detections outside the fixed image list in {prediction_path}.")

    if vehicles:
        detections = ground_truth.loadRes(vehicles)
    else:
        detections = make_coco({
            "images": list(ground_truth.imgs.values()),
            "annotations": [],
            "categories": list(ground_truth.cats.values()),
        })

    evaluation = COCOeval(ground_truth, detections, "bbox")
    evaluation.params.iouThrs = np.array([MATCH_IOU])
    evaluation.params.maxDets = max_detections
    evaluation.evaluate()
    return evaluation, len(predictions)


def operating_point(evaluation, raw_count, confidence):
    tp = fp = fn = ignored = 0
    errors = {"false_positives": [], "missed_vehicles": []}
    all_sizes = evaluation.params.areaRng[0]

    for record in evaluation.evalImgs:
        if record is None or record["aRng"] != all_sizes:
            continue

        prediction_matched = record["dtMatches"][0] != 0
        prediction_ignored = record["dtIgnore"][0]
        ground_truth_missed = (record["gtMatches"][0] == 0) & ~np.asarray(record["gtIgnore"], dtype=bool)

        false_positives = ~prediction_matched & ~prediction_ignored
        tp += int(np.count_nonzero(prediction_matched & ~prediction_ignored))
        fp += int(np.count_nonzero(false_positives))
        fn += int(np.count_nonzero(ground_truth_missed))
        ignored += int(np.count_nonzero(prediction_ignored))

        for index in np.flatnonzero(false_positives):
            item = evaluation.cocoDt.anns[record["dtIds"][index]]
            errors["false_positives"].append({
                "image_id": item["image_id"], "bbox_xywh": item["bbox"], "score": item["score"]
            })
        for index in np.flatnonzero(ground_truth_missed):
            item = evaluation.cocoGt.anns[record["gtIds"][index]]
            errors["missed_vehicles"].append({
                "image_id": item["image_id"], "bbox_xywh": item["bbox"], "annotation_id": item["id"]
            })

    metrics = {
        "confidence": confidence,
        "raw_predictions": raw_count,
        "ignored_predictions": ignored,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }
    return metrics, errors
