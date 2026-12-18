"""Evaluate YOLO11n three-scale fusion on the fixed 400-image set."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path

from core import evaluation
from core.fusion import fuse, read, SIZES

ROOT = Path(__file__).resolve().parent


def examples(project, gt, boxes, output):
    """Draw the actual fused vehicle scores, using 0.25 for display only."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from PIL import Image
    for k in read(ROOT / 'results/evaluation/selected_cases.json')['detections']:
        src = project/'data/coco_subset/images'/gt.imgs[k]['file_name']
        if not src.is_file():
            print(f"Example {k} unavailable (missing image).")
            continue
        fig = Figure(figsize=(9, 6), layout='constrained')
        ax = fig.subplots()
        with Image.open(src) as im:
            ax.imshow(im.convert('RGB'))
        ax.set_axis_off()
        ax.set_title(f'COCO {k}   /   Three-scale fusion   /   Display cutoff 0.25')
        for box in boxes:
            if box['image_id'] != k or box['score'] < 0.25:
                continue
            x, y, w, h = box['bbox']
            ax.add_patch(Rectangle((x, y), w, h, fill=False, linewidth=2, edgecolor='#00ffba'))
            ax.text(x, max(15, y), f"Vehicle {box['score']:.2f}", color='white',
                    va='bottom', bbox=dict(facecolor='#006954', edgecolor='none', pad=2))
        fig.savefig(output/f'fused_{k}.png', dpi=150, bbox_inches='tight')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, help='Path to an existing experiment_400 folder')
    parser.add_argument('--fresh', action='store_true', help='Run all three YOLO passes again')
    args = parser.parse_args()
    if args.fresh and args.cache:
        parser.error('Choose either --fresh or --cache')
    ids = list(map(int, (ROOT/'image_ids.txt').read_text().split()))
    if len(ids) != 400 or len(set(ids)) != 400:
        raise SystemExit('Expected exactly 400 unique IDs.')
    ids = set(ids)
    ref = read(ROOT/'results/metrics.json')
    project = args.cache or next((base/'data/experiment_400' for base in (ROOT, ROOT.parent)
                                  if (base/'data/experiment_400/image_ids.txt').is_file()), None)
    out = ROOT/'outputs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    if project is not None and not args.fresh:
        print('Recomputing fusion from saved predictions.')
        base = project/'results'
        paths = {s: (base if s == 640 else base/f'trial_{s}')/'predictions_ap50.json'
                 for s in SIZES}
        for path in paths.values():
            if not path.is_file():
                raise SystemExit(f'Missing {path}. Supply the complete cache or use --fresh.')
    else:
        from core import dataset, inference
        project = ROOT
        weights = ROOT/'weights/yolo11n.pt'
        if not weights.is_file():
            raise SystemExit('Place yolo11n.pt in weights as described in README.md or use --cache.')
        dataset.prepare(ids)
        paths = inference.infer(ROOT, out, ids, weights)
    gt = evaluation.load_ground_truth(project)
    if set(gt.imgs) != ids:
        raise SystemExit('The image list differs from the 400-image manifest.')
    boxes = fuse(paths, ids)
    pred = out/'predictions.json'
    pred.write_text(json.dumps(boxes, allow_nan=False), encoding='utf-8')
    ev, _ = evaluation.evaluate_file(gt, pred, [1, 10, 100])
    ev.accumulate()
    p = ev.eval['precision'][0, :, 0, 0, -1]
    if not (p > -1).any():
        raise SystemExit('No valid precision values.')
    score = float(p[p > -1].mean())
    result = dict(image_count=len(gt.imgs), fused_predictions=len(boxes), vehicle_ap50=score,
                  match_iou=evaluation.MATCH_IOU, input_sizes=list(SIZES))
    (out/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    examples(project, gt, boxes, out)
    print(f"Three-scale fusion | {len(gt.imgs)} images | Vehicle AP50 {score:.4%}")
    print('Saved:', out)
    if not math.isclose(score, ref['vehicle_ap50'], abs_tol=1e-8, rel_tol=0):
        raise SystemExit('AP50 differs from the recorded result. Check weights, inputs and versions.')
    print('PASS: fused AP50 matches the recorded result.')


if __name__ == '__main__':
    main()
