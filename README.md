# Vehicle detection with YOLO11n and three-scale fusion

**Vehicle AP50 reached 77.42% across 400 COCO validation images.** The system runs one pretrained YOLO11n checkpoint at three resolutions and combines the boxes into one set of vehicle detections per image.

[Project report](report.pdf) · [Recorded result](results/metrics.json) · [Image IDs](image_ids.txt)

## Run the detector

Use PowerShell from this folder with Python 3.13. On a new machine, prepare the environment and pretrained weights once.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path weights | Out-Null
Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt" -OutFile ".\weights\yolo11n.pt"
```

With the environment active, run the following command.

```powershell
python run.py
```

The program uses existing predictions when it finds a complete `data/experiment_400` cache in this folder or its parent. Otherwise it obtains the 400 images and annotations and runs YOLO on the CPU. An incomplete cache triggers an error. Use `--fresh` to force inference or `--cache PATH` to specify a previously generated experiment folder.

Each run saves new fused predictions, recomputed metrics and two labeled images in a timestamped folder under `outputs/`. The program checks the measured AP50 against the recorded score. The 0.25 cutoff in the example images only controls which boxes are drawn. Different dependency versions and hardware can affect exact reproducibility.

## How fusion works

The three input sizes are 640, 960 and 1280 pixels. Each pass uses confidence floor 0.001 and non-maximum suppression IoU 0.70. The highest remaining score anchors a group of boxes with IoU of at least 0.55 to that anchor. Each scale contributes its highest-scoring box to the confidence-weighted coordinates. The score is the sum of contributing scores divided by three. Missing scales contribute zero. The group is removed and the process repeats.

The independent COCO evaluator combines car, motorcycle, bus and truck into one vehicle category. It measures average precision at matching IoU 0.50 with up to 100 detections per image. The instructor approved the 400-image dataset. Repeated use of this validation set limits claims about unseen images.

## Evaluation evidence

The [report](report.pdf) includes the controlled 640-pixel threshold comparison, two detection examples and three reviewed errors. The threshold table and archived figures describe the control run. New images in `outputs/` show the fused detections. The one reported system score is stored in `vehicle_ap50` in [results/metrics.json](results/metrics.json).

## Contributions

Sabbir led the team, optimized fusion, analyzed errors, wrote the report and integrated the project. Shaon evaluated predictions and verified dataset statistics. Sahed prepared the dataset and implemented YOLO11n inference. Foysal compared thresholds and prepared visualizations. ChatGPT assisted with code, checks, documentation and packaging.

## Sources

- [Team project](https://github.com/sahed7693-alt/vehicle-detection-project) for dataset, inference and evaluation code adapted in `core/`
- [COCO 2017](https://cocodataset.org/) for the images and annotations
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) for the pretrained detector
- [COCO API](https://github.com/cocodataset/cocoapi) for evaluation
- [Weighted Boxes Fusion](https://arxiv.org/abs/1910.13302) for the method adapted here
