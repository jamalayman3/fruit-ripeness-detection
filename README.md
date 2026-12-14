# Grape Ripeness Detection: YOLOv8 vs Classical Computer Vision

Compares two ways of judging grape ripeness from video:

1. **Deep learning:** a YOLOv8n object detector trained on labelled grape images.
2. **Classical computer vision:** HSV colour segmentation that measures the share of green vs purple pixels and maps it to *Ripe / Semi-Unripe / Unripe*.

Built as a group machine-vision project at Asia Pacific University.

![YOLOv8 predictions](model/results/val_batch0_pred.jpg)

## YOLOv8 results (validation, best epoch of 50)

| Metric | Value |
|---|---|
| mAP@0.5 | 0.995 |
| mAP@0.5:0.95 | 0.699 |
| Precision | 0.866 |
| Recall | 0.986 |

Training curves, the PR curve and the confusion matrix are in `model/results/`.

## Run it

```bash
pip install ultralytics opencv-python numpy
python yolo_app/main.py path/to/video.mp4          # YOLOv8 detector
python classical_cv/ripeness_hsv.py path/to/video.mp4   # HSV colour method
```

Press `q` to move to the next video.

## Layout

```
yolo_app/main.py              YOLOv8 inference on video
classical_cv/ripeness_hsv.py  HSV colour-segmentation method
model/best.pt                 trained YOLOv8n weights
model/results/                training curves and evaluation plots
```

## Tech
Python · YOLOv8 (Ultralytics) · OpenCV · NumPy
