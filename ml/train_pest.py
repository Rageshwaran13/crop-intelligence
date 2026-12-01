"""
Pest Detector Training — YOLOv8 on IP102
Detects 20 major crop pests with bounding boxes
"""
import os
from ultralytics import YOLO
from pathlib import Path

CONFIG = {
    "data_yaml": "data/ip102/data.yaml",
    "model": "yolov8n.pt",  # nano for edge deployment
    "epochs": 50,
    "imgsz": 640,
    "batch": 16,
    "lr0": 1e-3,
    "weight_decay": 5e-4,
    "device": "cuda" if __import__("torch").cuda.is_available() else "cpu",
    "project": "assets/models",
    "name": "pest_yolov8n",
    "patience": 10,
    "save_period": 5,
}

def create_data_yaml():
    """Generate data.yaml for IP102 dataset structure"""
    yaml_content = """path: data/ip102
train: images/train
val: images/val
test: images/test

names:
  0: aphid
  1: armyworm
  2: bollworm
  3: brown_planthopper
  4: cotton_bollworm
  5: diamondback_moth
  6: grasshopper
  7: green_stink_bug
  8: leaf_folder
  9: leafhopper
  10: leafminer
  11: pink_bollworm
  12: red_spider_mite
  13: rice_stem_borer
  14: spider_mite
  15: stem_borer
  16: thrips
  17: tobacco_cutworm
  18: whitefly
  19: yellow_stemborer
"""
    Path(CONFIG["data_yaml"]).parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG["data_yaml"], "w") as f:
        f.write(yaml_content)

def main():
    create_data_yaml()
    Path(CONFIG["project"]).mkdir(parents=True, exist_ok=True)

    model = YOLO(CONFIG["model"])
    results = model.train(
        data=CONFIG["data_yaml"],
        epochs=CONFIG["epochs"],
        imgsz=CONFIG["imgsz"],
        batch=CONFIG["batch"],
        lr0=CONFIG["lr0"],
        weight_decay=CONFIG["weight_decay"],
        device=CONFIG["device"],
        project=CONFIG["project"],
        name=CONFIG["name"],
        patience=CONFIG["patience"],
        save_period=CONFIG["save_period"],
        val=True,
        plots=True,
    )

    # Export to ONNX for edge deployment
    best_pt = Path(CONFIG["project"]) / CONFIG["name"] / "weights" / "best.pt"
    if best_pt.exists():
        model = YOLO(str(best_pt))
        model.export(format="onnx", imgsz=CONFIG["imgsz"], opset=17, simplify=True)
        print(f"Exported ONNX to {best_pt.with_suffix('.onnx')}")

if __name__ == "__main__":
    main()