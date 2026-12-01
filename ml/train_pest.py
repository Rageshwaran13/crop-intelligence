"""
Pest Detector Training — YOLOv8 on IP102
Detects 20 major crop pests with bounding boxes
"""
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ML_DIR = Path(__file__).resolve().parent

CONFIG = {
    "data_yaml": str(ML_DIR / "data" / "ip102_yolo" / "data.yaml"),
    "model": "yolov8n.pt",  # nano for edge deployment
    "epochs": 50,
    "imgsz": 640,
    "batch": 16,
    "lr0": 1e-3,
    "weight_decay": 5e-4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "project": str(ML_DIR / "assets" / "models"),
    "name": "pest_yolov8n",
    "patience": 10,
    "save_period": 5,
}

def create_data_yaml():
    """Generate data.yaml for IP102 dataset structure"""
    data_root = (ML_DIR / "data" / "ip102_yolo").as_posix()
    yaml_content = f"""path: {data_root}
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
    model.train(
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
        exported_onnx = best_pt.with_suffix(".onnx")
        target_onnx = ML_DIR / "assets" / "models" / "pest_yolov8n.onnx"
        if exported_onnx.exists():
            shutil.copy2(exported_onnx, target_onnx)
        print(f"Exported ONNX to {target_onnx}")

if __name__ == "__main__":
    main()
