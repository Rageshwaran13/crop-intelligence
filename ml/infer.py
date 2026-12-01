"""
Production Inference — Disease + Pest + Treatment RAG
Single entry point for API server
"""
import argparse
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image
from ultralytics import YOLO

ML_DIR = Path(__file__).resolve().parent


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class DiseaseClassifier:
    def __init__(self, model_path, class_map_path, img_size=224):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        with open(class_map_path, encoding="utf-8") as f:
            self.class_map = yaml.safe_load(f) or {}
        self.img_size = img_size
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image):
        pil_img = Image.fromarray(image).resize((self.img_size, self.img_size), Image.BILINEAR)
        img = np.asarray(pil_img, dtype=np.float32) / 255.0
        img = (img - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = np.transpose(img, (2, 0, 1))
        return np.expand_dims(img, 0).astype(np.float32)

    def _label(self, idx: int, default: str) -> str:
        return self.class_map.get(idx, self.class_map.get(str(idx), default))

    def predict(self, image):
        inp = self.preprocess(image)
        logits = self.session.run(None, {self.input_name: inp})[0]
        probs = _softmax(logits)[0]
        top_idx = int(np.argmax(probs))
        return {
            "class_id": top_idx,
            "class_name": self._label(top_idx, "unknown"),
            "confidence": float(probs[top_idx]),
            "all_probs": {self._label(i, f"cls_{i}"): float(p) for i, p in enumerate(probs)}
        }

class PestDetector:
    def __init__(self, model_path, conf_thresh=0.25, iou_thresh=0.45):
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

    def predict(self, image):
        results = self.model(image, conf=self.conf_thresh, iou=self.iou_thresh, verbose=False)[0]
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            detections.append({
                "bbox": [x1, y1, x2, y2],
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": conf
            })
        return detections

class TreatmentRAG:
    """Lightweight retrieval for treatment advice — replace with vector DB in prod"""
    def __init__(self, kb_path=None):
        resolved = Path(kb_path) if kb_path else (ML_DIR / "assets" / "knowledge" / "treatments.yaml")
        with open(resolved, encoding="utf-8") as f:
            self.kb = yaml.safe_load(f) or {}

    def get_treatment(self, crop, disease, lang="en"):
        disease_raw = (disease or "").strip().lower()
        disease_norm = re.sub(r"_+", "_", disease_raw)
        crop_norm = re.sub(r"_+", "_", (crop or "").strip().lower())

        candidates = [
            f"{crop_norm}_{disease_norm}".strip("_"),
            f"{crop}_{disease}".lower(),
            disease_norm,
            disease_raw,
        ]
        if crop_norm and disease_norm.startswith(f"{crop_norm}_"):
            candidates.insert(0, disease_norm)

        entry = None
        for key in candidates:
            if key in self.kb:
                entry = self.kb[key]
                break
        if entry is None:
            entry = self.kb.get("default", {})
        return entry.get(lang, entry.get("en", "Consult local extension officer."))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to crop image")
    parser.add_argument("--crop", help="Crop name (optional, for treatment lookup)")
    parser.add_argument("--lang", default="en", help="Language code")
    parser.add_argument("--disease-model", default=str(ML_DIR / "assets" / "models" / "disease_mobilenetv3.onnx"))
    parser.add_argument("--disease-labels", default=str(ML_DIR / "assets" / "label_maps" / "disease_classes.yaml"))
    parser.add_argument("--pest-model", default=str(ML_DIR / "assets" / "models" / "pest_yolov8n.onnx"))
    parser.add_argument("--treatment-kb", default=str(ML_DIR / "assets" / "knowledge" / "treatments.yaml"))
    args = parser.parse_args()

    if not Path(args.image).exists():
        raise FileNotFoundError(f"Cannot read {args.image}")
    image = np.asarray(Image.open(args.image).convert("RGB"))

    disease_clf = DiseaseClassifier(args.disease_model, args.disease_labels)
    pest_det = PestDetector(args.pest_model)
    rag = TreatmentRAG(args.treatment_kb)

    disease_result = disease_clf.predict(image)
    pest_results = pest_det.predict(image)

    crop = args.crop or (disease_result["class_name"].split("_")[0] if "_" in disease_result["class_name"] else "unknown")
    disease = disease_result["class_name"]
    treatment = rag.get_treatment(crop, disease, args.lang)

    print("=" * 50)
    print(f"DISEASE: {disease_result['class_name']} ({disease_result['confidence']:.2%})")
    print(f"PESTS: {len(pest_results)} detected")
    for p in pest_results:
        print(f"  - {p['class_name']} ({p['confidence']:.2%}) @ {p['bbox']}")
    print(f"TREATMENT ({args.lang}): {treatment}")
    print("=" * 50)

    return {
        "disease": disease_result,
        "pests": pest_results,
        "treatment": treatment,
        "language": args.lang
    }

if __name__ == "__main__":
    main()
