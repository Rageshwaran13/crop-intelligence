"""
Unit tests for ML inference pipeline
Tests: TreatmentRAG, DiseaseClassifier preprocessing, PestDetector format
Run: pytest tests/test_infer.py -v
"""
import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "ml"))

from infer import DiseaseClassifier, PestDetector, TreatmentRAG

class TestTreatmentRAG:
    def test_default_treatment(self):
        rag = TreatmentRAG("ml/assets/knowledge/treatments.yaml")
        result = rag.get_treatment("unknown_crop", "unknown_disease", "en")
        assert "Consult local" in result or "Krishi Vigyan Kendra" in result

    def test_known_treatment_en(self):
        rag = TreatmentRAG("ml/assets/knowledge/treatments.yaml")
        result = rag.get_treatment("wheat", "leaf_rust", "en")
        assert "propiconazole" in result.lower()

    def test_known_treatment_hi(self):
        rag = TreatmentRAG("ml/assets/knowledge/treatments.yaml")
        result = rag.get_treatment("wheat", "leaf_rust", "hi")
        assert "प्रोपिकोनाज़ोल" in result

    def test_fallback_to_en(self):
        rag = TreatmentRAG("ml/assets/knowledge/treatments.yaml")
        result = rag.get_treatment("wheat", "leaf_rust", "xx")
        assert "propiconazole" in result.lower()

    def test_plantvillage_class_normalization(self):
        rag = TreatmentRAG("ml/assets/knowledge/treatments.yaml")
        assert "mancozeb" in rag.get_treatment("tomato", "Tomato_Early_blight", "en").lower()
        assert "mancozeb" in rag.get_treatment("potato", "Potato___Early_blight", "en").lower()
        assert "copper" in rag.get_treatment("pepper", "Pepper__bell___Bacterial_spot", "en").lower()
        assert "whitefly" in rag.get_treatment("tomato", "Tomato__Tomato_YellowLeaf__Curl_Virus", "en").lower()
        assert "healthy" in rag.get_treatment("tomato", "Tomato_healthy", "en").lower()

class TestDiseaseClassifier:
    @pytest.fixture
    def dummy_image(self):
        return np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    def test_preprocess_shape(self):
        clf = DiseaseClassifier.__new__(DiseaseClassifier)
        clf.img_size = 224
        img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        processed = clf.preprocess(img)
        assert processed.shape == (1, 3, 224, 224)
        assert processed.dtype == np.float32

    def test_predict_supports_int_and_str_class_maps(self, dummy_image):
        class DummyInput:
            name = "input"

        class DummySession:
            def get_inputs(self):
                return [DummyInput()]

            def run(self, _outputs, _inputs):
                return [np.array([[0.1, 2.5]], dtype=np.float32)]

        clf = DiseaseClassifier.__new__(DiseaseClassifier)
        clf.img_size = 224
        clf.session = DummySession()
        clf.input_name = "input"
        clf.class_map = {0: "healthy", 1: "Tomato_Early_blight"}
        res = clf.predict(dummy_image)
        assert res["class_id"] == 1
        assert res["class_name"] == "Tomato_Early_blight"
        assert pytest.approx(sum(res["all_probs"].values()), rel=1e-5) == 1.0

class TestPestDetector:
    def test_detections_format(self):
        class FakeTensor:
            def __init__(self, arr):
                self._arr = np.array(arr)

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

        class FakeBox:
            xyxy = [FakeTensor([10.2, 20.8, 100.4, 200.9])]
            conf = [0.87]
            cls = [0]

        class FakeResult:
            boxes = [FakeBox()]

        class FakeYOLO:
            names = {0: "aphid"}

            def __call__(self, *_args, **_kwargs):
                return [FakeResult()]

        det = PestDetector.__new__(PestDetector)
        det.model = FakeYOLO()
        det.conf_thresh = 0.25
        det.iou_thresh = 0.45
        detections = det.predict(np.zeros((224, 224, 3), dtype=np.uint8))
        assert len(detections) == 1
        assert detections[0]["class_name"] == "aphid"
        assert detections[0]["bbox"] == [10, 20, 100, 200]
        assert all(isinstance(v, int) for v in detections[0]["bbox"])

if __name__ == "__main__":
    pytest.main([__file__, "-v"])