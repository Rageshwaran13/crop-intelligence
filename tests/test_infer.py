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

class TestPestDetector:
    def test_detections_format(self):
        pass

if __name__ == "__main__":
    pytest.main([__file__, "-v"])