import unittest
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import MAX_UPLOAD_BYTES, app


class PredictionAPITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = cls.enterClassContext(TestClient(app))

    def test_health_and_model_metadata(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        response = self.client.get("/model-info")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["classes"]), 6)
        self.assertEqual(response.json()["image_size"], 224)

    def test_prediction_contract(self):
        source = BytesIO()
        Image.new("RGB", (64, 64), "steelblue").save(source, format="PNG")
        response = self.client.post("/predict", files={"file": ("sample.png", source.getvalue())})
        self.assertEqual(response.status_code, 200, response.text)
        prediction = response.json()
        self.assertEqual(len(prediction["probabilities"]), 6)
        self.assertEqual(prediction["top_3"], prediction["probabilities"][:3])
        self.assertEqual(prediction["predicted_class"], prediction["top_3"][0]["class"])
        self.assertEqual(prediction["confidence"], prediction["top_3"][0]["probability"])
        self.assertAlmostEqual(sum(item["probability"] for item in prediction["probabilities"]), 1, places=6)

    def test_invalid_uploads(self):
        for content in (b"", b"not an image"):
            with self.subTest(content=content):
                response = self.client.post("/predict", files={"file": ("invalid.png", content)})
                self.assertEqual(response.status_code, 422)

    def test_oversized_upload(self):
        response = self.client.post("/predict", files={"file": ("large.png", b"0" * (MAX_UPLOAD_BYTES + 1))})
        self.assertEqual(response.status_code, 413)
