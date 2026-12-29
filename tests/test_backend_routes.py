import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.batching import PredictionBatcher
from backend.server import create_app


class BackendRoutesTest(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"TDBERT_MODE": "local", "TDBERT_MODEL_PATH": ""}))

    def test_local_home_opens_api_docs(self):
        with TestClient(create_app(), base_url="http://127.0.0.1:8000") as client:
            home = client.get("/", follow_redirects=False)
            self.assertEqual(home.status_code, 307)
            self.assertEqual(home.headers["Location"], "/docs")
            self.assertIn("Swagger UI", client.get("/docs").text)
            self.assertFalse(client.get("/api/health").json()["ready"])
            self.assertEqual(client.get("/assets/site.js").status_code, 404)

    def test_public_mode_exposes_api_without_local_website_or_path_loading(self):
        settings = {
            "TDBERT_MODE": "public",
            "TDBERT_MODEL_PATH": "bundle",
            "TDBERT_ALLOWED_ORIGINS": "https://frontend.example.com",
        }
        with patch.dict(os.environ, settings), patch("backend.server.InferenceService.load"):
            with TestClient(create_app()) as client:
                self.assertEqual(client.get("/").status_code, 404)
                self.assertEqual(client.post("/api/local-model", json={"path": "bundle"}).status_code, 404)
                response = client.get("/api/health", headers={"Origin": settings["TDBERT_ALLOWED_ORIGINS"]})
                self.assertEqual(response.json()["mode"], "public")
                self.assertEqual(response.headers["Access-Control-Allow-Origin"], settings["TDBERT_ALLOWED_ORIGINS"])

    def test_ten_overlapping_requests_get_their_own_results_from_one_batch(self):
        def load(service, path, *, bundle_only):
            service.loaded = object()

        def predict_batch(service, requests):
            return [{"sentence": sentence, "targets": targets} for sentence, targets in requests]

        barrier = Barrier(10)
        with (
            patch.dict(os.environ, {"TDBERT_MODEL_PATH": "bundle"}),
            patch("backend.server.PredictionBatcher", partial(PredictionBatcher, batch_window=2)),
            patch("backend.server.InferenceService.load", autospec=True, side_effect=load),
            patch("backend.server.InferenceService.predict_batch", autospec=True, side_effect=predict_batch) as forward,
            TestClient(create_app(), base_url="http://127.0.0.1:8000") as client,
            ThreadPoolExecutor(max_workers=10) as pool,
        ):
            def send(index):
                sentence = f"The service in example {index} was excellent."
                barrier.wait(timeout=5)
                response = client.post("/api/predict", json={"sentence": sentence, "targets": ["service"]})
                return sentence, response

            for sentence, response in pool.map(send, range(10)):
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"sentence": sentence, "targets": ["service"]})

            forward.assert_called_once()
            self.assertEqual(len(forward.call_args.args[1]), 10)
