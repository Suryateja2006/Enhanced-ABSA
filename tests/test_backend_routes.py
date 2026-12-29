import os
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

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
