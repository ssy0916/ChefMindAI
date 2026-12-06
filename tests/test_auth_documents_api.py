import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault(
    "JWT_SECRET_KEY", "test-secret-key-with-at-least-thirty-two-characters"
)
os.environ.setdefault("DASHSCOPE_API_KEY", "test-api-key")
os.environ.setdefault("DASHSCOPE_BASE_URL", "https://example.invalid/v1")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
os.environ.setdefault("KNOWLEDGE_INGEST_API_KEY", "test-knowledge-key")

from main import app
from services.auth import create_access_token, ensure_default_account, register_user
from services.database import initialize_database


class AuthAndDocumentApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def create_account(self) -> dict[str, object]:
        return register_user(
            f"{uuid.uuid4().hex}@example.test",
            "correct horse battery staple",
        )

    @staticmethod
    def headers(account: dict[str, object]) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {create_access_token(int(account['id']))}"
        }

    def test_registration_creates_a_private_knowledge_base(self) -> None:
        email = f"{uuid.uuid4().hex}@example.test"
        response = self.client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": "correct horse battery staple"},
        )

        self.assertEqual(response.status_code, 201)
        result = response.json()
        self.assertEqual(result["user"]["email"], email)
        self.assertEqual(result["token_type"], "bearer")
        self.assertGreater(result["default_knowledge_base_id"], 0)
        me = self.client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {result['access_token']}"},
        )
        self.assertEqual(me.json()["email"], email)

    def test_default_account_is_seeded_once_and_can_log_in(self) -> None:
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        initialize_database(engine)
        username = "demo-kitchen-test"
        password = "test-only-password"

        with (
            patch.dict(
                os.environ,
                {
                    "DEFAULT_ACCOUNT_USERNAME": username,
                    "DEFAULT_ACCOUNT_PASSWORD": password,
                },
            ),
            patch("services.auth.get_engine", return_value=engine),
        ):
            ensure_default_account()
            ensure_default_account()
            response = self.client.post(
                "/api/v1/auth/login",
                json={"email": username, "password": password},
            )
            invalid_password = self.client.post(
                "/api/v1/auth/login",
                json={"email": username, "password": "wrong-password"},
            )
            credential_response = self.client.get("/api/v1/auth/default-account")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["user"]["email"], username)
        self.assertGreater(response.json()["default_knowledge_base_id"], 0)
        self.assertEqual(invalid_password.status_code, 401)
        self.assertEqual(
            credential_response.json(),
            {"enabled": True, "username": username, "password": password},
        )
        engine.dispose()

    def test_default_account_display_is_disabled_without_configuration(self) -> None:
        with patch.dict(
            os.environ,
            {"DEFAULT_ACCOUNT_USERNAME": "", "DEFAULT_ACCOUNT_PASSWORD": ""},
        ):
            response = self.client.get("/api/v1/auth/default-account")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"enabled": False})

    def test_private_knowledge_base_is_hidden_from_other_users(self) -> None:
        owner = self.create_account()
        other = self.create_account()
        response = self.client.get(
            f"/api/v1/knowledge/bases/{owner['default_kb_id']}/documents",
            headers=self.headers(other),
        )

        self.assertEqual(response.status_code, 404)

    def test_viewer_can_read_documents_but_cannot_upload(self) -> None:
        owner = self.create_account()
        viewer = self.create_account()
        knowledge_base_id = int(owner["default_kb_id"])
        added = self.client.post(
            f"/api/v1/knowledge/bases/{knowledge_base_id}/members",
            params={"email": viewer["email"], "role": "viewer"},
            headers=self.headers(owner),
        )
        self.assertEqual(added.status_code, 200)

        read_response = self.client.get(
            f"/api/v1/knowledge/bases/{knowledge_base_id}/documents",
            headers=self.headers(viewer),
        )
        upload_response = self.client.post(
            f"/api/v1/knowledge/bases/{knowledge_base_id}/documents/text",
            headers=self.headers(viewer),
            json={"source": "new.md", "content": "内容"},
        )

        self.assertEqual(read_response.status_code, 200)
        self.assertEqual(upload_response.status_code, 403)

    def test_document_upload_creates_a_pollable_pending_job(self) -> None:
        account = self.create_account()
        knowledge_base_id = int(account["default_kb_id"])
        with tempfile.TemporaryDirectory() as directory:
            with patch("api.v1.knowledge.upload_directory", return_value=Path(directory)):
                response = self.client.post(
                    f"/api/v1/knowledge/bases/{knowledge_base_id}/documents",
                    headers=self.headers(account),
                    files={
                        "file": (
                            "guide.docx",
                            b"document bytes",
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        )
                    },
                )
            self.assertEqual(response.status_code, 202)
            job = response.json()
            status_response = self.client.get(
                f"/api/v1/knowledge/documents/{job['document_id']}",
                headers=self.headers(account),
            )
            self.assertEqual(status_response.status_code, 200)
            self.assertEqual(status_response.json()["status"], "pending")
            Path(directory, f"{job['document_id']}.docx").unlink()


if __name__ == "__main__":
    unittest.main()
