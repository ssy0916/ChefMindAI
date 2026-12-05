import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("OSS_ACCESS_KEY_ID", "test-access-key")
os.environ.setdefault("OSS_ACCESS_KEY_SECRET", "test-access-secret")

from api.v1 import oss as oss_api


class OssApiTests(unittest.TestCase):
    def test_presign_returns_temporary_read_url_for_private_image(self) -> None:
        upload_url = "https://oss.example/upload?signature=upload"
        read_url = "https://oss.example/read?signature=read"

        with patch.object(
            oss_api.client,
            "presign",
            side_effect=[
                SimpleNamespace(url=f'"{upload_url}"'),
                SimpleNamespace(url=f'"{read_url}"'),
            ],
        ) as presign:
            response = oss_api.chat_endpoint("users/1/uploads/photo.jpg", {"id": 1})

        self.assertEqual(response["uploadUrl"], upload_url)
        self.assertEqual(response["accessUrl"], read_url)
        self.assertIsInstance(
            presign.call_args_list[1].args[0], oss_api.oss.GetObjectRequest
        )

    def test_presign_rejects_keys_outside_user_scope(self) -> None:
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as error:
            oss_api.chat_endpoint("users/2/uploads/photo.jpg", {"id": 1})

        self.assertEqual(error.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
