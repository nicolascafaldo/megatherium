import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from checkpoint_download import _safe_relative_path, download_repository


class FakeResponse:
    status = 200

    def __init__(self, payload, headers=None):
        self.payload = payload
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size=-1):
        if size < 0:
            size = len(self.payload)
        payload, self.payload = self.payload[:size], self.payload[size:]
        return payload


class CheckpointDownloadTests(unittest.TestCase):
    def test_download_writes_repository_files_and_reports_progress(self):
        responses = [
            FakeResponse(json.dumps([{"type": "file", "path": "config.json", "size": 2}]).encode()),
            FakeResponse(b"{}"),
        ]
        with tempfile.TemporaryDirectory() as temporary, patch("checkpoint_download.urllib.request.urlopen", side_effect=responses) as urlopen:
            progress = []
            destination = Path(temporary) / "model"
            download_repository("org/model", destination, lambda *event: progress.append(event))
            self.assertEqual((destination / "config.json").read_bytes(), b"{}")
            self.assertEqual(urlopen.call_count, 2)
            self.assertEqual(progress[-1][1:], (2, 2))

    def test_rejects_path_traversal(self):
        for value in ("../escape", "/absolute", "a\\..\\escape"):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                _safe_relative_path(value)

    def test_reports_progress_while_a_large_file_is_streaming(self):
        responses = [
            FakeResponse(json.dumps([{"type": "file", "path": "weights.bin", "size": 4}]).encode()),
            FakeResponse(b"abcd"),
        ]
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("checkpoint_download.urllib.request.urlopen", side_effect=responses),
            patch("checkpoint_download.CHUNK_SIZE", 2),
        ):
            progress = []
            download_repository("org/model", Path(temporary) / "model", lambda *event: progress.append(event))

        self.assertIn(("weights.bin", 2, 4), progress)
        self.assertIn(("weights.bin", 4, 4), progress)



if __name__ == "__main__":
    unittest.main()
