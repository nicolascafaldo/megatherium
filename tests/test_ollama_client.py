import json
import unittest
from unittest.mock import patch

from ollama_client import _local_base_url, chat_stream, list_models


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _size=-1):
        return b'{"models":[{"name":"local:latest"},{"bad":true}]}'

    def __iter__(self):
        return iter(self.lines)


class FakeOpener:
    def __init__(self, response):
        self.response = response
        self.request = None

    def open(self, request, timeout=None):
        self.request = request
        return self.response


class OllamaClientTests(unittest.TestCase):
    @patch("ollama_client.build_opener")
    def test_lists_valid_local_models(self, build_opener):
        opener = FakeOpener(FakeResponse([]))
        build_opener.return_value = opener
        self.assertEqual(list_models(), [{"name": "local:latest"}])
        self.assertTrue(opener.request.full_url.endswith("/api/tags"))

    @patch("ollama_client.build_opener")
    def test_streams_chat_response_events(self, build_opener):
        events = [
            json.dumps({"message": {"content": "Hello"}}).encode() + b"\n",
            json.dumps({"message": {"content": " there"}, "done": True}).encode() + b"\n",
        ]
        opener = FakeOpener(FakeResponse(events))
        build_opener.return_value = opener
        self.assertEqual("".join(chat_stream("http://localhost:11434", "local:latest", "Hi")), "Hello there")
        payload = json.loads(opener.request.data)
        self.assertEqual(payload["messages"][0]["content"], "Hi")

    def test_rejects_non_loopback_ollama_endpoints(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            _local_base_url("http://example.com:11434")


if __name__ == "__main__":
    unittest.main()
