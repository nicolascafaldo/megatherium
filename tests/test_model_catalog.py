import json
import unittest
from unittest.mock import patch

from model_catalog import search_hf_models


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit=-1):
        return json.dumps(self.payload).encode()


class ModelCatalogTests(unittest.TestCase):
    @patch("model_catalog.urllib.request.urlopen")
    def test_search_returns_only_repositories_with_model_and_tokenizer_files(self, urlopen):
        urlopen.return_value = FakeResponse([
            {"id": "org/good", "downloads": 25, "likes": 4, "tags": ["license:apache-2.0"], "siblings": [
                {"rfilename": "config.json"}, {"rfilename": "model.safetensors"}, {"rfilename": "tokenizer.json"}
            ]},
            {"id": "org/no-tokenizer", "siblings": [{"rfilename": "config.json"}, {"rfilename": "model.bin"}]},
        ])

        results = search_hf_models("Nemotron", limit=100)

        self.assertEqual([result["id"] for result in results], ["org/good"])
        self.assertEqual(results[0]["license"], "apache-2.0")
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 30)
        self.assertIn("limit=50", urlopen.call_args.args[0].full_url)

    def test_search_rejects_blank_query(self):
        with self.assertRaisesRegex(ValueError, "Enter a model name"):
            search_hf_models("  ")


if __name__ == "__main__":
    unittest.main()
