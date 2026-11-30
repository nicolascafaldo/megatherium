import json
import tempfile
import unittest
from pathlib import Path

from dataset_import import inspect_dataset, prepare_dataset


class DatasetImportTests(unittest.TestCase):
    def test_jsonl_inspection_and_preparation_preserve_chat_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "samples.jsonl"
            source.write_text(
                json.dumps({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}) + "\n"
                + json.dumps({"messages": [{"role": "user", "content": "Bye"}, {"role": "assistant", "content": "Later"}]}) + "\n",
                encoding="utf-8",
            )

            inspected = inspect_dataset(source)
            prepared = prepare_dataset(source, root / "prepared")

            self.assertEqual((inspected["schema"], inspected["valid_records"], inspected["invalid_records"]), ("chat", 2, 0))
            self.assertEqual(prepared["valid_records"], 2)
            self.assertTrue(Path(prepared["prepared_path"]).is_file())
            self.assertEqual(json.loads(Path(prepared["prepared_path"]).read_text().splitlines()[0]), {
                "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
            })
            self.assertTrue(Path(prepared["prepared_path"]).with_suffix(".manifest.json").is_file())

    def test_invalid_and_mixed_jsonl_records_are_counted_and_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "mixed.jsonl"
            source.write_text('{"text":"first"}\nnot-json\n{"instruction":"q","output":"a"}\n', encoding="utf-8")

            inspected = inspect_dataset(source)
            prepared = prepare_dataset(source, root / "prepared")

            self.assertEqual(inspected["valid_records"], 1)
            self.assertEqual(inspected["invalid_records"], 2)
            self.assertEqual(prepared["valid_records"], 1)
            self.assertEqual(prepared["excluded_records"], 2)

    def test_unknown_file_types_fail_clearly(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "data.bin"
            source.write_bytes(b"data")
            with self.assertRaisesRegex(ValueError, "Unsupported dataset file type"):
                inspect_dataset(source)


if __name__ == "__main__":
    unittest.main()
