import json
import tempfile
import unittest
from pathlib import Path

from recipe_import import import_recipe


class RecipeImportTests(unittest.TestCase):
    def test_python_recipe_extracts_literal_training_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "recipe.py"
            source.write_text(
                'MODEL_ID = "org/model"\nMAX_SEQ_LENGTH = 2048\n'
                'lora = LoraConfig(r=8, lora_alpha=16)\n'
                'args = SFTConfig(per_device_train_batch_size=2, learning_rate=0.0001)\n',
                encoding="utf-8",
            )
            recipe = import_recipe(source)
            self.assertEqual(recipe["settings"]["model"], "org/model")
            self.assertEqual(recipe["settings"]["sequence_length"], 2048)
            self.assertEqual(recipe["settings"]["lora_rank"], 8)
            self.assertEqual(recipe["settings"]["micro_batch_size"], 2)
            self.assertEqual(recipe["import_mode"], "static_ast_only_never_executed")

    def test_python_recipe_never_executes_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            marker = root / "executed"
            source = root / "unsafe.py"
            source.write_text(f'open({str(marker)!r}, "w").write("bad")\n', encoding="utf-8")
            recipe = import_recipe(source)
            self.assertFalse(marker.exists())
            self.assertEqual(recipe["settings"], {})

    def test_json_recipe_reads_declarative_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "recipe.json"
            source.write_text(json.dumps({"format": "megatherium.recipe", "version": 1, "settings": {"model": "org/model", "lora_rank": 4}}), encoding="utf-8")
            recipe = import_recipe(source)
            self.assertEqual(recipe["settings"], {"model": "org/model", "lora_rank": 4})


if __name__ == "__main__":
    unittest.main()
