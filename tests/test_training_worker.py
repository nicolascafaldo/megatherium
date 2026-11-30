import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from training_worker import (
    dataset_uses_multimodal_inputs,
    find_lora_target_modules,
    load_causal_lm,
    load_config,
    load_text_model_config,
)


class TrainingWorkerTests(unittest.TestCase):
    def test_detects_multimodal_dataset_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "dataset.jsonl"
            dataset.write_text('{"messages":[{"role":"user","content":"hello"}]}\n', encoding="utf-8")
            self.assertFalse(dataset_uses_multimodal_inputs(str(dataset)))
            dataset.write_text('{"messages":[{"role":"user","content":[{"type":"image"}]}]}\n', encoding="utf-8")
            self.assertTrue(dataset_uses_multimodal_inputs(str(dataset)))

    def test_omits_unused_multimodal_towers_for_text_only_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "dataset.jsonl"
            dataset.write_text('{"text":"hello"}\n', encoding="utf-8")
            model_config = SimpleNamespace(vision_config=object(), audio_config=object())
            config_loader = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: model_config))

            result, omitted = load_text_model_config(config_loader, "/local/model", str(dataset))

        self.assertIs(result, model_config)
        self.assertEqual(omitted, ["vision", "audio"])
        self.assertIsNone(model_config.vision_config)
        self.assertIsNone(model_config.audio_config)

    def test_selects_supported_direct_and_wrapped_projection_layers(self):
        class Linear:
            pass

        class Wrapper:
            def __init__(self, linear):
                self.linear = linear

        class Model:
            def named_modules(self):
                return iter(
                    [
                        ("model.layers.0.q_proj", Linear()),
                        ("model.vision.q_proj", Wrapper(Linear())),
                        ("model.audio.encoder", Wrapper(Linear())),
                    ]
                )

        self.assertEqual(
            find_lora_target_modules(Model(), Linear),
            ["model.layers.0.q_proj", "model.vision.q_proj.linear"],
        )

    def test_retries_eager_attention_for_checkpoint_components_without_sdpa(self):
        calls = []
        model = object()

        class AutoModelForCausalLM:
            @staticmethod
            def from_pretrained(_model_path, *, attn_implementation, **_kwargs):
                calls.append(attn_implementation)
                if attn_implementation == "sdpa":
                    raise ValueError("Gemma4AudioModel does not support an attention implementation through torch.nn.functional.scaled_dot_product_attention")
                return model

        transformers = SimpleNamespace(AutoModelForCausalLM=AutoModelForCausalLM)
        self.assertIs(load_causal_lm(transformers, "/local/model", "fp16"), model)
        self.assertEqual(calls, ["sdpa", "eager"])

    def test_does_not_retry_eager_attention_for_unrelated_value_errors(self):
        calls = []

        class AutoModelForCausalLM:
            @staticmethod
            def from_pretrained(_model_path, *, attn_implementation, **_kwargs):
                calls.append(attn_implementation)
                raise ValueError("invalid model config")

        transformers = SimpleNamespace(AutoModelForCausalLM=AutoModelForCausalLM)
        with self.assertRaisesRegex(ValueError, "invalid model config"):
            load_causal_lm(transformers, "/local/model", "fp16")
        self.assertEqual(calls, ["sdpa"])

    def test_load_config_accepts_a_local_checkpoint_and_prepared_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.mkdir()
            dataset = root / "dataset.jsonl"
            dataset.write_text('{"text":"hello"}\n', encoding="utf-8")
            config_path = root / "config.json"
            config_path.write_text(json.dumps({"model": str(model), "dataset": str(dataset), "output_dir": str(root / "adapter")}), encoding="utf-8")
            self.assertEqual(load_config(str(config_path))["model"], str(model))

    def test_load_config_rejects_missing_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.mkdir()
            config_path = root / "config.json"
            config_path.write_text(json.dumps({"model": str(model), "dataset": str(root / "missing.jsonl"), "output_dir": str(root / "adapter")}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Prepared dataset file does not exist"):
                load_config(str(config_path))


if __name__ == "__main__":
    unittest.main()
