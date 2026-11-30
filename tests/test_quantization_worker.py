import json
import tempfile
import unittest
from pathlib import Path

from quantization_worker import load_config


class QuantizationWorkerTests(unittest.TestCase):
    def test_load_config_accepts_gguf_quantization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tool_dir = root / "tools"
            (tool_dir / "bin").mkdir(parents=True)
            (tool_dir / "bin" / "llama-quantize").touch()
            source = root / "model.gguf"
            source.write_bytes(b"gguf")
            python = root / "python"
            python.touch()
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "source": str(source), "output": str(root / "quantized.gguf"),
                "quant_type": "Q4_K_M", "tool_dir": str(tool_dir), "python": str(python),
            }), encoding="utf-8")
            self.assertEqual(load_config(str(config_path))["quant_type"], "Q4_K_M")

    def test_load_config_rejects_unknown_quantization_type(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tool_dir = root / "tools"
            (tool_dir / "bin").mkdir(parents=True)
            (tool_dir / "bin" / "llama-quantize").touch()
            source = root / "model.gguf"
            source.write_bytes(b"gguf")
            python = root / "python"
            python.touch()
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "source": str(source), "output": str(root / "quantized.gguf"),
                "quant_type": "UNSAFE", "tool_dir": str(tool_dir), "python": str(python),
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported quantization type"):
                load_config(str(config_path))


if __name__ == "__main__":
    unittest.main()
