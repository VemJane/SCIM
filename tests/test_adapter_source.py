#!/usr/bin/env python3
"""Unit tests for local PEFT adapter source resolution."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scim.adapter_source import resolve_model_source


class AdapterSourceTests(unittest.TestCase):
    def test_full_checkpoint_path_is_unchanged(self):
        source = resolve_model_source("/models/Qwen2.5-3B-Instruct")

        self.assertEqual(source.base_model_path, "/models/Qwen2.5-3B-Instruct")
        self.assertIsNone(source.adapter_path)
        self.assertFalse(source.is_adapter)

    def test_local_adapter_resolves_its_declared_base_model(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter_dir = Path(directory)
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "/models/Qwen2.5-3B-Instruct"}),
                encoding="utf-8",
            )

            source = resolve_model_source(str(adapter_dir))

        self.assertEqual(source.base_model_path, "/models/Qwen2.5-3B-Instruct")
        self.assertEqual(source.adapter_path, str(adapter_dir))
        self.assertTrue(source.is_adapter)

    def test_adapter_without_base_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter_dir = Path(directory)
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "base_model_name_or_path"):
                resolve_model_source(str(adapter_dir))


if __name__ == "__main__":
    unittest.main()
