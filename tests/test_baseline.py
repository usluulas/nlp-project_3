"""Verify truncation and the single-call baseline without contacting Ollama."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from config import DOCUMENT, NUM_CTX, REDUCE_OPTIONS
from gemma_tokens import gemma_tokenizer
from summarization import BASELINE_PROMPT, TEMPLATE_RESERVE, baseline_prefix, truncated_baseline


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = gemma_tokenizer()

    def test_prefix_budget(self):
        text = DOCUMENT.read_text(encoding="utf-8")
        prefix = baseline_prefix(text, self.tokenizer)
        self.assertTrue(text.startswith(prefix))
        self.assertLess(len(prefix), len(text))
        prompt = BASELINE_PROMPT.format(text=prefix)
        reserved = TEMPLATE_RESERVE + REDUCE_OPTIONS["num_predict"]
        self.assertLessEqual(len(self.tokenizer.encode(prompt)) + reserved, NUM_CTX)

    def test_short_and_empty(self):
        text = "Basil paints a portrait."
        self.assertEqual(baseline_prefix(text, self.tokenizer), text)
        with self.assertRaises(ValueError):
            baseline_prefix("", self.tokenizer)

    @patch("summarization.Client")
    def test_single_call_and_length_stop(self, client):
        text = "First scene. " * 1200 + "HIDDEN_END"
        generate = client.return_value.generate
        generate.return_value = SimpleNamespace(response="Incomplete", done=True, done_reason="length")
        with tempfile.TemporaryDirectory() as folder, patch("summarization.OUTPUT", Path(folder)):
            with self.assertRaises(RuntimeError):
                truncated_baseline(text, self.tokenizer)
            generate.assert_called_once()
            self.assertNotIn("HIDDEN_END", generate.call_args.kwargs["prompt"])
            self.assertEqual(generate.call_args.kwargs["options"], REDUCE_OPTIONS)
            self.assertFalse(list(Path(folder).iterdir()))
