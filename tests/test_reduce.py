"""Check Reduce without calling Ollama or modifying the experiment outputs."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from config import MAP_OPTIONS, MODEL, NUM_CTX
from gemma_tokens import gemma_tokenizer
from summarization import MAP_PROMPT, RETRY_PROMPT, chunk_digest, reduce_phase


class ReduceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = gemma_tokenizer()

    def setUp(self):
        self.rows = [{"tokens": 10, "text": "First"}, {"tokens": 12, "text": "Last"}]
        self.report = {
            "chunks_sha256": chunk_digest(self.rows),
            "model": MODEL, "chunk_size": 512, "options": MAP_OPTIONS,
            "prompt_template": MAP_PROMPT,
            "summaries": [
                {"id": 1, "source_tokens": 10, "summary": "First event.", "stop_reason": "stop"},
                {"id": 2, "source_tokens": 12, "summary": "Last event.", "stop_reason": "stop"},
            ],
        }

    def reduce(self):
        return reduce_phase(self.report, self.rows, 512, self.tokenizer)

    @patch("summarization.Client")
    def test_changed_text_with_unchanged_token_count(self, client):
        self.rows[0]["text"] = "Other"
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.reduce()
        client.assert_not_called()

    @patch("summarization.Client")
    def test_invalid_input_before_generation(self, client):
        items = self.report["summaries"]
        for bad in (items[:1], items[::-1], [dict(items[0], summary="word " * NUM_CTX), items[1]]):
            self.report["summaries"] = bad
            with self.assertRaises(ValueError):
                self.reduce()
        client.assert_not_called()

    @patch("summarization.Client")
    def test_order_and_incomplete_response(self, client):
        response = SimpleNamespace(response="Example.", done=True, done_reason="length")
        generate = client.return_value.generate
        generate.return_value = response
        with tempfile.TemporaryDirectory() as folder, patch("summarization.OUTPUT", Path(folder)):
            with self.assertRaises(RuntimeError):
                self.reduce()
            self.assertFalse(list(Path(folder).iterdir()))
            self.assertEqual(generate.call_count, 2)
            prompt = generate.call_args.kwargs["prompt"]
            self.assertTrue(prompt.endswith("First event.\n\nLast event."))
            self.assertEqual(generate.call_args.kwargs["options"]["num_ctx"], NUM_CTX)

    @patch("summarization.Client")
    def test_retry_only_saves_completed_summary(self, client):
        generate = client.return_value.generate
        generate.side_effect = [
            SimpleNamespace(response="Cut off", done=True, done_reason="length"),
            SimpleNamespace(response="Complete.", done=True, done_reason="stop",
                            prompt_eval_count=128, eval_count=3, load_duration=0),
        ]
        with tempfile.TemporaryDirectory() as folder, patch("summarization.OUTPUT", Path(folder)):
            report = self.reduce()
            self.assertTrue(report["retried_after_length"])
            self.assertEqual(report["prompt_template"], RETRY_PROMPT)
            self.assertEqual((Path(folder) / "final_summary_512.txt").read_text(), "Complete.")
            first, second = generate.call_args_list
            self.assertEqual(first.kwargs["options"], second.kwargs["options"])
            self.assertEqual(first.kwargs["prompt"].split("Notes:\n")[1],
                             second.kwargs["prompt"].split("Notes:\n")[1])
