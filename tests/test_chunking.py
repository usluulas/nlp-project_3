import unittest

from chunking import split_document
from config import CHUNK_SIZES, DOCUMENT, REFERENCE, NUM_CTX
from gemma_tokens import gemma_tokenizer


class ChunkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = gemma_tokenizer()

    def checked_split(self, text, limit):
        chunks = split_document(text, limit, self.tokenizer)
        self.assertEqual("".join(chunks), text)
        for chunk in chunks:
            self.assertTrue(0 < len(self.tokenizer.encode(chunk)) <= limit)
        return chunks

    def test_booksum_chapter(self):
        text = DOCUMENT.read_text(encoding="utf-8")
        reference = REFERENCE.read_text(encoding="utf-8").strip()
        self.assertTrue(reference)
        self.assertNotIn(reference, text)
        self.assertGreater(len(self.tokenizer.encode(text)), 3 * NUM_CTX)
        for size in CHUNK_SIZES:
            chunks = self.checked_split(text, size)
            self.assertGreaterEqual(len(chunks), 3)
            offset = 0
            for chunk in chunks[:-1]:
                offset += len(chunk)
                if chunk.endswith("\n\n"):
                    continue
                # Only an oversized paragraph may be cut inside a sentence group.
                start = text.rfind("\n\n", 0, offset) + 2
                end = text.find("\n\n", offset)
                paragraph = text[start if start > 1 else 0:end + 2 if end >= 0 else None]
                self.assertGreater(len(self.tokenizer.encode(paragraph)), size)
                self.assertRegex(text[offset - 1:offset + 3], r"^[.!?]\s+[A-Z]")

    def test_sentence_boundary(self):
        sentence = "This is a short test sentence."
        chunks = self.checked_split(sentence + " " + sentence, 10)
        self.assertEqual([c.strip() for c in chunks], [sentence, sentence])

    def test_long_word_and_unicode(self):
        self.checked_split("Örnek " + "abcdef123456" * 60 + " bitti.", 16)

    def test_empty_and_invalid_limit(self):
        self.assertEqual(self.checked_split("", 10), [])
        with self.assertRaises(ValueError):
            split_document("Text", 0, self.tokenizer)
