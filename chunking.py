"""Split English prose without overlap, preserving original whitespace."""
import re


def paragraphs(text):
    # Keep numbered headings with the paragraph they introduce.
    pending = ""
    for part in re.split(r"(?<=\n\n)(?=\S)", text):
        pending += part
        if not re.match(r"^\d+(?:\.\d+)* [A-Z]", part):
            yield pending
            pending = ""
    if pending:
        yield pending


def split_document(text, limit, tokenizer):
    """Pack paragraphs first. Split oversized paragraphs at sentence boundaries."""
    if limit < 1:
        raise ValueError("Token limit must be positive")

    def fits(piece):
        return len(tokenizer.encode(piece)) <= limit

    def units():
        for paragraph in paragraphs(text):
            if fits(paragraph):
                yield paragraph
                continue
            # English punctuation heuristic, used only for long paragraphs.
            for sentence in re.split(r"(?<=[.!?])(?=\s+[A-Z])", paragraph):
                if not fits(sentence):
                    yield from re.findall(r"\s*\S+\s*|\s+", sentence)
                else:
                    yield sentence

    chunks = []
    current = ""
    for unit in units():
        if current and not fits(current + unit):
            chunks.append(current)
            current = ""
        # Last resort for a single unbroken string, e.g. a long URL.
        while not fits(unit):
            end = len(unit) // 2
            while end and not fits(unit[:end]):
                end //= 2
            if not end:
                raise ValueError("A character exceeds the token budget")
            chunks.append(unit[:end])
            unit = unit[end:]
        current += unit
    if current:
        chunks.append(current)
    return chunks


def verified_chunks(text, size, tokenizer):
    """Return numbered passages only after checking exact reconstruction and size."""
    chunks = split_document(text, size, tokenizer)
    counts = [len(tokenizer.encode(c)) for c in chunks]
    if not chunks or "".join(chunks) != text or not all(0 < n <= size for n in counts):
        raise ValueError("Chunk verification failed")
    return [{"id": i, "tokens": n, "text": c}
            for i, (n, c) in enumerate(zip(counts, chunks), 1)]
