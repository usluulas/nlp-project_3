"""Read Gemma's SentencePiece vocabulary from the installed Ollama GGUF."""
import json
import os
import struct
from pathlib import Path
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
from config import MODEL


def read_metadata(f):
    """Parse GGUF v3 metadata without loading any model weights into Python."""
    def unpack(fmt):
        return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]

    def string():
        return f.read(unpack('Q')).decode()

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            item = unpack('I')
            return [value(item) for _ in range(unpack('Q'))]
        # GGUF scalar type IDs map to Python struct format codes.
        return unpack('BbHhIif?xxQqd'[t])

    if f.read(4) != b'GGUF' or unpack('I') != 3:
        raise ValueError('Expected GGUF v3')
    unpack('Q')  # tensor count
    return {string(): value(unpack('I')) for _ in range(unpack('Q'))}


def load_metadata():
    root = Path(os.getenv("OLLAMA_MODELS") or Path.home() / ".ollama/models").expanduser()
    path = root / 'manifests/registry.ollama.ai/library' / MODEL.replace(':', '/')
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run ollama pull {MODEL} or check OLLAMA_MODELS.")
    layers = json.loads(path.read_text(encoding="utf-8"))['layers']
    digest = next(x['digest'] for x in layers if x['mediaType'].endswith('.model'))
    with (root / 'blobs' / digest.replace(':', '-')).open('rb') as f:
        return read_metadata(f)


def gemma_tokenizer():
    """Rebuild Gemma 3 BPE using the local vocabulary, scores and token types."""
    meta = load_metadata()
    model = pb.ModelProto()
    spec = model.trainer_spec
    spec.model_type = pb.TrainerSpec.BPE
    spec.byte_fallback = True
    spec.unk_id, spec.bos_id, spec.eos_id, spec.pad_id = 3, 2, 1, 0
    norm = model.normalizer_spec
    norm.name = 'identity'
    norm.add_dummy_prefix = False
    norm.remove_extra_whitespaces = False
    arrays = [meta['tokenizer.ggml.' + key] for key in ('tokens', 'scores', 'token_type')]
    for token, score, kind in zip(*arrays, strict=True):
        model.pieces.add(piece=token, score=score, type=kind)
    spec.vocab_size = len(model.pieces)
    return spm.SentencePieceProcessor(model_proto=model.SerializeToString())
