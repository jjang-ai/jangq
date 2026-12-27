"""Small scripted scores with real byte-level decoding for generation tests."""
import mlx.core as mx
from tokenizers import Tokenizer, decoders, models


class Tokens:
    eos_token_id = 4
    eos_token_ids = {4, 5}
    chat_template = "!"

    def __init__(self):
        # The first two tokens contain the individual bytes of é.
        vocab = ["Ã", "©", "x", "!", "<end>", "<more>", "<think>", "</think>", "<extra>",
                 "ï", "¿", "½"]  # the last three are the bytes of a real U+FFFD
        self.codec = Tokenizer(models.BPE(vocab={s: i for i, s in enumerate(vocab)}, merges=[]))
        self.codec.decoder = decoders.ByteLevel()

    def apply_chat_template(self, *args, **kwargs):
        return "!"

    def encode(self, text, **kwargs):
        return self.codec.encode(text).ids

    def decode(self, ids, **kwargs):
        return self.codec.decode(ids, skip_special_tokens=False)


class Scores:
    def __init__(self, ids):
        self.ids = iter(ids)
        self.calls = 0

    def make_cache(self):
        return []

    def logits(self, *args, **kwargs):
        self.calls += 1
        return mx.eye(12)[next(self.ids, 2)][None, None]

    def __call__(self, *args, **kwargs):
        return self.logits(), []
