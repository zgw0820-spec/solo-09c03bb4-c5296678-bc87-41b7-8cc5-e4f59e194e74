"""Fixed word-level vocabulary.

The vocabulary is a fixed part of the shipped model: it never depends on
training data or user input, so token ids are stable across restarts.
"""

from __future__ import annotations

import re

PAD = "<pad>"
UNK = "<unk>"

# A small, fixed English word list. Indices 0 and 1 are reserved.
_WORDS = [
    PAD, UNK,
    "the", "a", "an", "this", "that", "these", "those", "it", "they",
    "we", "you", "i", "he", "she", "is", "are", "was", "were", "be",
    "been", "have", "has", "had", "do", "does", "did", "will", "would",
    "can", "could", "should", "may", "might", "must", "shall", "to",
    "of", "in", "on", "at", "by", "for", "with", "from", "and", "or",
    "but", "if", "then", "so", "as", "not", "no", "yes", "very",
    "model", "token", "seed", "word", "text", "note", "story", "data",
    "batch", "server", "request", "sequence", "stream", "progress",
    "memory", "state", "hidden", "layer", "weight", "array", "sample",
    "generate", "continue", "restart", "resume", "read", "write",
    "run", "start", "stop", "save", "load", "one", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten", "first",
    "last", "next", "new", "old", "good", "small", "large",
]

TOKEN_TO_ID = {tok: i for i, tok in enumerate(_WORDS)}
ID_TO_TOKEN = list(_WORDS)
VOCAB_SIZE = len(_WORDS)

_TOKEN_RE = re.compile(r"[a-zA-Z]+|[0-9]+|[^\sa-zA-Z0-9]")


def encode(text: str) -> list[int]:
    """Encode free text into token ids. Unknown words map to the UNK id."""
    return [TOKEN_TO_ID.get(match.group(0).lower(), TOKEN_TO_ID[UNK])
            for match in _TOKEN_RE.finditer(text)]


def decode(ids) -> list[str]:
    return [ID_TO_TOKEN[int(i)] for i in ids]
