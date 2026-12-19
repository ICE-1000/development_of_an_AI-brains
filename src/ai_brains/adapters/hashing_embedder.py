"""Deterministic offline feature-hashing embedder.

This embedder needs no network access, no model weights and no training. It
maps text to a fixed-size dense vector using the "hashing trick":

* Text is normalised (Unicode NFKC, case-folded) and tokenised into word
  tokens.
* Features are extracted: word unigrams, word bigrams and character n-grams
  of each token (with boundary markers). Character n-grams give some
  robustness to inflection and typos.
* Each feature is hashed with BLAKE2b (stable across processes and platforms,
  unlike Python's salted ``hash``) into a bucket index and a sign. The sign
  reduces the bias that hash collisions would otherwise introduce.
* Counts are dampened with ``1 + log(tf)``, weighted per feature family, and
  each row is L2-normalised, so cosine similarity is a plain dot product.

The embedder ``id`` encodes the algorithm version and all parameters that
affect the output. Stores persist this id and the dimension with every vector
(NFR3), so a configuration change never silently mixes incompatible vectors.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from ai_brains.ports import Embedder

__all__ = ["HashingEmbedder"]

_ALGO_VERSION = "v1"
_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


class HashingEmbedder(Embedder):
    """Feature-hashing text embedder that is deterministic and works offline.

    Args:
        dim: Output vector dimension. Must be a positive integer.
        ngram_min: Smallest character n-gram length (0 disables char n-grams).
        ngram_max: Largest character n-gram length.
        use_bigrams: Whether to include word bigram features.
        seed: Salt mixed into every hash. Different seeds give independent
            hash functions. The seed is part of ``id``.
    """

    _WORD_WEIGHT = 1.0
    _BIGRAM_WEIGHT = 0.7
    _CHAR_WEIGHT = 0.35

    def __init__(
        self,
        dim: int = 384,
        *,
        ngram_min: int = 3,
        ngram_max: int = 4,
        use_bigrams: bool = True,
        seed: int = 0,
    ) -> None:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        if ngram_min < 0 or ngram_max < 0:
            raise ValueError("n-gram sizes must be non-negative")
        if ngram_min and ngram_max and ngram_min > ngram_max:
            raise ValueError("ngram_min must be <= ngram_max")
        if seed < 0:
            raise ValueError("seed must be non-negative")

        self._dim = dim
        self._ngram_min = ngram_min
        self._ngram_max = ngram_max
        self._use_bigrams = use_bigrams
        self._seed = seed
        self._salt = f"ai-brains:{_ALGO_VERSION}:{seed}".encode()
        self._id = (
            f"hashing-{_ALGO_VERSION}"
            f"-d{dim}-c{ngram_min}_{ngram_max}"
            f"-b{int(use_bigrams)}-s{seed}"
        )

    # ------------------------------------------------------------------ #
    # Embedder interface
    # ------------------------------------------------------------------ #
    @property
    def id(self) -> str:
        """Stable identifier encoding algorithm version and parameters."""
        return self._id

    @property
    def dim(self) -> int:
        """Dimension of produced vectors."""
        return self._dim

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        """Embed texts into an ``(len(texts), dim)`` float32 matrix.

        Each non-empty row is L2-normalised. Texts with no features (empty or
        punctuation-only) produce an all-zero row.
        """
        if isinstance(texts, str):
            raise TypeError("embed() expects a list of strings, not a single str")

        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            self._embed_into(text if text is not None else "", out[row])
        return out

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _embed_into(self, text: str, row: NDArray[np.float32]) -> None:
        tokens = self._tokenize(str(text))
        if not tokens:
            return

        counts: dict[str, float] = {}
        weights: dict[str, float] = {}

        def add(features: Iterable[str], weight: float) -> None:
            for feat in features:
                counts[feat] = counts.get(feat, 0.0) + 1.0
                weights[feat] = weight

        add((f"w:{t}" for t in tokens), self._WORD_WEIGHT)
        if self._use_bigrams and len(tokens) > 1:
            add(
                (f"b:{a} {b}" for a, b in zip(tokens, tokens[1:])),
                self._BIGRAM_WEIGHT,
            )
        if self._ngram_min > 0 and self._ngram_max > 0:
            add(self._char_ngrams(tokens), self._CHAR_WEIGHT)

        acc = np.zeros(self._dim, dtype=np.float64)
        for feat, tf in counts.items():
            index, sign = self._hash(feat)
            acc[index] += sign * weights[feat] * (1.0 + math.log(tf))

        norm = float(np.linalg.norm(acc))
        if norm > 0.0:
            row[:] = (acc / norm).astype(np.float32)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        normalised = unicodedata.normalize("NFKC", text).casefold()
        return _TOKEN_RE.findall(normalised)

    def _char_ngrams(self, tokens: [REDACTED:assigned_secret] -> Iterable[str]:
        lo, hi = self._ngram_min, self._ngram_max
        for token in tokens:
            padded = f"<{token}>"
            length = len(padded)
            for n in range(lo, hi + 1):
                if n > length:
                    break
                for start in range(length - n + 1):
                    yield f"c:{padded[start:start + n]}"

    def _hash(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(
            feature.encode("utf-8"), digest_size=8, key=self._salt[:64]
        ).digest()
        value = int.from_bytes(digest, "little", signed=False)
        index = (value >> 1) % self._dim
        sign = 1.0 if value & 1 else -1.0
        return index, sign

    def __repr__(self) -> str:
        return f"HashingEmbedder(id={self._id!r}, dim={self._dim})"
