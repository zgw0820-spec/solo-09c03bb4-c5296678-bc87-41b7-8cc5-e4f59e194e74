"""Built-in fixed-weight word-level RNN, implemented with NumPy.

The weights are generated deterministically from a hard-coded seed and
shipped with the service (see ``scripts/build_weights.py``); no training is
involved.

Determinism contract
--------------------
* Every linear layer is computed as an explicit contraction
  ``sum_k x[..., k] * W[k, o]`` (instead of ``ndarray.dot``/``matmul``).
  The per-output accumulation order therefore depends only on the feature
  axis, never on the batch dimension. A request processed alone (batch
  size 1) and the same request processed inside a larger batch execute the
  same scalar operations in the same order and get bit-identical numbers.
* The single-request step is literally the batched code path with
  batch size 1, so single and mixed runs cannot drift apart.
* Sampling uses one ``Generator.choice`` call per generated token on a
  per-request RNG derived solely from the user seed. Batch scheduling
  never touches the RNG state of another request.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .vocab import PAD, TOKEN_TO_ID, VOCAB_SIZE

MODEL_SEED = 1234
EMBED_DIM = 64
HIDDEN_DIM = 64
WEIGHTS_FILE = "weights.npz"


def build_weights(seed: int = MODEL_SEED) -> dict[str, np.ndarray]:
    """Deterministically build the fixed model weights."""
    rng = np.random.default_rng(seed)
    v, e, h = VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM
    # Small initial values keep the tanh/softmax dynamics well behaved.
    return {
        "embed": rng.normal(0.0, 0.3, size=(v, e)).astype(np.float64),
        "wxh": rng.normal(0.0, 0.2, size=(e, h)).astype(np.float64),
        "whh": rng.normal(0.0, 0.2, size=(h, h)).astype(np.float64),
        "why": rng.normal(0.0, 0.2, size=(h, v)).astype(np.float64),
        "bh": np.zeros(h, dtype=np.float64),
        "by": np.zeros(v, dtype=np.float64),
    }


def save_weights(path: str, weights: dict[str, np.ndarray]) -> None:
    np.savez(path, **weights)


def load_weights(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key].copy() for key in data.files}


@dataclass
class RNNState:
    """Generation state for one or a batch of requests."""

    hidden: np.ndarray  # (B, HIDDEN_DIM)
    prev: np.ndarray    # (B,) int64 token ids

    @classmethod
    def initial(cls, batch_size: int) -> "RNNState":
        return cls(
            hidden=np.zeros((batch_size, HIDDEN_DIM), dtype=np.float64),
            prev=np.full(batch_size, TOKEN_TO_ID[PAD], dtype=np.int64),
        )


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # x: (..., K), w: (K, O) -> (..., O). Two shape-independent choices:
    # * the contraction is an explicit sum over the feature axis (never a
    #   dot/matmul), so its accumulation order ignores batch dimensions;
    # * the bias is reshaped to (1, O) instead of relying on (..., O)+(O,)
    #   broadcasting, whose pairwise-addition order varies with the leading
    #   shape and would change rounding.
    return np.sum(x[..., :, None] * w, axis=-2) + np.asarray(b).reshape(1, -1)


def _softmax(logits: np.ndarray) -> np.ndarray:
    # Numerically stable softmax; identical scalar ops for any batch shape.
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def forward(weights: dict[str, np.ndarray], state: RNNState) -> np.ndarray:
    """One RNN step; returns per-request token probabilities (B, V)."""
    x = weights["embed"][state.prev]
    h_raw = _linear(x, weights["wxh"], np.zeros_like(weights["bh"]))
    h_raw = h_raw + _linear(state.hidden, weights["whh"], weights["bh"])
    hidden = np.tanh(h_raw)
    logits = _linear(hidden, weights["why"], weights["by"])
    probs = _softmax(logits)
    state.hidden = hidden
    return probs


def sample(probs: np.ndarray, rng: np.random.Generator) -> int:
    """One RNG call, one sampled token id."""
    return int(rng.choice(probs.shape[-1], p=probs))


def step_batch(
    weights: dict[str, np.ndarray],
    state: RNNState,
    rngs: list[np.random.Generator],
) -> np.ndarray:
    """Advance a whole batch by one token. Returns sampled ids (B,)."""
    probs = forward(weights, state)
    ids = np.empty(len(rngs), dtype=np.int64)
    for i, rng in enumerate(rngs):
        ids[i] = sample(probs[i], rng)
    state.prev = ids
    return ids


def step_single(
    weights: dict[str, np.ndarray],
    state: RNNState,
    rng: np.random.Generator,
) -> tuple[int, RNNState]:
    """Advance one request. This is the batched path with B=1."""
    ids = step_batch(weights, state, [rng])
    return int(ids[0]), state
