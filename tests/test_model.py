"""Determinism and batching tests for the fixed-weight word model."""

import numpy as np
import pytest

from app.model import (
    RNNState,
    build_weights,
    forward,
    save_weights,
    load_weights,
    step_batch,
    step_single,
)
from app.vocab import TOKEN_TO_ID, VOCAB_SIZE, encode


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    w = build_weights()
    path = tmp_path_factory.mktemp("model") / "w.npz"
    save_weights(str(path), w)
    return load_weights(str(path))


def _generate_reference(weights, seed: int, prompt_ids: list[int],
                        length: int) -> list[int]:
    """Independent, straightforward reference implementation."""
    rng = np.random.default_rng(seed)
    state = RNNState.initial(1)
    for tid in prompt_ids:  # prime prompt deterministically, no RNG calls
        state.prev = np.array([tid], dtype=np.int64)
        forward(weights, state)
    out = []
    for _ in range(length):
        probs = forward(weights, state)
        token = int(rng.choice(VOCAB_SIZE, p=probs[0]))
        out.append(token)
        state.prev = np.array([token], dtype=np.int64)
    return out


def test_weights_are_deterministic():
    a = build_weights()
    b = build_weights(42)
    c = build_weights()
    assert all(np.array_equal(a[k], c[k]) for k in a)
    assert not np.array_equal(a["embed"], b["embed"])


def test_step_single_is_batch_one(weights):
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    s1 = RNNState.initial(1)
    s2 = RNNState.initial(1)
    s1.prev = np.array([3], dtype=np.int64)
    s2.prev = np.array([3], dtype=np.int64)
    id1, _ = step_single(weights, s1, rng1)
    id2 = step_batch(weights, s2, [rng2])[0]
    assert id1 == id2
    np.testing.assert_array_equal(s1.hidden, s2.hidden)


def test_solo_and_mixed_batch_identical(weights):
    """The core requirement: same input -> same tokens alone or batched."""
    prompts = ["the model continues", "note", "a small batch test"]
    seeds = [1, 99, 2026]
    length = 30

    # Solo reference runs.
    solo = []
    for prompt, seed in zip(prompts, seeds):
        solo.append(_generate_reference(weights, seed, encode(prompt), length))

    # Mixed run: start first two, then insert the third mid-flight, then
    # let the third finish alone (tests both growing and shrinking batches).
    rngs = [np.random.default_rng(s) for s in seeds]
    states = [RNNState.initial(1) for _ in seeds]
    encoded = [encode(p) for p in prompts]
    for st, ids in zip(states[:2], encoded[:2]):
        for tid in ids:
            st.prev = np.array([tid], dtype=np.int64)
            forward(weights, st)
    mixed = [[], [], []]

    def run_phase(slots, steps):
        for _ in range(steps):
            bs = RNNState(
                hidden=np.concatenate([states[i].hidden for i in slots]),
                prev=np.concatenate([states[i].prev for i in slots]),
            )
            out = step_batch(weights, bs, [rngs[i] for i in slots])
            for j, i in enumerate(slots):
                states[i].hidden = bs.hidden[j:j + 1].copy()
                states[i].prev = bs.prev[j:j + 1].copy()
                mixed[i].append(int(out[j]))

    # Phase A: two-request batch for 10 tokens.
    run_phase([0, 1], 10)

    # Insert request 2 (prime its prompt, then join the batch).
    for tid in encoded[2]:
        states[2].prev = np.array([tid], dtype=np.int64)
        forward(weights, states[2])

    # Phase B: three-request batch for 20 tokens.
    run_phase([0, 1, 2], 20)

    # Phase C: request 2 finishes by itself for the last 10 tokens.
    run_phase([2], 10)

    for i in range(3):
        assert len(mixed[i]) == length
        assert mixed[i] == solo[i], f"request {i} diverged"


def test_batch_shape_does_not_change_numbers(weights):
    """Bit-exact check: same state inside batches of different sizes."""
    rng_a = np.random.default_rng(5)
    rng_b = np.random.default_rng(5)
    s = RNNState.initial(1)
    s.prev = np.array([TOKEN_TO_ID["model"]], dtype=np.int64)

    # Snapshot the starting state; each path must consume it exactly once.
    start_hidden = s.hidden.copy()
    start_prev = s.prev.copy()

    # Solo forward.
    solo_state = RNNState(start_hidden.copy(), start_prev.copy())
    probs_solo = forward(weights, solo_state)
    solo_pick = int(rng_a.choice(VOCAB_SIZE, p=probs_solo[0]))

    # Same request as slot 0 of a 4-request batch (other slots differ).
    other = RNNState.initial(3)
    other.prev = np.array([2, 7, 20], dtype=np.int64)
    batch = RNNState(
        hidden=np.concatenate([start_hidden, other.hidden]),
        prev=np.concatenate([start_prev, other.prev]),
    )
    rngs = [rng_b, np.random.default_rng(100),
            np.random.default_rng(101), np.random.default_rng(102)]
    probs_batch = forward(weights, batch)
    batch_pick = int(rngs[0].choice(VOCAB_SIZE, p=probs_batch[0]))

    np.testing.assert_array_equal(probs_solo[0], probs_batch[0])
    np.testing.assert_array_equal(solo_state.hidden[0], batch.hidden[0])
    assert solo_pick == batch_pick
    assert rng_a.bit_generator.state == rng_b.bit_generator.state
