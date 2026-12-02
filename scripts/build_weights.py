"""Build the deterministic fixed-weight model file (weights.npz)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import WEIGHTS_FILE, build_weights, save_weights  # noqa: E402


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parent.parent / "app" / WEIGHTS_FILE
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    save_weights(str(out), build_weights())
    print(f"wrote deterministic weights to {out}")


if __name__ == "__main__":
    main()
