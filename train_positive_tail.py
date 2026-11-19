"""Run the unchanged trainer with an explicit versioned sampling dependency."""
from __future__ import annotations

import sys


def main():
    import controlled_sampling as original
    import positive_tail_sampling as sampler
    # train_multitask imports the dependency inside its training/callback paths.
    # V1 policies delegate byte-for-byte to the original implementation; V4 is
    # restricted to audited, capped positive-group allocations. No trainer edit.
    sys.modules["controlled_sampling"] = sampler
    try:
        import train_multitask
        train_multitask.main()
    finally:
        sys.modules["controlled_sampling"] = original


if __name__ == "__main__":
    main()
