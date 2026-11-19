"""Original trainer with a versioned MILK sampling dependency; no model edits."""
import sys


def main():
    import controlled_sampling as original
    import milk_diversity_sampling as sampler
    sys.modules['controlled_sampling'] = sampler
    try:
        import train_multitask
        train_multitask.main()
    finally:
        sys.modules['controlled_sampling'] = original


if __name__ == '__main__':
    main()
