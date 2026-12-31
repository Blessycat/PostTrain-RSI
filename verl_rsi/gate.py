"""Legacy worker entry point and imports for existing scripts."""
import sys

from posttrain_rsi.tasks.rl_worker import (
    ROOT, __getattr__, evaluate, git, main, read_knobs, validate_tree,
)

if __name__ == "__main__":
    sys.exit(main())
