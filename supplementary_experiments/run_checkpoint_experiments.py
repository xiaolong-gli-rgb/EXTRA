"""MOSI supplementary experiments using the EXTRA weights."""

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from checkpoint_experiments.suite import main

if __name__ == "__main__":
    main("EXTRA", PROJECT, PROJECT)
