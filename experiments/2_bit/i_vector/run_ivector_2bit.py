import sys
import os
import multiprocessing

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from src.experiments.ml_sweeps import run_ivector

if __name__ == "__main__":
    multiprocessing.freeze_support()
    print("=== 2-BIT I-VECTOR SWEEP ===")
    for scheme in [2, 3, 4, 5]:
        run_ivector(bit_depth=2, scheme=scheme)
