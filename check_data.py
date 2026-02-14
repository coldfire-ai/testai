
import scanpy as sc
import pandas as pd
import numpy as np
import os

def check_pbmc():
    try:
        adata = sc.datasets.pbmc3k()
        print(f"Loaded PBMC3k: {adata.shape}")
        # Check if X is integers (counts)
        is_int = np.all(np.equal(np.mod(adata.X.data, 1), 0))
        print(f"Is integer counts: {is_int}")
        return True
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    check_pbmc()
