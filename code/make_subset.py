import sys
import numpy as np
import anndata as ad

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
a = ad.read_h5ad(src, backed="r")
print(f"source: {a.n_obs:,} cells x {a.n_vars:,} genes", flush=True)
rng = np.random.default_rng(0)          # same seed as the sbatch job
keep = np.sort(rng.choice(a.n_obs, n, replace=False))
sub = a[keep].to_memory()
print(f"subset: {sub.n_obs:,} cells; cell types kept: {sub.obs['cell_type'].nunique()}", flush=True)
sub.write_h5ad(dst, compression="gzip")
print("wrote", dst, flush=True)
