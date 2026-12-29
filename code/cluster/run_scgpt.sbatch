#!/bin/bash
#SBATCH --job-name=scgpt-embed
#SBATCH --output=scgpt-embed-%j.out
#SBATCH --error=scgpt-embed-%j.err
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#
# Embed a subsample of the immune atlas with scGPT, so the scFID floor can
# be measured in the space C2S-Scale actually uses.
#
# Before submitting, set these three:
#   DATA        the .h5ad to embed
#   CHECKPOINT  the unpacked scGPT whole-human checkpoint directory
#               (args.json, best_model.pt, vocab.json)
#   OUTDIR      where the .npy and its provenance sidecar are written
#
# The checkpoint is linked from the model zoo in github.com/bowang-lab/scGPT.
# A byte-identical mirror exists at huggingface.co/u-cellm/scGPT-whole-human;
# verify it against the official checksum before trusting it.

set -euo pipefail

DATA="${DATA:?set DATA to the .h5ad to embed}"
CHECKPOINT="${CHECKPOINT:?set CHECKPOINT to the scGPT model directory}"
OUTDIR="${OUTDIR:-$PWD/data/embeddings}"
N_CELLS="${N_CELLS:-60000}"
GROUP_KEY="${GROUP_KEY:-cell_type}"

module load cuda || true
source "${VENV:-$PWD/.venv}/bin/activate"

mkdir -p "$OUTDIR"

python - "$DATA" "$CHECKPOINT" "$OUTDIR" "$N_CELLS" "$GROUP_KEY" <<'PYEOF'
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "code"))

from scfid.data import load_h5ad, provenance_string
from scfid.embedders import embed_scgpt, save_embedding

data_path, checkpoint, outdir, n_cells, group_key = sys.argv[1:6]
n_cells = int(n_cells)

adata = load_h5ad(data_path)
print(f"loaded {adata.n_obs:,} cells x {adata.n_vars:,} genes", flush=True)

# Subsample before embedding: the floor needs a few thousand cells per
# population, not the whole atlas, and GPU hours are the scarce resource.
rng = np.random.default_rng(0)
if adata.n_obs > n_cells:
    keep = np.sort(rng.choice(adata.n_obs, n_cells, replace=False))
    adata = adata[keep]
adata = adata.to_memory() if adata.isbacked else adata
print(f"embedding {adata.n_obs:,} cells ...", flush=True)

embedding = embed_scgpt(adata, checkpoint=checkpoint, device="cuda")

out = Path(outdir)
save_embedding(
    out / "conde2022_scgpt.npy",
    embedding,
    provenance_string(data_path, embedding.shape[0], "scGPT", embedding.shape[1]),
)
np.save(out / "conde2022_scgpt_labels.npy", np.asarray(adata.obs[group_key].astype(str)))
print(f"wrote {out / 'conde2022_scgpt.npy'} with shape {embedding.shape}", flush=True)
PYEOF

echo "done. Stage the .npy files back, then run:"
echo "  python code/experiments/p5_scgpt_floor.py \\"
echo "    $OUTDIR/conde2022_scgpt.npy $OUTDIR/conde2022_scgpt_labels.npy"
