#!/bin/bash
#SBATCH --job-name=scgpt-embed
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=main

set -euo pipefail
echo "node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

module load anaconda
module load cuda/12.1
source activate $HOME/scfid-env

cd $HOME/scfid-calibration
export DATA=$HOME/scfid-calibration/data/raw/conde2022_subset60k.h5ad
export CHECKPOINT=$HOME/scgpt-checkpoints/whole-human
export OUTDIR=$HOME/scfid-calibration/data/embeddings
mkdir -p $OUTDIR

python - "$DATA" "$CHECKPOINT" "$OUTDIR" <<"PYEOF"
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd() / "code"))
from scfid.data import load_h5ad, provenance_string
from scfid.embedders import embed_scgpt, save_embedding

data_path, checkpoint, outdir = sys.argv[1:4]
adata = load_h5ad(data_path)
adata = adata.to_memory() if adata.isbacked else adata
print(f"loaded {adata.n_obs:,} cells x {adata.n_vars:,} genes", flush=True)

# The atlas is keyed on ENSEMBL ids; scGPT vocabulary is keyed on symbols.
adata.var["ensembl_id"] = adata.var_names
adata.var_names = adata.var["gene_symbols"].astype(str)
adata.var_names_make_unique()

vocab = json.loads((Path(checkpoint) / "vocab.json").read_text())
in_vocab = sum(1 for g in adata.var_names if g in vocab)
print(f"genes matching scGPT vocab: {in_vocab:,} / {adata.n_vars:,} "
      f"({100*in_vocab/adata.n_vars:.1f}%)", flush=True)
if in_vocab < 1000:
    raise SystemExit(f"only {in_vocab} genes matched the vocabulary; aborting")

embedding = embed_scgpt(adata, checkpoint=checkpoint, device="cuda")
out = Path(outdir)
save_embedding(out / "conde2022_scgpt.npy", embedding,
               provenance_string(data_path, embedding.shape[0], "scGPT", embedding.shape[1]))
np.save(out / "conde2022_scgpt_labels.npy", np.asarray(adata.obs["cell_type"].astype(str)))
print(f"WROTE shape={embedding.shape}", flush=True)
PYEOF
echo EMBED_DONE
