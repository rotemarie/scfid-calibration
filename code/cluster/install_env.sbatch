#!/bin/bash
#SBATCH --job-name=scfid-install
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=main

set -x
echo "node: $(hostname)"
curl -sS -m 15 -o /dev/null -w "internet-from-compute: %{http_code}\n" https://pypi.org || echo "internet: BLOCKED"

module load anaconda
source activate $HOME/scfid-env
python -V

pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121
pip install --no-cache-dir scanpy anndata numpy scipy scikit-learn

python -c "import torch, scanpy, anndata; print(\"OK\", torch.__version__, scanpy.__version__)"
echo "BASE_INSTALL_DONE"
