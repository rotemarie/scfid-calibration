#!/bin/bash
#SBATCH --job-name=scgpt-install
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --partition=main

module load anaconda
source activate $HOME/scfid-env

echo "=== attempt 1: plain pip install scgpt ==="
pip install --no-cache-dir scgpt 2>&1 | tail -40

echo "=== can we import it? ==="
python -c "import scgpt; print(\"scgpt\", scgpt.__version__)" 2>&1 | tail -15

echo "=== what does the embed path need? ==="
python -c "from scgpt.tasks import embed_data; print(\"embed_data import OK\")" 2>&1 | tail -15
echo "SCGPT_ATTEMPT_DONE"
