"""Embedders.

scFID is defined in whatever space the embedder produces, and its value is
scale-dependent on that space.  A floor measured in PCA units cannot be set
beside a number published in scGPT units; only the dimensionless
floor-normalised ratio travels between them.  That is why this module
exists, and why the scGPT path matters even though PCA is enough to
characterise the estimator.

scGPT needs a GPU in practice.  Nothing here imports torch at module level,
so the rest of the project -- and its tests -- run on a laptop without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scfid.data import check_embedding

__all__ = ["embed_scgpt", "embed_scvi", "load_embedding", "save_embedding"]

SCGPT_DIM = 512


def _forward(adata, checkpoint: str, batch_size: int, device: str) -> np.ndarray:
    """Run scGPT over the cells and return raw cell embeddings.

    Split out so the shape contract can be tested without a checkpoint or a
    GPU: the tests monkeypatch this function.
    """
    import scgpt  # noqa: F401  (import error here is the useful signal)
    from scgpt.tasks import embed_data

    embedded = embed_data(
        adata_or_file=adata,
        model_dir=Path(checkpoint),
        gene_col="index",
        batch_size=batch_size,
        device=device,
        return_new_adata=True,
    )
    return np.asarray(embedded.X, dtype=np.float64)


def embed_scgpt(
    adata,
    checkpoint: str,
    batch_size: int = 64,
    device: str = "cuda",
    n_dims: int = SCGPT_DIM,
) -> np.ndarray:
    """Cell embeddings from a pretrained scGPT checkpoint, as (n_cells, 512).

    The shape is checked rather than trusted: a silently wrong embedding
    width would make every downstream scFID value meaningless while still
    producing numbers.
    """
    out = np.asarray(_forward(adata, checkpoint, batch_size, device), dtype=np.float64)
    if out.ndim != 2 or out.shape[1] != n_dims:
        raise ValueError(
            f"scGPT embedding must be (n_cells, {n_dims}); got {out.shape}"
        )
    if out.shape[0] != adata.n_obs:
        raise ValueError(
            f"scGPT returned {out.shape[0]} rows for {adata.n_obs} cells"
        )
    check_embedding(out)
    return out


def embed_scvi(adata, n_latent: int = 30, seed: int = 0, max_epochs: int = 100) -> np.ndarray:
    """scVI latent representation: a learned, non-linear alternative to PCA."""
    import scvi

    scvi.settings.seed = seed
    a = adata.to_memory() if adata.isbacked else adata.copy()
    scvi.model.SCVI.setup_anndata(a)
    model = scvi.model.SCVI(a, n_latent=n_latent)
    model.train(max_epochs=max_epochs)
    out = np.asarray(model.get_latent_representation(), dtype=np.float64)
    check_embedding(out)
    return out


def save_embedding(path: str | Path, embedding: np.ndarray, provenance: str) -> None:
    """Write an embedding with a provenance sidecar beside it.

    Every number this project reports has to say where it came from; an
    embedding on disk with no provenance is how synthetic results got
    reported as real once already.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(embedding, dtype=np.float64))
    with open(path.with_suffix(".provenance.json"), "w") as fh:
        json.dump(
            {
                "provenance": provenance,
                "shape": list(np.asarray(embedding).shape),
            },
            fh,
            indent=2,
        )


def load_embedding(path: str | Path) -> tuple[np.ndarray, str]:
    """Load an embedding and its provenance string. Both are required."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no embedding at {path}")
    embedding = np.load(path)
    sidecar = path.with_suffix(".provenance.json")
    if not sidecar.exists():
        raise FileNotFoundError(
            f"embedding at {path} has no provenance sidecar; refusing to use it"
        )
    with open(sidecar) as fh:
        provenance = json.load(fh)["provenance"]
    check_embedding(embedding)
    return embedding, provenance
