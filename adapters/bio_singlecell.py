"""Single-cell expression analysis with Scanpy.

A standard scRNA-seq pipeline run on the matrix you supply: filtering, normalisation,
PCA, a neighbourhood graph, Leiden clustering and marker genes. Nothing is pretrained;
every number comes from your data (or, for the example, from locally generated data).
"""
from __future__ import annotations

import hashlib
import io

from .base import Adapter, AdapterError, InputError
from .physics_fem import _enum, _num

MAX_CELLS = 20000
MAX_GENES = 20000


class ScanpyAdapter(Adapter):
    packages = ("scanpy", "anndata", "numpy", "scipy", "leidenalg")

    def task_bio_single_cell(self, inputs, params):
        import numpy as np
        import scanpy as sc

        sc.settings.verbosity = 0
        csv = inputs.get("counts_csv")
        if csv:
            adata, source = self._from_csv(str(csv))
            dataset_hash = hashlib.sha256(str(csv).encode()).hexdigest()[:16]
        else:
            name = _enum(inputs, "example_dataset", ("blobs",), "blobs")
            adata = sc.datasets.blobs(n_variables=50, n_centers=4, n_observations= 400, cluster_std=1.0)
            adata.X = np.abs(np.asarray(adata.X))      # counts are non-negative
            adata.var_names = [f"gene_{i}" for i in range(adata.n_vars)]
            adata.obs_names = [f"cell_{i}" for i in range(adata.n_obs)]
            source = f"locally generated Scanpy example dataset '{name}' (Gaussian blobs, not real expression data)"
            dataset_hash = f"example:{name}"

        min_genes = _num(params, "min_genes", 1, 0, 10 ** 6, int)
        min_cells = _num(params, "min_cells", 1, 0, 10 ** 6, int)
        n_top = _num(params, "n_top_genes", 0, 0, MAX_GENES, int)
        n_pcs = _num(params, "n_pcs", 20, 2, 100, int)
        n_neighbors = _num(params, "n_neighbors", 15, 2, 100, int)
        resolution = _num(params, "resolution", 1.0, 0.01, 20.0)
        seed = _num(params, "seed", 0, 0, 2 ** 31 - 1, int)

        n_cells_in, n_genes_in = adata.n_obs, adata.n_vars
        sc.pp.filter_cells(adata, min_genes=min_genes)
        sc.pp.filter_genes(adata, min_cells=min_cells)
        if adata.n_obs < 10 or adata.n_vars < 5:
            raise InputError(f"after filtering only {adata.n_obs} cells and {adata.n_vars} genes remain; relax "
                             "'min_genes' and 'min_cells' or supply a larger matrix")
        adata.layers["counts"] = adata.X.copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        hvg_used = False
        if n_top and n_top < adata.n_vars:
            sc.pp.highly_variable_genes(adata, n_top_genes=n_top)
            adata = adata[:, adata.var.highly_variable].copy()
            hvg_used = True
        sc.pp.scale(adata, max_value=10)
        n_pcs_eff = int(min(n_pcs, adata.n_vars - 1, adata.n_obs - 1))
        sc.tl.pca(adata, n_comps=n_pcs_eff, random_state=seed)
        sc.pp.neighbors(adata, n_neighbors=int(min(n_neighbors, adata.n_obs - 1)), n_pcs=n_pcs_eff, random_state=seed)
        try:
            sc.tl.leiden(adata, resolution=resolution, random_state=seed, flavor="igraph", n_iterations=2, directed=False)
        except Exception as e:  # noqa: BLE001
            raise AdapterError(f"Leiden clustering failed: {str(e)[:300]}") from None
        labels = adata.obs["leiden"].astype(str)
        sizes = labels.value_counts().sort_index()

        markers = {}
        if sizes.size > 1 and (sizes >= 3).all():
            try:
                sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon")
                res = adata.uns["rank_genes_groups"]
                for group in sizes.index:
                    markers[group] = [
                        {"gene": str(res["names"][group][i]),
                         "score": round(float(res["scores"][group][i]), 4),
                         "log2_fold_change": round(float(res["logfoldchanges"][group][i]), 4),
                         "p_value_adjusted": float(res["pvals_adj"][group][i])}
                        for i in range(min(5, len(res["names"][group])))]
            except Exception:  # noqa: BLE001
                markers = {}

        var_ratio = [float(x) for x in adata.uns["pca"]["variance_ratio"]]
        return {
            "outputs": {
                "method": ("Scanpy pipeline: filter, normalise to 10,000 counts per cell, log1p, "
                           + ("select highly variable genes, " if hvg_used else "")
                           + f"scale, PCA ({n_pcs_eff} components), kNN graph, Leiden clustering at resolution {resolution}"),
                "source": source,
                "dataset_hash": dataset_hash,
                "input_shape": {"cells": n_cells_in, "genes": n_genes_in},
                "after_filtering": {"cells": int(adata.n_obs), "genes": int(adata.n_vars)},
                "n_principal_components": {"value": n_pcs_eff, "unit": "count"},
                "variance_ratio": {"value": var_ratio, "unit": "fraction",
                                   "description": "Fraction of variance explained by each principal component"},
                "pc1_variance_ratio": {"value": var_ratio[0] if var_ratio else None, "unit": "fraction"},
                "cumulative_variance": {"value": round(float(sum(var_ratio)), 5), "unit": "fraction"},
                "n_clusters": {"value": int(sizes.size), "unit": "count"},
                "cluster_sizes": {str(k): int(v) for k, v in sizes.items()},
                "marker_genes": markers or None,
                "cell_clusters": {str(c): str(labels[c]) for c in list(adata.obs_names)[:2000]},
                "settings": {"min_genes": min_genes, "min_cells": min_cells, "n_top_genes": n_top or None,
                             "n_neighbors": n_neighbors, "resolution": resolution, "seed": seed},
                "deterministic": False,
            },
            "warnings": [
                "The number of clusters is set by the resolution, the neighbourhood size and the preprocessing. It is "
                "a property of those choices, not of the data; report them with any cluster count.",
                "Clusters are unlabelled. Assigning cell types to them needs marker knowledge this task does not have.",
                "Marker p-values come from a Wilcoxon test between clusters defined by the same data, so they are "
                "inflated by double dipping and must not be read as calibrated significance.",
            ] + ([f"The example dataset is Gaussian blobs generated locally. It exercises the pipeline; it is not "
                  "expression data and carries no biology."] if dataset_hash.startswith("example:") else [])
              + (["Only the first 2000 cell-to-cluster assignments are returned."] if adata.n_obs > 2000 else []),
        }

    @staticmethod
    def _from_csv(text):
        import anndata as ad
        import numpy as np
        import pandas as pd
        try:
            df = pd.read_csv(io.StringIO(text), index_col=0)
        except Exception as e:  # noqa: BLE001
            raise InputError(f"'counts_csv' could not be parsed as CSV: {e}") from None
        if df.empty:
            raise InputError("'counts_csv' parsed to an empty table")
        num = df.select_dtypes(include=[np.number])
        if num.shape != df.shape:
            dropped = [c for c in df.columns if c not in num.columns]
            raise InputError(f"these columns are not numeric: {dropped[:5]}. The first column must hold gene names "
                             "and every other column a cell's counts.")
        if num.shape[0] > MAX_GENES or num.shape[1] > MAX_CELLS:
            raise InputError(f"the matrix is {num.shape[0]} genes x {num.shape[1]} cells; this deployment handles up "
                             f"to {MAX_GENES} x {MAX_CELLS}")
        if (num.values < 0).any():
            raise InputError("the matrix contains negative values, so it is not a count matrix")
        adata = ad.AnnData(X=num.T.values.astype(np.float32))
        adata.obs_names = [str(c) for c in num.columns]
        adata.var_names = [str(i) for i in num.index]
        return adata, f"uploaded count matrix ({num.shape[0]} genes x {num.shape[1]} cells)"
