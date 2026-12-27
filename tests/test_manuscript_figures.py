"""Manuscript figures (RM13): each figure function writes its PNG and SVG.

ALL DATA HERE IS SYNTHETIC: tiny hand-made frames with the columns each loader returns; no value is a result.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from rna_age import manuscript_figures as mf


@pytest.fixture(autouse=True)
def _style() -> None:
    mf.style()


def _written(paths: list[Path]) -> None:
    assert len(paths) == 2
    assert {p.suffix for p in paths} == {".png", ".svg"}
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_fig1(tmp_path: Path) -> None:
    d = mf.Fig1Data(  # synthetic
        by_source=pl.DataFrame({"source": ["archs4", "gtex"], "samples": [100, 40]}),
        by_tissue=pl.DataFrame({"tissue_class": ["blood", "brain_cns"], "samples": [60, 30]}),
        age_hist=pl.DataFrame({"age_bin": [20, 25, 25], "is_pseudobulk": [False, False, True], "samples": [5, 7, 2]}),
        splits=pl.DataFrame({"split": ["train", "val", "test"], "samples": [90, 30, 20], "studies": [9, 3, 2]}),
        totals=pl.DataFrame({"eligible": [150], "in_splits": [140], "duplicates": [10]}),
    )
    _written(mf.fig1(d, out=tmp_path))


def test_fig2(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    age = rng.uniform(1, 90, 300)
    d = mf.Fig2Data(  # synthetic
        test=pl.DataFrame({"age_years": age, "pred": age + rng.normal(0, 5, 300)}),
        overall=pl.DataFrame({"mae": [4.0], "r": [0.9], "samples": [300], "studies": [10], "median_ae": [3.0]}),
        tissue=pl.DataFrame({"group": ["gut", "blood", "tiny"], "mae": [3.0, 5.0, 9.0], "samples": [50, 80, 3],
                             "studies": [2, 4, 1]}),
        clocks=pl.DataFrame({"comparison": ["A", "A", "B", "B", "B"], "clock": ["ours", "tAge", "ours", "X", "Y"],
                             "r_delta": [0.7, 0.3, 0.6, 0.2, 0.3], "n": [10, 10, 20, 20, 20], "groups": [2] * 5}),
    )  # fmt: skip
    _written(mf.fig2(d, out=tmp_path))


def test_fig3(tmp_path: Path) -> None:
    cats = pl.DataFrame({  # synthetic
        "clock": ["health clock", "plain clock"] * 2, "category": ["all_aging_linked"] * 2 + ["kidney"] * 2,
        "studies": [5, 5, 1, 1], "cases": [50, 50, 9, 9], "within_study_gap": [2.0, 0.5, 1.0, -0.5],
        "ci_low": [1.0, -0.5, float("nan"), float("nan")], "ci_high": [3.0, 1.5, float("nan"), float("nan")],
        "null_mean": [0.0, 0.1, 0.0, 0.0], "null_p": [0.01, 0.2, 0.3, 0.6],
    })  # fmt: skip
    seeds = pl.DataFrame({"within_study_gap": [2.0, 2.2], "ci_low": [1.0, 1.1], "ci_high": [3.0, 3.1],
                          "label": ["seed 0", "mean of 3 seeds"]})  # fmt: skip
    comp = pl.DataFrame({"cases": ["all", "all"], "model": ["raw", "composition-adjusted"], "case_gap": [2.0, 1.5],
                         "ci_low": [1.0, 0.5], "ci_high": [3.0, 2.5], "studies": [4, 4]})  # fmt: skip
    _written(mf.fig3(mf.Fig3Data(per_study=None, categories=cats, seeds=seeds, composition=comp), out=tmp_path))
    studies = pl.DataFrame({"category": ["all_aging_linked"] * 4, "study_id": list("ABCD"),  # synthetic
                            "n_case": [5, 6, 7, 8], "n_ctrl": [5, 5, 5, 5], "gap": [-1.0, 1.0, 2.5, 4.0]})  # fmt: skip
    draws = pl.DataFrame({"category": ["all_aging_linked"] * 50, "draw": list(range(50)),  # synthetic
                          "gap": np.linspace(-1, 1, 50)})  # fmt: skip
    _written(mf.fig3(mf.Fig3Data(per_study=studies, categories=cats, seeds=seeds, composition=comp,
                                 null_draws=draws), out=tmp_path / "with"))  # fmt: skip


def test_fig4(tmp_path: Path) -> None:
    stage = pl.DataFrame({"clock": ["health clock", "plain clock"] * 2, "test": ["braak_ad"] * 2 + ["mmse"] * 2,
                          "rho": [0.5, 0.3, 0.0, -0.1], "p": [0.001, 0.01, 0.5, 0.3], "n": [100] * 4})  # synthetic
    iv = pl.DataFrame({"clock": ["health clock", "plain clock"], "test": ["rygb_muscle"] * 2, "delta": [4.0, 3.0],
                       "p": [0.9, 0.9], "n": [20, 20], "design": ["groups", "groups"]})  # synthetic
    _written(mf.fig4(mf.Fig4Data(stage=stage, interventions=iv), out=tmp_path))


def test_fig5(tmp_path: Path) -> None:
    comp = pl.DataFrame({"cohort": ["3faad104"] * 4, "tissue": ["blood"] * 4,  # synthetic
                         "representation": ["natural", "fixed_composition", "composition_only", "cd4"],
                         "n": [100] * 4, "pearson_r": [0.8, 0.78, 0.3, 0.8]})
    models = ["ridge", "enet", "gbm", "tabicl-2000g"]
    rows = [{"cohort": c, "model": m, "n": 100, "mae": mae, "ref": ref, "vs_ref": 0.0 if m == ref else -1.0,
             "lo": -1.5, "hi": -0.5} for c in ("3faad104", "c838aec3") for m, mae in zip(models, (8, 7, 9, 6),
             strict=True) for ref in ("ridge", "enet", "gbm")]  # fmt: skip
    same = pl.DataFrame({"dataset": ["3faad104", "terekhov"], "n": [100, 50], "r_sc": [0.8, 0.85],
                         "r_bulk": [0.84, 0.9], "sc_model": ["tabicl-2000g"] * 2})  # synthetic
    _written(mf.fig5(mf.Fig5Data(composition=comp, tabular=pl.DataFrame(rows), same_donors=same), out=tmp_path))


def test_fig6(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    n = 60
    shifts = pl.DataFrame({"culture_condition": ["Rest"] * n, "perturbed_gene_name": [f"G{i}" for i in range(n)],
                           "shift": rng.normal(0, 3, n), "coef_mean": rng.normal(0, 0.002, n)})  # synthetic
    check = pl.DataFrame({"culture_condition": ["Rest"], "n": [n], "rho": [0.3], "p": [0.01], "n_top": [12],
                          "rho_top": [0.4], "p_top": [0.1], "validated": [True]})  # synthetic
    hits = pl.DataFrame({"culture_condition": ["Rest"] * n, "perturbed_gene_name": [f"G{i}" for i in range(n)],
                         "residual": rng.normal(0, 5, n), "q": rng.uniform(1e-6, 1, n),
                         "replicated": [i < 3 for i in range(n)]})  # synthetic
    _written(mf.fig6(mf.Fig6Data(shifts=shifts, check=check, hits=hits), out=tmp_path))


def test_fig7(tmp_path: Path) -> None:
    types = pl.DataFrame({  # synthetic
        "condition": ["Alzheimer disease", "Alzheimer disease", "Down syndrome"],
        "cohort": ["37a17b78", "5e57cd50", "GSE190125"], "type": ["astrocyte", "astrocyte", "blood"],
        "clock": ["own", "external:brain", "bulk-run"], "subset": [None, None, "adults"],
        "delta_years": [5.0, 40.0, 10.0], "lo": [2.0, -50.0, 8.0], "hi": [8.0, 90.0, 12.0],
        "verdict": [None, "inconclusive", "hold"], "counted": [False, True, True],
        "n_case": [30, 10, 20], "n_control": [20, 8, 15],
    })
    meta = pl.DataFrame({"condition": ["CMV seropositive"] * 2, "type": ["B", "CD8 T - monocyte"],  # synthetic
                         "prediction": ["no_acceleration", "accelerates"], "k": [2, 2],
                         "cohorts": ["ff4235bb:own, 789ad837:external:blood"] * 2, "n_case": [10, 10],
                         "n_control": [8, 8], "delta_z": [-0.4, 0.4], "lo_z": [-0.6, 0.1], "hi_z": [-0.1, 0.7],
                         "i2": [0.0, 0.1], "verdict_z": ["fail", "hold"]})
    _written(mf.fig7(mf.Fig7Data(types=types, meta=meta), out=tmp_path))


def test_placeholder_names_missing_table(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    mf.placeholder(ax, "Per-study gaps", "some_table.parquet")
    texts = [t.get_text() for t in ax.texts]
    assert any("some_table.parquet" in t for t in texts)
    _written(mf.save(fig, 99, "placeholder", tmp_path))
