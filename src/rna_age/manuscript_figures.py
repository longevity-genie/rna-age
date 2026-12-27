"""Manuscript figures 1-7 (RM13 draft, ``data/output/manuscript/draft.md`` sections 2.1-2.8).

One ``load_figN`` per figure reads the tables on disk (its docstring names every file and run id), one ``figN``
draws it from those polars frames and writes ``figN_<slug>.png`` (300 dpi) and ``.svg`` under
``data/output/manuscript/figures/``. No figure computes a new result: every plotted value is a row of a table
written by the pipeline; the loaders only filter, join and count. Where a needed table does not exist, the panel is
drawn as a titled placeholder that names the missing table.

Style: the validated reference palette of the dataviz method (categorical slots 1-3 blue, orange, aqua; at most three
colours per panel, always with a second encoding by marker shape or direct label), black text, hairline axes,
sized for a two-column journal page (7.2 in wide).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from rna_age.paths import DOWNLOAD, INTERIM, OUTPUT  # noqa: E402

log = logging.getLogger(__name__)

OUT = OUTPUT / "manuscript" / "figures"
SUMMARY = OUTPUT / "summary"
RUNS = OUTPUT / "runs"

HEADLINE = "20261111-0747-ens-mlp3t2-plus-atlasft2"
HEALTH = "20261112-0022-ens-atlasft-rank1-3s"
HEALTH_STAGE = "20261111-0747-ens-health3t2-plus-atlasft-rank1"  # the health ensemble biology_tests.parquet scored
HEALTH_SEEDS = (
    "20261111-1233-atlas-ft-u4-rank1-s0-t2",
    "20261111-0659-atlas-ft-u4-rank1-s1-t2",
    "20261111-0717-atlas-ft-u4-rank1-s2",
)
DECONV_RUN = "20261110-1439-health-mlp-rank1-head-s0"  # the only health-aware run with a composition adjustment
CLOCK_COMPARE_RUN = "20261110-0549-ens-mlp20k-trainall-7"  # latest run with both tAge and ClockBase tables

# ink and palette (reference instance of the dataviz skill, light mode; print background is white)
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"  # validated all-pairs (CVD dE >= 9.2), used with marker shapes
GREY = "#898781"
SEQ = "Blues"
WIDE, MID = 7.2, 4.8  # inches: two-column and 1.5-column width

SOURCE_NAMES = {
    "archs4": "ARCHS4 (GEO/SRA bulk)",
    "gtex": "GTEx v10 (bulk)",
    "bgee": "Bgee (bulk)",
    "census_pseudobulk": "CELLxGENE (pseudobulk)",
    "terekhova2023": "Terekhova PBMC (pseudobulk)",
}
TISSUE_NAMES = {
    "brain_cns": "brain / CNS",
    "pbmc": "PBMC",
    "plasma_cfrna": "plasma cell-free RNA",
    "bone_joint": "bone / joint",
    "bone_marrow": "bone marrow",
    "sorted_immune_cells": "sorted immune cells",
    "skeletal_muscle": "skeletal muscle",
    "other": "other (unclassified)",
}
COHORT_NAMES = {
    "3faad104": "OneK1K",
    "c838aec3": "AIDA",
    "218acb0f": "Lupus (Perez 2022)",
    "9dbab10c": "COVID-19 (Ren 2021)",
    "terekhov": "Terekhova whole blood",
    "terekhova2023": "Terekhova whole blood",
    "37a17b78": "PsychAD (MSSM)",
    "5c97eeeb": "PsychENCODE HBCC",
    "5e57cd50": "PsychAD (RADC)",
    "37a17b78-pd": "PsychAD, Parkinson's donors",
    "d3cb449b": "Multi-region Parkinson's atlas",
    "cff99df2-pooled": "Layer-4 resilience cohort",
    "cff99df2": "Layer-4 resilience cohort",
    "seaad-niaaa": "SEA-AD (NIA-AA split)",
    "seaad-adnc": "SEA-AD (ADNC)",
    "ff4235bb": "Allen aging cohort",
    "789ad837": "ALTRA cohort",
    "e51bae9a": "T2D islet atlas",
    "GSE190125": "Down syndrome blood (GSE190125)",
    "GSE111016": "Sarcopenia muscle (GSE111016)",
    "GSE167186": "Sarcopenia muscle (GSE167186)",
    "GSE202295": "T2D muscle (GSE202295)",
}
CATEGORY_NAMES = {
    "all_aging_linked": "all aging-linked",
    "all": "all diseases",
    "autoimmune_inflammatory": "autoimmune / inflammatory",
    "neurodegenerative": "neurodegenerative",
    "infection": "infection",
    "metabolic": "metabolic",
    "psychiatric": "psychiatric",
    "cardiovascular": "cardiovascular",
    "fibrotic_lung": "fibrotic lung",
    "kidney": "kidney",
}
STAGE_NAMES = {
    "braak_ad": "Alzheimer's, Braak stage",
    "liver_fibrosis_a": "Liver fibrosis stage, cohort A",
    "liver_fibrosis_b": "Liver fibrosis stage, cohort B",
    "liver_nas": "Liver NAFLD activity score",
    "lewy_stage": "Parkinson's, Lewy stage",
    "heart_failure_nyha": "Heart failure class (NYHA)",
    "lung_severity": "Lung disease severity",
    "covid_severity": "COVID-19 severity (blood)",
    "viral_severity": "Acute viral severity (blood)",
    "ra_activity": "Rheumatoid arthritis activity",
    "mmse": "Cognition, MMSE (expected lower)",
    "lvad_unloading": "Heart unloading, LVAD (expected lower)",
    "acute_exercise_control": "One exercise bout (negative control)",
}
INTERVENTION_NAMES = {
    "bariatric_adipose": "Bariatric surgery, adipose",
    "bariatric_monocytes": "Bariatric surgery, monocytes",
    "rygb_muscle": "Gastric bypass, skeletal muscle",
    "weight_loss_saat": "Weight loss, abdominal fat",
    "weight_loss_sfat": "Weight loss, subcutaneous fat",
    "calorie_restriction_adipose": "Calorie restriction, adipose",
    "protein_restriction_adipose": "Protein restriction, adipose",
    "metformin_muscle": "Metformin, skeletal muscle",
    "metformin_adipose": "Metformin, adipose",
}
CONDITION_NAMES = {"Rest": "resting", "Stim8hr": "stimulated 8 h", "Stim48hr": "stimulated 48 h"}
CELL_TYPE_NAMES = {"OPC": "OPC (oligodendrocyte precursor)", "B": "B cells", "NK": "NK cells", "DC": "dendritic cells"}


# ---------------------------------------------------------------- style helpers


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK,
        "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "svg.fonttype": "none", "axes.titlelocation": "left", "axes.titleweight": "normal",
    })  # fmt: skip


def _plain(ax: Axes, left: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)


def _xgrid(ax: Axes) -> None:
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def _label(ax: Axes, letter: str, dx: float = -0.02) -> None:
    ax.text(dx, 1.0, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def _zero(ax: Axes, axis: str = "x") -> None:
    (ax.axvline if axis == "x" else ax.axhline)(0, color=INK2, lw=0.7, zorder=1)


def placeholder(ax: Axes, title: str, missing: str) -> None:
    """A clearly titled empty panel naming the table that does not exist."""
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(BASE)
        s.set_linestyle((0, (3, 2)))
    ax.text(0.5, 0.5, f"Placeholder: no table on disk\n{missing}", transform=ax.transAxes, ha="center",
            va="center", fontsize=6.5, color=INK2, wrap=True)  # fmt: skip


def save(fig: Figure, n: int, slug: str, out: Path = OUT) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"fig{n}_{slug}.{ext}" for ext in ("png", "svg")]
    for p in paths:
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    log.info("figure %s", paths[0])
    return paths


def _cohort(key: str) -> str:
    return COHORT_NAMES.get(key, COHORT_NAMES.get(key[:8], key))


def _forest(ax: Axes, y: np.ndarray, est: np.ndarray, lo: np.ndarray, hi: np.ndarray, color: str,
            marker: str = "o", filled: np.ndarray | None = None, label: str | None = None, size: float = 18) -> None:  # fmt: skip
    """Points with horizontal intervals; ``filled`` False draws an open marker (white face)."""
    ok = np.isfinite(lo) & np.isfinite(hi)
    ax.hlines(y[ok], lo[ok], hi[ok], color=color, lw=1.0, zorder=2)
    face = np.where(filled if filled is not None else np.ones(len(y), bool), color, "white")
    ax.scatter(est, y, s=size, marker=marker, c=list(face), edgecolors=color, linewidths=1.0, zorder=3, label=label)


# ---------------------------------------------------------------- figure 1: data and splits


@dataclass
class Fig1Data:
    by_source: pl.DataFrame  # source, samples
    by_tissue: pl.DataFrame  # tissue_class, samples
    age_hist: pl.DataFrame  # age_bin (lower edge, years), is_pseudobulk, samples
    splits: pl.DataFrame  # split, samples, studies
    totals: pl.DataFrame  # eligible, in_splits, duplicates


def load_fig1(path: Path = INTERIM / "samples_all.parquet", top: int = 15) -> Fig1Data:
    """Counts from ``data/interim/samples_all.parquet`` (the merged sample table after the D4/RM12 cleanup, written by
    ``rna-age merge``): eligible samples, and the eligible non-duplicate samples that carry a split (``split`` not
    null). Tissue classes by ``rna_age.train.robustness.tissue_class`` (the classes of the accuracy figure); ages are
    ``age_mid`` (GTEx: 10-year bin midpoints). The tracked ``data/output/summary/by_source.parquet`` etc. predate the
    cleanup (100,312 eligible) and are not used."""
    from rna_age.train.robustness import tissue_class

    m = pl.read_parquet(path, columns=["source", "tissue", "age_mid", "is_pseudobulk", "split", "group", "eligible",
                                       "duplicate_of"])  # fmt: skip
    eligible = m.filter(pl.col("eligible"))
    s = eligible.filter(pl.col("split").is_not_null())
    tc = s.with_columns(tissue_class=pl.col("tissue").map_elements(tissue_class, return_dtype=pl.String))
    return Fig1Data(
        by_source=s.group_by("source").agg(samples=pl.len()).sort("samples", descending=True),
        by_tissue=tc.group_by("tissue_class").agg(samples=pl.len()).sort("samples", descending=True).head(top),
        age_hist=s.drop_nulls("age_mid")
        .with_columns(age_bin=(pl.col("age_mid") // 5 * 5).cast(pl.Int32))
        .group_by("age_bin", "is_pseudobulk")
        .agg(samples=pl.len())
        .sort("age_bin"),
        splits=s.group_by("split").agg(samples=pl.len(), studies=pl.col("group").n_unique()),
        totals=pl.DataFrame({"eligible": [eligible.height], "in_splits": [s.height],
                             "duplicates": [eligible.filter(pl.col("duplicate_of").is_not_null()).height]}),
    )  # fmt: skip


def fig1(d: Fig1Data, out: Path = OUT) -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(WIDE, 5.2), gridspec_kw={"hspace": 0.5, "wspace": 0.75})
    t = d.totals.row(0, named=True)
    ax = axes[0, 0]
    src = d.by_source.sort("samples")
    names = [SOURCE_NAMES.get(x, x) for x in src["source"]]
    ax.barh(names, src["samples"], color=S1, height=0.6)
    for i, v in enumerate(src["samples"]):
        ax.text(v, i, f" {v:,}", va="center", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlabel("samples (log scale)")
    ax.set_title(f"Samples by source ({t['in_splits']:,} in splits)")
    _plain(ax, left=False)
    _label(ax, "a", dx=-0.62)

    ax = axes[0, 1]
    ti = d.by_tissue.sort("samples")
    ax.barh([TISSUE_NAMES.get(x, x.replace("_", " ")) for x in ti["tissue_class"]], ti["samples"], color=S1, height=0.6)
    ax.set_xlabel("samples")
    ax.set_title(f"Top {ti.height} tissue classes")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "b", dx=-0.45)

    ax = axes[1, 0]
    bins = sorted(set(d.age_hist["age_bin"].to_list()))
    bottom = np.zeros(len(bins))
    for pb, color, name in ((False, S1, "bulk"), (True, S2, "pseudobulk")):
        h = dict(d.age_hist.filter(pl.col("is_pseudobulk") == pb).select("age_bin", "samples").iter_rows())
        v = np.array([h.get(b, 0) for b in bins], float)
        ax.bar(np.array(bins) + 2.5, v, width=4.6, bottom=bottom, color=color, label=name)
        bottom += v
    ax.set_xlabel("age (years; GTEx at 10-year bin midpoints)")
    ax.set_ylabel("samples per 5-year bin")
    ax.set_title("Age distribution")
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
    _plain(ax)
    _label(ax, "c", dx=-0.12)

    ax = axes[1, 1]
    order = ["train", "val", "test"]
    sp = {r["split"]: r for r in d.splits.iter_rows(named=True)}
    keep = [k for k in order if k in sp]
    vals = [sp[k]["samples"] for k in keep]
    ax.barh(range(len(keep)), vals, color=[S1, S2, S3][: len(keep)], height=0.6)
    ax.set_yticks(range(len(keep)), [{"train": "training", "val": "validation", "test": "test"}[k] for k in keep])
    for i, k in enumerate(keep):
        ax.text(sp[k]["samples"], i, f" {sp[k]['samples']:,} samples\n {sp[k]['studies']:,} studies or donors", va="center",
                fontsize=6.5)  # fmt: skip
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.6)
    ax.set_xlabel("samples")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
    ax.set_title("Split design (each study in one split)")
    _plain(ax, left=False)
    _label(ax, "d", dx=-0.25)
    fig.text(0.01, -0.02, f"{t['eligible']:,} eligible samples; {t['duplicates']:,} Bgee samples duplicate ARCHS4 "
             "samples and are counted once.", fontsize=6.5, color=INK2)  # fmt: skip
    return save(fig, 1, "data", out)


# ---------------------------------------------------------------- figure 2: accuracy


@dataclass
class Fig2Data:
    test: pl.DataFrame  # age_years, pred (test studies, exact ages, bulk)
    overall: pl.DataFrame  # mae, r, samples, studies, median_ae
    tissue: pl.DataFrame  # group, mae, samples, studies
    clocks: pl.DataFrame  # comparison, clock, r_delta, n, groups


def load_fig2(run_id: str = HEADLINE, compare_run: str = CLOCK_COMPARE_RUN) -> Fig2Data:
    """- ``data/output/runs/20261111-0747-ens-mlp3t2-plus-atlasft2/predictions.parquet``: test split, exact ages, bulk,
      restricted to samples in today's ``data/interim/samples_all.parquet`` split set (as ``scripts/milestone_figures``).
    - ``data/output/summary/robustness_20261111-0747-ens-mlp3t2-plus-atlasft2.parquet`` (``rna-age robustness``): the
      overall row (MAE, r, samples, studies) and MAE per ``tissue_class``.
    - ``data/output/summary/experiments.parquet``: the run's ``test_exact_median_ae``.
    - ``data/output/clocks/tage_{archs4,gtex}_test_vs_20261110-0549-ens-mlp20k-trainall-7_summary.parquet`` and
      ``clockbase_vs_20261110-0549-ens-mlp20k-trainall-7_summary.parquet`` (``rna-age compare-tage`` /
      ``compare-clockbase``): within-stratum r. No such table exists for the headline run; 0549 (7-seed MLP ensemble,
      pre-cleanup sample set) is the run whose r values the draft quotes."""
    from rna_age.train.features import sample_table

    p = pl.read_parquet(RUNS / run_id / "predictions.parquet")
    p = p.join(sample_table().select("sample_id"), on="sample_id", how="semi")
    test = p.filter((pl.col("split") == "test") & (pl.col("age_type") == "exact") & ~pl.col("is_pseudobulk"))
    rob = pl.read_parquet(SUMMARY / f"robustness_{run_id}.parquet")
    med = pl.read_parquet(SUMMARY / "experiments.parquet").filter(pl.col("run_id") == run_id)["test_exact_median_ae"]
    overall = rob.filter(pl.col("grouping") == "all").select("mae", "r", "samples", "studies")
    overall = overall.with_columns(median_ae=pl.lit(med[0] if med.len() else None, dtype=pl.Float64))
    rows = []
    for src, label in (("archs4", "ARCHS4 test"), ("gtex", "GTEx test")):
        f = OUTPUT / "clocks" / f"tage_{src}_test_vs_{compare_run}_summary.parquet"
        if f.exists():
            t = pl.read_parquet(f).filter(pl.col("subset") == "all")
            for r in t.iter_rows(named=True):
                if r["model"] == compare_run or r["model"].endswith("scaleddiff"):
                    rows.append({"comparison": label, "clock": "ours" if r["model"] == compare_run else "tAge",
                                 "r_delta": r["r_delta"], "n": r["n"], "groups": r["strata"]})  # fmt: skip
    f = OUTPUT / "clocks" / f"clockbase_vs_{compare_run}_summary.parquet"
    if f.exists():
        for r in pl.read_parquet(f).iter_rows(named=True):
            clock = {compare_run: "ours", "Human Chronological Age Clock": "ClockBase chronological",
                     "Human Hazard Clock": "ClockBase hazard"}.get(r["model"], r["model"])  # fmt: skip
            rows.append({"comparison": "ClockBase series", "clock": clock, "r_delta": r["r_delta"], "n": r["n"],
                         "groups": r["studies"]})  # fmt: skip
    clocks = pl.DataFrame(rows, schema={"comparison": pl.String, "clock": pl.String, "r_delta": pl.Float64,
                                        "n": pl.Int64, "groups": pl.Int64})  # fmt: skip
    return Fig2Data(test=test.select("age_years", "pred"), overall=overall,
                    tissue=rob.filter(pl.col("grouping") == "tissue_class").select("group", "mae", "samples", "studies"),
                    clocks=clocks)  # fmt: skip


def fig2(d: Fig2Data, out: Path = OUT, min_samples: int = 20) -> list[Path]:
    fig = plt.figure(figsize=(WIDE, 6.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], height_ratios=[1.3, 1], hspace=0.45, wspace=0.75)
    ax = fig.add_subplot(gs[0, 0])
    hb = ax.hexbin(d.test["age_years"], d.test["pred"], gridsize=38, cmap=SEQ, mincnt=1, bins="log", linewidths=0,
                   extent=(0, 100, 0, 100))  # fmt: skip
    ax.plot([0, 100], [0, 100], color=INK, lw=0.8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.set_xlabel("chronological age (years)")
    ax.set_ylabel("predicted age (years)")
    o = d.overall.row(0, named=True) if d.overall.height else {}
    if o:
        med = f", median {o['median_ae']:.1f}" if o.get("median_ae") is not None else ""
        ax.set_title(f"Test studies: MAE {o['mae']:.2f} y{med} y, r {o['r']:.2f}\n"
                     f"{o['samples']:,} samples, {o['studies']} unseen studies; line: predicted = true", fontweight="normal")  # fmt: skip
    cb = fig.colorbar(hb, ax=ax, shrink=0.7, pad=0.03, aspect=25)
    cb.set_label("samples per hexagon")
    cb.outline.set_visible(False)
    _plain(ax)
    _label(ax, "a", dx=-0.2)

    ax = fig.add_subplot(gs[:, 1])
    t = d.tissue.filter(pl.col("samples") >= min_samples).sort("mae", descending=True)
    labels = [f"{TISSUE_NAMES.get(g, g.replace('_', ' '))} ({s:,}; {k})"
              for g, s, k in zip(t["group"], t["samples"], t["studies"], strict=True)]  # fmt: skip
    y = np.arange(t.height)
    ax.hlines(y, 0, t["mae"], color=BASE, lw=1.0)
    ax.scatter(t["mae"], y, s=18, color=S1, zorder=3)
    if o:
        ax.axvline(o["mae"], color=INK2, lw=0.7, ls=(0, (2, 2)))
        ax.text(o["mae"], t.height - 0.3, " all test\n studies", fontsize=6, color=INK2, va="top")
    ax.set_yticks(y, labels)
    ax.set_xlabel("mean absolute error (years)")
    ax.set_xlim(0, None)
    ax.set_title(f"Error per tissue class\n(samples; studies; classes with ≥ {min_samples} samples)", fontweight="normal")
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "c", dx=-0.02)

    ax = fig.add_subplot(gs[1, 0])
    if d.clocks.height:
        labels, vals, colors, y, pos = [], [], [], [], 0.0
        for comp in dict.fromkeys(d.clocks["comparison"].to_list()):
            n = d.clocks.filter(pl.col("comparison") == comp)["n"][0]
            pos += 0.45
            ax.text(0.005, pos - 0.5, f"{comp}, {n:,} samples", fontsize=6, fontweight="bold", va="bottom")
            sub = d.clocks.filter(pl.col("comparison") == comp)
            sub = pl.concat([sub.filter(pl.col("clock") == "ours"), sub.filter(pl.col("clock") != "ours").sort("r_delta")])
            for r in sub.iter_rows(named=True):
                labels.append("our clock" if r["clock"] == "ours" else r["clock"])
                vals.append(r["r_delta"])
                colors.append(S1 if r["clock"] == "ours" else GREY)
                y.append(pos)
                pos += 1
            pos += 0.6
        ax.barh(y, vals, color=colors, height=0.75)
        for yy, v in zip(y, vals, strict=True):
            ax.text(v, yy, f" {v:.2f}", va="center", fontsize=6)
        ax.set_yticks(y, labels, fontsize=6)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("within-stratum Pearson r with age")
        ax.set_title("Relative age within strata\nblue: our clock; grey: published clocks", fontweight="normal", pad=8)
        ax.text(0, -0.42, "Our clock here: 7-seed MLP ensemble (run 20261110-0549), the latest run scored against tAge\n"
                "and ClockBase; the headline ensemble was not scored against them.", transform=ax.transAxes,
                fontsize=5.8, color=INK2, va="top")  # fmt: skip
        _plain(ax, left=False)
    else:
        placeholder(ax, "Relative age within strata", "data/output/clocks/tage_*_vs_<run>_summary.parquet")
    _label(ax, "b", dx=-0.5)
    return save(fig, 2, "accuracy", out)


# ---------------------------------------------------------------- figure 3: disease gap


@dataclass
class Fig3Data:
    per_study: pl.DataFrame | None  # category, study_id, n_case, n_ctrl, gap (health clock); None before health-eval wrote it
    categories: pl.DataFrame  # clock, category, studies, cases, within_study_gap, ci_low, ci_high, null_mean, null_p
    seeds: pl.DataFrame  # label, within_study_gap, ci_low, ci_high (aging-linked)
    composition: pl.DataFrame  # cases, model, case_gap, ci_low, ci_high, studies
    null_draws: pl.DataFrame | None = None  # category, draw, gap (health clock's label shuffles); None if not on disk


def load_fig3() -> Fig3Data:
    """- ``data/output/summary/health_20261112-0022-ens-atlasft-rank1-3s_pred_null.parquet`` (the health clock, D6) and
      ``health_20261111-0747-ens-mlp3t2-plus-atlasft2_pred_null.parquet`` (the plain headline clock), written by
      ``rna-age health-eval --permutations 200`` (``train/health.py::evaluate_health``): within-study case − control
      gap per disease category, study-bootstrap 95 % CI, label-shuffle null mean and p.
    - ``health_20261111-{1233-atlas-ft-u4-rank1-s0-t2,0659-atlas-ft-u4-rank1-s1-t2,0717-atlas-ft-u4-rank1-s2}_pred
      .parquet``: the health clock's three seeds.
    - ``deconv_gap_20261110-1439-health-mlp-rank1-head-s0.parquet`` and ``..._aging.parquet`` (``rna-age
      deconv-gap``): blood gap before and after removing estimated PBMC composition, for the health-aware MLP
      (the health clock itself has no composition-adjusted table).
    - ``health_20261112-0022-ens-atlasft-rank1-3s_pred_studies.parquet`` and ``..._pred_null_draws.parquet``: the
      health clock's per-study gaps and every label shuffle's mean gap, written by ``evaluate_health`` since the
      per-study change; a placeholder panel and the null's mean are drawn while they are absent."""
    cats = pl.concat([
        pl.read_parquet(SUMMARY / f"health_{HEALTH}_pred_null.parquet").with_columns(clock=pl.lit("health clock")),
        pl.read_parquet(SUMMARY / f"health_{HEADLINE}_pred_null.parquet").with_columns(clock=pl.lit("plain clock")),
    ], how="diagonal_relaxed")  # fmt: skip
    seeds = []
    for i, run in enumerate(HEALTH_SEEDS):
        s = pl.read_parquet(SUMMARY / f"health_{run}_pred.parquet").filter(pl.col("category") == "all_aging_linked")
        seeds.append(s.select("within_study_gap", "ci_low", "ci_high").with_columns(label=pl.lit(f"seed {i}")))
    seeds.append(cats.filter((pl.col("clock") == "health clock") & (pl.col("category") == "all_aging_linked"))
                 .select("within_study_gap", "ci_low", "ci_high").with_columns(label=pl.lit("mean of 3 seeds")))  # fmt: skip
    comp = pl.concat([pl.read_parquet(SUMMARY / f"deconv_gap_{DECONV_RUN}{s}.parquet") for s in ("", "_aging")])
    studies = SUMMARY / f"health_{HEALTH}_pred_studies.parquet"
    draws = SUMMARY / f"health_{HEALTH}_pred_null_draws.parquet"
    return Fig3Data(per_study=pl.read_parquet(studies) if studies.exists() else None, categories=cats,
                    seeds=pl.concat(seeds), null_draws=pl.read_parquet(draws) if draws.exists() else None,
                    composition=comp.select("cases", "model", "case_gap", "ci_low", "ci_high", "studies"))  # fmt: skip


def fig3(d: Fig3Data, out: Path = OUT) -> list[Path]:
    fig = plt.figure(figsize=(WIDE, 5.4))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], height_ratios=[0.8, 1, 1.15], hspace=1.25, wspace=1.15)
    ax = fig.add_subplot(gs[:, 0])
    order = [c for c in CATEGORY_NAMES if c in set(d.categories["category"].to_list())]
    health = {r["category"]: r for r in d.categories.filter(pl.col("clock") == "health clock").iter_rows(named=True)}
    y = np.arange(len(order), dtype=float)
    for clock, color, marker, dy in (("health clock", S1, "o", -0.17), ("plain clock", S2, "s", 0.17)):
        rows = {r["category"]: r for r in d.categories.filter(pl.col("clock") == clock).iter_rows(named=True)}
        g = np.array([rows[c]["within_study_gap"] if c in rows else np.nan for c in order])
        lo = np.array([rows[c]["ci_low"] if c in rows else np.nan for c in order])
        hi = np.array([rows[c]["ci_high"] if c in rows else np.nan for c in order])
        filled = np.array([rows[c]["null_p"] < 0.05 if c in rows else False for c in order])
        _forest(ax, y + dy, g, lo, hi, color, marker, filled, label=clock)
        nm = np.array([rows[c]["null_mean"] if c in rows else np.nan for c in order])
        if clock == "health clock" and d.null_draws is not None:  # the null's 95 % range as a grey band
            for yi, c in zip(y + dy, order, strict=True):
                v = d.null_draws.filter(pl.col("category") == c)["gap"].to_numpy()
                if len(v):
                    a, b = np.percentile(v, [2.5, 97.5])
                    ax.fill_betweenx([yi - 0.08, yi + 0.08], a, b, color=INK2, alpha=0.18, linewidth=0, zorder=1)
        ax.scatter(nm, y + dy, marker="|", s=40, color=INK2, zorder=4, linewidths=1.0,
                   label="label-shuffle null mean" if clock == "health clock" else None)  # fmt: skip
    _zero(ax)
    def lab(c: str) -> str:
        if c not in health:
            return CATEGORY_NAMES[c]
        k = health[c]["studies"]
        return f"{CATEGORY_NAMES[c]}\n{k} stud{'y' if k == 1 else 'ies'}, null p {health[c]['null_p']:.3f}"

    labels = [lab(c) for c in order]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("patients − controls of the same held-out study (years)")
    ax.set_title("Disease gap by category (95 % study-bootstrap interval)\nfilled: p < 0.05 against 200 "
                 "within-study\nlabel shuffles; null p: health clock", fontweight="normal")  # fmt: skip
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.09), ncol=3, handletextpad=0.3, columnspacing=0.8)
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "a", dx=-0.02)

    ax = fig.add_subplot(gs[0, 1])
    ps = None if d.per_study is None else d.per_study.filter(pl.col("category") == "all_aging_linked").sort("gap")
    if ps is None or ps.height == 0:
        placeholder(ax, "Per-study gaps", "health_<run>_pred_studies.parquet\n(run rna-age health-eval again)")
    else:
        g = ps["gap"].to_numpy()
        xs = np.arange(len(g))
        ax.scatter(xs, g, s=10, color=S1, zorder=3)
        ax.axhline(float(g.mean()), color=S1, linewidth=0.8, linestyle="--")
        ax.axhline(0, color=INK2, linewidth=0.6)
        ax.set_xticks([])
        ax.set_xlabel(f"held-out studies, sorted ({len(g)})")
        ax.set_ylabel("years")
        ax.set_title(f"Health clock, aging-linked gap per study\n(dashed: mean, {g.mean():.2f} y)", fontweight="normal")
        _plain(ax)
    _label(ax, "b", dx=-0.02)

    ax = fig.add_subplot(gs[1, 1])
    s = d.seeds
    yy = np.arange(s.height, dtype=float)
    _forest(ax, yy, s["within_study_gap"].to_numpy(), s["ci_low"].to_numpy(), s["ci_high"].to_numpy(), S1, "o",
            size=14)
    ax.set_yticks(yy, s["label"].to_list())
    ax.invert_yaxis()
    _zero(ax)
    ax.set_xlabel("aging-linked gap (years)")
    ax.set_title("Health clock, per training seed", fontweight="normal")
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "c", dx=-0.02)

    ax = fig.add_subplot(gs[2, 1])
    c = d.composition
    labels, rows = [], []
    for cases in ("all", "aging-linked"):
        for model in ("raw", "composition-adjusted"):
            r = c.filter((pl.col("cases") == cases) & (pl.col("model") == model))
            if r.height:
                rows.append(r.row(0, named=True))
                labels.append(f"{cases}, {'as read' if model == 'raw' else 'composition removed'}")
    yy = np.arange(len(rows), dtype=float)
    est = np.array([r["case_gap"] for r in rows])
    _forest(ax, yy, est, np.array([r["ci_low"] for r in rows]), np.array([r["ci_high"] for r in rows]), S2, "s",
            np.array([r["model"] == "raw" for r in rows]), size=14)  # fmt: skip
    ax.set_yticks(yy, labels)
    ax.invert_yaxis()
    _zero(ax)
    ax.set_xlabel("blood disease gap (years)")
    ax.set_title("Blood: PBMC composition removed\n(health-aware MLP, run 20261110-1439)", fontweight="normal")
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "d", dx=-0.02)
    return save(fig, 3, "disease_gap", out)


# ---------------------------------------------------------------- figure 4: stage and interventions


@dataclass
class Fig4Data:
    stage: pl.DataFrame  # clock, test, rho, p, n
    interventions: pl.DataFrame  # clock, test, delta, p, n, design


def load_fig4() -> Fig4Data:
    """- ``data/output/summary/biology_tests.parquet`` (``rna-age biology``, registered RM10 tests, 2,000
      within-study permutations): Spearman ρ of the age gap with disease stage, for the plain headline
      ``20261111-0747-ens-mlp3t2-plus-atlasft2`` and the health ensemble ``20261111-0747-ens-health3t2-plus-atlasft-
      rank1`` (the only health model in that table; not the reported health clock 20261112-0022).
    - ``biology_paired_plain.parquet`` (20k-gene MLPs 20261111-0821/0830/0837) and ``biology_paired_health.parquet``
      (health-aware MLPs 20261111-0854/0908/0918), ``rna-age biology-paired``: change of the gap after an
      intervention (years) and one-sided permutation p. No intervals are stored."""
    b = pl.read_parquet(SUMMARY / "biology_tests.parquet").with_columns(
        clock=pl.when(pl.col("run_id") == HEADLINE).then(pl.lit("plain clock")).otherwise(pl.lit("health clock"))
    )
    iv = pl.concat([pl.read_parquet(SUMMARY / f"biology_paired_{m}.parquet") for m in ("plain", "health")])
    iv = iv.with_columns(clock=pl.col("model") + pl.lit(" clock"))
    return Fig4Data(stage=b.select("clock", "test", "rho", "p", "n"),
                    interventions=iv.select("clock", "test", "delta", "p", "n", "design"))  # fmt: skip


def fig4(d: Fig4Data, out: Path = OUT) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 3.6), gridspec_kw={"wspace": 1.25, "width_ratios": [1, 0.9]})
    ax = axes[0]
    order = [t for t in STAGE_NAMES if t in set(d.stage["test"].to_list())]
    y = np.arange(len(order), dtype=float)
    names = {"health clock": "health-aware ensemble (run 20261111-0747)", "plain clock": "plain headline clock"}
    for clock, color, marker, dy in (("health clock", S1, "o", -0.17), ("plain clock", S2, "s", 0.17)):
        rows = {r["test"]: r for r in d.stage.filter(pl.col("clock") == clock).iter_rows(named=True)}
        rho = np.array([rows[t]["rho"] if t in rows else np.nan for t in order])
        sig = np.array([rows[t]["p"] < 0.05 if t in rows else False for t in order])
        ax.scatter(rho, y + dy, s=22, marker=marker, c=[color if s else "white" for s in sig], edgecolors=color,
                   linewidths=1.0, zorder=3, label=names[clock])  # fmt: skip
    _zero(ax)
    n = {r["test"]: r["n"] for r in d.stage.iter_rows(named=True)}
    ax.set_yticks(y, [f"{STAGE_NAMES[t]} (n {n[t]})" for t in order])
    ax.invert_yaxis()
    ax.set_xlabel("Spearman ρ, age gap vs stage (within study)")
    ax.set_title("Registered stage tests\nfilled: p < 0.05; open: not significant", fontweight="normal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.13), ncol=1)
    if "acute_exercise_control" in order:
        ax.axhline(order.index("acute_exercise_control") - 0.5, color=GRID, lw=0.8)
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "a", dx=-0.02)

    ax = axes[1]
    order = [t for t in INTERVENTION_NAMES if t in set(d.interventions["test"].to_list())]
    y = np.arange(len(order), dtype=float)
    lim = float(np.nanmax(np.abs(d.interventions["delta"].to_numpy()))) * 1.15 if d.interventions.height else 1.0
    ax.axvspan(-lim, 0, color="#f0efec", zorder=0)
    ax.text(-lim * 0.97, len(order) - 0.6, "expected direction:\nreads younger", fontsize=6, color=INK2, va="bottom")
    names = {"health clock": "health-aware MLPs (3 seeds)", "plain clock": "plain MLPs (3 seeds)"}
    for clock, color, marker, dy in (("health clock", S1, "o", -0.17), ("plain clock", S2, "s", 0.17)):
        rows = {r["test"]: r for r in d.interventions.filter(pl.col("clock") == clock).iter_rows(named=True)}
        dl = np.array([rows[t]["delta"] if t in rows else np.nan for t in order])
        sig = np.array([rows[t]["p"] < 0.05 if t in rows else False for t in order])
        ax.hlines(y + dy, 0, dl, color=color, lw=0.8, zorder=2)
        ax.scatter(dl, y + dy, s=22, marker=marker, c=[color if s else "white" for s in sig], edgecolors=color,
                   linewidths=1.0, zorder=3, label=names[clock])  # fmt: skip
    _zero(ax)
    n = {r["test"]: (r["n"], r["design"]) for r in d.interventions.iter_rows(named=True)}
    ax.set_yticks(y, [f"{INTERVENTION_NAMES[t]} ({n[t][0]} {'pairs' if n[t][1] == 'paired' else 'samples'})"
                      for t in order])  # fmt: skip
    ax.set_xlim(-lim, lim)
    ax.invert_yaxis()
    ax.set_xlabel("change in age gap after intervention (years)")
    ax.set_title("Registered before/after interventions\nopen: p ≥ 0.05 (none reached p < 0.05)", fontweight="normal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.13), ncol=1)
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "b", dx=-0.02)
    return save(fig, 4, "stage_interventions", out)


# ---------------------------------------------------------------- figure 5: single cells


@dataclass
class Fig5Data:
    composition: pl.DataFrame  # cohort, tissue, representation, n, pearson_r
    tabular: pl.DataFrame  # cohort, model, n, mae, ref, vs_ref, lo, hi (representation natural)
    same_donors: pl.DataFrame  # dataset, n, r_sc, r_bulk, sc_model (bulk headline clock)


COMPOSITION_FILES = {
    "3faad104": ("composition_3faad104.parquet", "blood"),
    "c838aec3": ("composition_c838aec3.parquet", "blood"),
    "218acb0f": ("composition_218acb0f.parquet", "blood"),
    "9dbab10c": ("composition_9dbab10c.parquet", "blood"),
    "37a17b78": ("composition_37a17b78_cell_type.parquet", "brain"),
    "5c97eeeb": ("composition_5c97eeeb_cell_type.parquet", "brain"),
}
REPRESENTATIONS = {
    "natural": "whole sample (own mix)",
    "fixed_composition": "cell mix set to cohort mean",
    "composition_only": "composition alone",
    "cd4": "CD4 T cells alone",
}


def load_fig5() -> Fig5Data:
    """- ``data/output/summary/composition_{3faad104,c838aec3,218acb0f,9dbab10c}.parquet`` (blood, broad classes) and
      ``composition_{37a17b78,5c97eeeb}_cell_type.parquet`` (brain, Census cell types), ``rna-age composition``:
      held-out Pearson r of per-cohort ridge clocks per representation (whole sample, cohort-mean mix, composition
      only, CD4 T class).
    - ``sc_tabular_compare.parquet`` (``rna-age sc-tabular``, D7): per-donor MAE of ridge, elastic net, boosted trees
      and TabICLv2 on 2,000 genes (``tabicl-2000g``), with the paired by-person bootstrap difference to each
      baseline (``ref``), representation ``natural``.
    - ``clock_compare_same_donors.parquet`` (``train/clock_compare.py``): r of the bulk headline clock
      (20261111-0747-ens-mlp3t2-plus-atlasft2, ``clock == 'bulk'``) and of the single-cell clock on the same donors."""
    parts = []
    for key, (name, tissue) in COMPOSITION_FILES.items():
        c = pl.read_parquet(SUMMARY / name).with_columns(
            representation=pl.when(pl.col("representation").str.starts_with("class:CD4"))
            .then(pl.lit("cd4"))
            .otherwise(pl.col("representation"))
        )
        parts.append(c.select("representation", "n", "pearson_r").with_columns(cohort=pl.lit(key), tissue=pl.lit(tissue)))
    comp = pl.concat(parts).filter(pl.col("representation").is_in(list(REPRESENTATIONS)))
    tab = pl.read_parquet(SUMMARY / "sc_tabular_compare.parquet").filter(pl.col("representation") == "natural")
    same = pl.read_parquet(SUMMARY / "clock_compare_same_donors.parquet").filter(pl.col("clock") == "bulk")
    return Fig5Data(composition=comp,
                    tabular=tab.select("cohort", "model", "n", "mae", "ref", "vs_ref", "lo", "hi"),
                    same_donors=same.select("dataset", "n", "r_sc", "r_bulk", "sc_model"))  # fmt: skip


def fig5(d: Fig5Data, out: Path = OUT, blood: Sequence[str] = ("3faad104", "c838aec3", "218acb0f", "terekhov")) -> list[Path]:  # fmt: skip
    fig = plt.figure(figsize=(WIDE, 6.6))
    gs = fig.add_gridspec(2, 2, hspace=0.8, wspace=0.95, width_ratios=[1, 1])
    ax = fig.add_subplot(gs[0, 0])
    cohorts = list(dict.fromkeys(d.composition["cohort"].to_list()))
    y = np.arange(len(cohorts), dtype=float)
    marks = {"natural": (S1, "o"), "fixed_composition": (S2, "s"), "composition_only": (S3, "^"), "cd4": (INK2, "D")}
    for k, (rep, (color, marker)) in enumerate(marks.items()):
        sub = {r["cohort"]: r["pearson_r"] for r in d.composition.filter(pl.col("representation") == rep).iter_rows(named=True)}
        ax.scatter([sub.get(c, np.nan) for c in cohorts], y - 0.27 + 0.18 * k, s=18, marker=marker, color=color, zorder=3,
                   label=REPRESENTATIONS[rep], edgecolors="white", linewidths=0.4)  # fmt: skip
    nat = {r["cohort"]: (r["n"], r["tissue"]) for r in d.composition.filter(pl.col("representation") == "natural").iter_rows(named=True)}
    ax.set_yticks(y, [f"{_cohort(c)}, {nat[c][1]} ({nat[c][0]})" if c in nat else _cohort(c) for c in cohorts])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Pearson r with age (held-out donors)")
    ax.set_title("Where the age signal sits (donors in brackets)", fontweight="normal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.2), ncol=2, handletextpad=0.2, columnspacing=0.8)
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "a", dx=-0.02)

    t = d.tabular
    base = ("ridge", "enet", "gbm")
    best = (t.filter(pl.col("model").is_in(base) & (pl.col("ref") == pl.col("model")))
            .sort("mae").group_by("cohort", maintain_order=True).first().select("cohort", best=pl.col("model")))  # fmt: skip
    cohorts = best.sort("cohort")["cohort"].to_list()
    tab_rows = (t.join(best, on="cohort").filter((pl.col("model") == "tabicl-2000g") & (pl.col("ref") == pl.col("best"))))
    order = tab_rows.sort("vs_ref")["cohort"].to_list() + [c for c in cohorts if c not in set(tab_rows["cohort"])]
    y = np.arange(len(order), dtype=float)
    ax = fig.add_subplot(gs[0, 1])
    names = {"ridge": "ridge", "enet": "elastic net", "gbm": "boosted trees", "tabicl-2000g": "TabICLv2"}
    for model, color, marker in (("ridge", GREY, "s"), ("enet", GREY, "^"), ("gbm", GREY, "v"), ("tabicl-2000g", S1, "o")):
        mae = {r["cohort"]: r["mae"] for r in t.filter(pl.col("model") == model).unique("cohort").iter_rows(named=True)}
        ax.scatter([mae.get(c, np.nan) for c in order], y, s=20 if model.startswith("tab") else 14, marker=marker,
                   facecolors=color if model.startswith("tab") else "white", edgecolors=color, linewidths=0.9,
                   zorder=3, label=names[model])  # fmt: skip
    n = {r["cohort"]: r["n"] for r in t.unique("cohort").iter_rows(named=True)}
    ax.set_yticks(y, [f"{_cohort(c)} ({n[c]})" for c in order])
    ax.invert_yaxis()
    ax.set_xlabel("per-donor MAE (years)")
    ax.set_title("Single-cell clocks per cohort (donors)", fontweight="normal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.2), ncol=4, handletextpad=0.2, columnspacing=0.8)
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "b", dx=-0.02)

    ax = fig.add_subplot(gs[1, 1])
    r = {x["cohort"]: x for x in tab_rows.iter_rows(named=True)}
    est = np.array([r[c]["vs_ref"] if c in r else np.nan for c in order])
    lo = np.array([r[c]["lo"] if c in r else np.nan for c in order])
    hi = np.array([r[c]["hi"] if c in r else np.nan for c in order])
    _forest(ax, y, est, lo, hi, S1, "o", hi < 0, size=16)
    _zero(ax)
    ax.set_yticks(y, [_cohort(c) for c in order])
    for yy, c in zip(y, order, strict=True):
        if c in r:
            ax.text(r[c]["hi"] + 0.08, yy, f"vs {names[r[c]['best']]}", va="center", fontsize=5.6, color=INK2,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3})
    ax.invert_yaxis()
    ax.set_xlabel("TabICLv2 − best baseline, MAE (years)")
    ax.set_title("TabICLv2 against the best baseline\nfilled: 95 % interval below 0", fontweight="normal")
    _xgrid(ax)
    _plain(ax, left=False)
    ax.set_xlim(None, float(np.nanmax(hi)) + 1.6 if np.isfinite(hi).any() else None)
    _label(ax, "d", dx=-0.02)

    ax = fig.add_subplot(gs[1, 0])
    s = d.same_donors.filter(pl.col("dataset").is_in(list(blood)))
    ds = s.sort("r_bulk")["dataset"].to_list()
    y = np.arange(len(ds), dtype=float)
    rows = {x["dataset"]: x for x in s.iter_rows(named=True)}
    ax.hlines(y, [rows[c]["r_sc"] for c in ds], [rows[c]["r_bulk"] for c in ds], color=BASE, lw=1.0)
    ax.scatter([rows[c]["r_bulk"] for c in ds], y, s=20, marker="o", color=S1, zorder=3, label="bulk clock (never saw these donors)")
    ax.scatter([rows[c]["r_sc"] for c in ds], y, s=20, marker="s", color=S2, zorder=3, label="single-cell clock (trained in cohort)")
    ax.set_yticks(y, [f"{_cohort(c)} ({rows[c]['n']})" for c in ds])
    ax.set_xlabel("Pearson r with age, same donors")
    ax.set_title("Bulk clock on blood pseudobulk (donors)", fontweight="normal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.2), ncol=1)
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "c", dx=-0.02)
    return save(fig, 5, "single_cells", out)


# ---------------------------------------------------------------- figure 6: CRISPRi screen


@dataclass
class Fig6Data:
    shifts: pl.DataFrame  # culture_condition, perturbed_gene_name, shift, coef_mean
    check: pl.DataFrame  # culture_condition, n, rho, p, rho_top
    hits: pl.DataFrame  # culture_condition, perturbed_gene_name, residual, q, replicated


def load_fig6() -> Fig6Data:
    """- ``data/output/summary/perturb_cd4_genes.parquet`` (``train/perturb.py``, RM17): mean clock shift per knocked-
      down gene and condition, joined to the screen authors' aging coefficients
      ``data/download/cd4_perturbseq/aging_prediction_condition_comparison_regulator_coefficients.csv`` (CD4 T rows,
      ``coef_mean``), the join ``perturb.check`` makes.
    - ``perturb_cd4_check.parquet``: Spearman ρ per condition (all shared regulators; strongest fifth).
    - ``perturb_cd4_hits.parquet`` (RM19): shift after the cell-loss trend (``residual``, years), BH q within
      condition, ``replicated`` = q < 0.05 with one sign in at least two conditions."""
    g = pl.read_parquet(SUMMARY / "perturb_cd4_genes.parquet")
    coef = pl.read_csv(DOWNLOAD / "cd4_perturbseq" / "aging_prediction_condition_comparison_regulator_coefficients.csv")
    coef = coef.filter(pl.col("celltype") != "K562").select(
        pl.col("celltype").alias("culture_condition"), pl.col("regulator").alias("perturbed_gene_name"), "coef_mean"
    )
    shifts = g.join(coef, on=["culture_condition", "perturbed_gene_name"]).select(
        "culture_condition", "perturbed_gene_name", "shift", "coef_mean"
    )
    hits = pl.read_parquet(SUMMARY / "perturb_cd4_hits.parquet").select(
        "culture_condition", "perturbed_gene_name", "residual", "q", "replicated"
    )
    return Fig6Data(shifts=shifts, check=pl.read_parquet(SUMMARY / "perturb_cd4_check.parquet"), hits=hits)


def _repel_labels(ax: Axes, x: np.ndarray, y: np.ndarray, names: list[str], gap: float = 0.62,
                  near: float = 3.5) -> None:
    """Italic gene labels, highest first, each moved down below an earlier label it would overlap (labels within
    ``near`` on x and ``gap`` on y); a hairline joins a moved label to its point."""
    placed: list[tuple[float, float]] = []
    for xi, yi, name in zip(x, y, names, strict=True):
        ly = yi + 0.25
        while any(abs(xi - px) < near and abs(ly - py) < gap for px, py in placed):
            ly -= gap
        placed.append((xi, ly))
        dx = 0.35 if xi >= 0 else -0.35
        ax.text(xi + dx, ly, name, fontsize=5.8, fontstyle="italic", ha="left" if xi >= 0 else "right", va="bottom")
        if abs(ly - yi - 0.25) > 1e-9:
            ax.plot([xi, xi + dx], [yi, ly + 0.15], color=INK2, lw=0.4)


def fig6(d: Fig6Data, out: Path = OUT) -> list[Path]:
    conds = [c for c in CONDITION_NAMES if c in set(d.shifts["culture_condition"].to_list())]
    fig = plt.figure(figsize=(WIDE, 5.8))
    gs = fig.add_gridspec(2, max(len(conds), 1), height_ratios=[1, 1.35], hspace=0.5, wspace=0.35)
    ck = {r["culture_condition"]: r for r in d.check.iter_rows(named=True)}
    colors = dict(zip(conds, (S1, S2, S3), strict=False))
    for i, cond in enumerate(conds):
        ax = fig.add_subplot(gs[0, i])
        s = d.shifts.filter(pl.col("culture_condition") == cond)
        ax.scatter(s["coef_mean"], s["shift"], s=3, color=colors[cond], alpha=0.35, linewidths=0, rasterized=True)
        _zero(ax, "x")
        _zero(ax, "y")
        lim = float(np.nanquantile(np.abs(s["shift"].to_numpy()), 0.995)) if s.height else 1.0
        ax.set_ylim(-lim, lim)
        if cond in ck:
            c = ck[cond]
            ax.text(0.03, 0.97, f"ρ {c['rho']:.2f} ({c['n']:,} genes)\nstrongest fifth ρ {c['rho_top']:.2f}",
                    transform=ax.transAxes, fontsize=6, va="top",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1})  # fmt: skip
        ax.set_title(f"CD4 T cells, {CONDITION_NAMES[cond]}", fontweight="normal")
        ax.set_xlabel("screen authors' aging coefficient")
        if i == 0:
            ax.set_ylabel("clock shift of knockdown (years)")
            _label(ax, "a", dx=-0.2)
        _plain(ax)

    ax = fig.add_subplot(gs[1, :])
    h = d.hits.with_columns(nlq=-pl.col("q").clip(1e-300, 1).log10())
    rest = h.filter(~pl.col("replicated"))
    rest = pl.concat([rest, h.filter(pl.col("replicated") & (pl.col("q") >= 0.05))])
    ax.scatter(rest["residual"], rest["nlq"], s=3, color=BASE, linewidths=0, rasterized=True,
               label="other knockdowns and conditions")
    rep = h.filter(pl.col("replicated") & (pl.col("q") < 0.05))
    markers = dict(zip(conds, ("o", "s", "^"), strict=False))
    for cond in conds:
        r = rep.filter(pl.col("culture_condition") == cond)
        ax.scatter(r["residual"], r["nlq"], s=16, marker=markers[cond], color=colors[cond], zorder=3,
                   edgecolors="white", linewidths=0.4, label=f"replicated gene, {CONDITION_NAMES[cond]}")  # fmt: skip
    q05 = -np.log10(0.05)
    ax.axhline(q05, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(ax.get_xlim()[0] if h.height else 0, q05, " q = 0.05", fontsize=6, color=INK2, va="bottom")
    _zero(ax)
    best = rep.sort("nlq", descending=True).unique("perturbed_gene_name", keep="first", maintain_order=True)
    _repel_labels(ax, best["residual"].to_numpy(), best["nlq"].to_numpy(), best["perturbed_gene_name"].to_list())
    n_rep = rep["perturbed_gene_name"].n_unique()
    ax.set_xlabel("clock shift after correcting for cell loss (years); right: knockdown reads older")
    ax.set_ylabel("−log10 q (BH, within condition)")
    ax.set_title(f"Hits: {n_rep} genes shift the clock with one sign in ≥ 2 conditions (q < 0.05)", fontweight="normal")
    ax.legend(loc="upper left", ncol=2, markerscale=1.2)
    _plain(ax)
    _label(ax, "b", dx=-0.06)
    return save(fig, 6, "crispri_screen", out)


# ---------------------------------------------------------------- figure 7: cell-type age gaps


@dataclass
class Fig7Data:
    types: pl.DataFrame  # condition, cohort, type, clock, delta_years, lo, hi, verdict, counted, n_case, n_control
    meta: pl.DataFrame  # condition, type, k, cohorts, n_case, n_control, delta_z, lo_z, hi_z, i2, verdict_z


PANELS = {  # panel title -> conditions in sys_gap tables
    "Alzheimer's disease (brain)": ("Alzheimer disease", "Alzheimer disease (ADNC, NIA-AA split)"),
    "Cytomegalovirus seropositive (blood)": ("CMV seropositive",),
    "Parkinson's disease (brain)": ("Parkinson disease",),
    "COVID-19 (blood)": ("COVID-19",),
    "Bulk tissue (one system per sample)": ("Down syndrome", "sarcopenia", "type 2 diabetes"),
}
SKIP_COHORTS = ("seaad-adnc", "cff99df2", "37a17b78-pd-nodementia", "e51bae9a")  # nothing measured or duplicate arm
BULK_KEEP = {("GSE190125", "adults"), ("GSE190125", "children"), ("GSE111016", "all"), ("GSE167186", "all"),
             ("GSE202295", "basal")}  # fmt: skip


def load_fig7() -> Fig7Data:
    """- ``data/output/summary/sys_gap_predictions.parquet`` (``train/sys_gap.py``, ``sys_gap_ext.py``,
      ``bulk_controls.py``; registered RM33 predictions), rows with ``guard == 'none'``: case − control gap in years of
      acceleration with its 95 % bootstrap interval, per cohort and coarse cell type. Single-cell rows use the
      cohort's own clock where it measured the type, else the external clock of the tissue (``external:brain`` or
      ``external:blood``); ``:agegenes`` robustness clocks and difference rows (``A - B``) are left out. Bulk rows:
      Down syndrome (adults, children; Atlas pair 20261110-1329-ens-atlasft-u4u6), sarcopenia and T2D muscle (basal;
      headline 20261111-0747-ens-mlp3t2-plus-atlasft2). Skipped: SEA-AD ADNC arm, the per-region resilience arm and the
      T2D islet atlas (nothing measured), PsychAD Parkinson's donors without a dementia label (exploratory duplicate).
    - PsychAD (MSSM) Alzheimer's rows have no ``guard == 'none'`` row in that table; they come from
      ``sys_gap_contrast.parquet`` (``kind == 'type'``, ``clock == 'own'``, same columns).
    - ``sys_gap_meta.parquet`` (``train/sys_gap_meta.py``, D14): random-effects pooled gap per condition and type on
      the z scale, with k, I² and the verdict."""
    p = pl.read_parquet(SUMMARY / "sys_gap_predictions.parquet").filter(pl.col("guard") == "none")
    cols = ["condition", "cohort", "type", "clock", "subset", "delta_years", "lo", "hi", "verdict", "counted",
            "n_case", "n_control", "level"]  # fmt: skip
    p = p.filter(~pl.col("cohort").is_in(list(SKIP_COHORTS)) & ~pl.col("clock").str.contains("agegenes")
                 & ~pl.col("type").str.contains(" - ") & (pl.col("level") != "fine")).select(cols)  # fmt: skip
    sc = p.filter(pl.col("level") != "bulk").with_columns(own=pl.col("clock") == "own",
                                                          measured=pl.col("delta_years").is_not_nan())  # fmt: skip
    sc = sc.sort(["measured", "own"], descending=True).unique(["cohort", "type"], keep="first", maintain_order=True)
    bulk = p.filter(pl.col("level") == "bulk").filter(
        pl.struct("cohort", "subset").map_elements(lambda s: (s["cohort"], s["subset"]) in BULK_KEEP,
                                                    return_dtype=pl.Boolean)  # fmt: skip
    )
    bulk = bulk.filter(pl.col("counted") | (pl.col("subset") == "children"))
    c = pl.read_parquet(SUMMARY / "sys_gap_contrast.parquet").filter(
        (pl.col("cohort") == "37a17b78") & (pl.col("condition") == "Alzheimer disease") & (pl.col("kind") == "type")
        & (pl.col("clock") == "own")
    )  # fmt: skip
    c = c.with_columns(verdict=pl.lit(None, pl.String), counted=pl.lit(False), subset=pl.lit(None, pl.String))
    keep = ["condition", "cohort", "type", "clock", "subset", "delta_years", "lo", "hi", "verdict", "counted",
            "n_case", "n_control"]  # fmt: skip
    types = pl.concat([c.select(keep), sc.select(keep), bulk.select(keep)], how="vertical_relaxed")
    meta = pl.read_parquet(SUMMARY / "sys_gap_meta.parquet")
    meta = meta.filter(pl.col("condition") != "Alzheimer disease + SEA-AD (adnc)")  # same two cohorts as plain AD
    return Fig7Data(types=types, meta=meta.select("condition", "type", "prediction", "k", "cohorts", "n_case",
                                                  "n_control", "delta_z", "lo_z", "hi_z", "i2", "verdict_z"))  # fmt: skip


def _type_name(t: str) -> str:
    return CELL_TYPE_NAMES.get(t, t)


def _clip(ax: Axes, y: np.ndarray, lo: np.ndarray, hi: np.ndarray, xlim: tuple[float, float], color: str) -> None:
    """Arrow heads where an interval runs past the axis."""
    for yy, a, b in zip(y, lo, hi, strict=True):
        if np.isfinite(a) and a < xlim[0]:
            ax.annotate("", (xlim[0], yy), (xlim[0] + 0.06 * (xlim[1] - xlim[0]), yy),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.8, "mutation_scale": 6})  # fmt: skip
        if np.isfinite(b) and b > xlim[1]:
            ax.annotate("", (xlim[1], yy), (xlim[1] - 0.06 * (xlim[1] - xlim[0]), yy),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.8, "mutation_scale": 6})  # fmt: skip


TYPE_ORDER = ("excitatory neuron", "inhibitory neuron", "astrocyte", "microglia", "oligodendrocyte", "OPC", "vascular",
              "CD4 T", "CD8 T", "other T", "B", "NK", "monocyte", "DC")  # fmt: skip
POOL_NAMES = {
    "Alzheimer disease": "Alzheimer's (PsychAD MSSM + RADC)",
    "Alzheimer disease + SEA-AD (niaaa)": "Alzheimer's, adding SEA-AD",
    "CMV seropositive": "Cytomegalovirus",
    "Parkinson disease": "Parkinson's",
    "sarcopenia": "Sarcopenia",
}


def _pretty_type(t: str) -> str:
    return " − ".join(_type_name(x) if x != "OPC" else "OPC" for x in t.split(" - "))


def _type_panel(ax: Axes, t: pl.DataFrame, title: str, xlim: tuple[float, float] | None, bulk: bool = False) -> None:
    styles = list(zip((S1, S2, S3, GREY), ("o", "s", "^", "D"), strict=True))
    if bulk:
        rows = t.sort("condition", "cohort", "subset")
        labels = [_cohort(r["cohort"]) + (f", {r['subset']}" if r["subset"] not in (None, "all", "basal") else "")
                  for r in rows.iter_rows(named=True)]  # fmt: skip
        y = np.arange(rows.height, dtype=float)
        est, lo, hi = (rows[c].to_numpy() for c in ("delta_years", "lo", "hi"))
        _forest(ax, y, est, lo, hi, S1, "o", np.ones(rows.height, bool), size=16)
        ax.set_yticks(y, [f"{lab} ({a}/{b})" for lab, a, b in zip(labels, rows["n_case"], rows["n_control"], strict=True)])
    else:
        cohorts = list(dict.fromkeys(t.sort("n_control", descending=True)["cohort"].to_list()))
        rank = {x: i for i, x in enumerate(TYPE_ORDER)}
        types = sorted(set(t["type"].to_list()), key=lambda x: (rank.get(x, 99), x))
        y0 = np.arange(len(types), dtype=float)
        step = 0.72 / max(len(cohorts), 1)
        for j, coh in enumerate(cohorts):
            color, marker = styles[j % len(styles)]
            sub = {r["type"]: r for r in t.filter(pl.col("cohort") == coh).iter_rows(named=True)}
            y = y0 - 0.36 + step * (j + 0.5)

            def get(k: str, sub: dict = sub) -> np.ndarray:
                return np.array([sub[x][k] if x in sub and sub[x][k] is not None else np.nan for x in types], float)

            est, lo, hi = get("delta_years"), get("lo"), get("hi")
            own = np.array([sub[x]["clock"] == "own" if x in sub else True for x in types])
            first = next(iter(sub.values()))
            _forest(ax, y, est, lo, hi, color, marker, own, size=13,
                    label=f"{_cohort(coh)} ({first['n_case']}/{first['n_control']})")  # fmt: skip
            if xlim:
                _clip(ax, y, lo, hi, xlim, color)
        ax.set_yticks(y0, [_type_name(x) for x in types])
        ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.3), ncol=2 if len(cohorts) > 3 else 1,
                  handletextpad=0.2, columnspacing=0.8, fontsize=6)  # fmt: skip
    if xlim:
        ax.set_xlim(*xlim)
    ax.invert_yaxis()
    _zero(ax)
    ax.set_xlabel("patients − controls (years of acceleration)")
    ax.set_title(title, fontweight="normal")
    _xgrid(ax)
    _plain(ax, left=False)


def fig7(d: Fig7Data, out: Path = OUT, xlim: tuple[float, float] = (-25.0, 30.0)) -> list[Path]:
    fig = plt.figure(figsize=(WIDE, 10.6))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.1, 1.1, 0.6, 1.3], hspace=1.05, wspace=0.55)
    slots = [gs[0, 0], gs[0, 1], gs[1, 0], gs[1, 1], gs[2, :]]
    for i, ((title, conds), slot) in enumerate(zip(PANELS.items(), slots, strict=True)):
        bulk = title.startswith("Bulk")
        ax = fig.add_subplot(slot) if not bulk else fig.add_subplot(slot.subgridspec(1, 3)[0, 1:])
        t = d.types.filter(pl.col("condition").is_in(list(conds)))
        if t.height:
            _type_panel(ax, t, title, None if bulk else xlim, bulk=bulk)
        else:
            placeholder(ax, title, "no rows in sys_gap_predictions.parquet (guard 'none')")
        _label(ax, "abcde"[i], dx=-0.02)

    ax = fig.add_subplot(gs[3, :].subgridspec(1, 5)[0, 1:3])
    m = d.meta.sort("condition", "type")
    y = np.arange(m.height, dtype=float)
    holds = (m["verdict_z"] == "hold").to_numpy()
    _forest(ax, y, m["delta_z"].to_numpy(), m["lo_z"].to_numpy(), m["hi_z"].to_numpy(), S1, "o", holds, size=16)
    fails = (m["verdict_z"] == "fail").to_numpy()
    ax.scatter(m["delta_z"].to_numpy()[fails], y[fails], marker="x", s=30, color=S2, zorder=4, linewidths=1.3)
    _zero(ax)

    def cohort_list(s: str) -> str:
        return ", ".join(_cohort(x.split(":")[0]) for x in s.split(", "))

    ax.set_yticks(y, [f"{POOL_NAMES.get(c, c)}: {_pretty_type(t)}" for c, t in zip(m["condition"], m["type"], strict=True)])
    for yy, r in zip(y, m.iter_rows(named=True), strict=True):
        ax.text(1.03, yy, f"{r['verdict_z']} · {r['k']} cohorts · I² {r['i2']:.0%} · {cohort_list(r['cohorts'])}",
                transform=ax.get_yaxis_transform(), fontsize=5.6, va="center", color=INK2)  # fmt: skip
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.set_xlabel("pooled gap (z units of the controls' residual spread)")
    ax.set_title("Pooled across cohorts (random effects, 95 % interval)\nfilled: holds; cross: fails; open: inconclusive",
                 fontweight="normal")  # fmt: skip
    _xgrid(ax)
    _plain(ax, left=False)
    _label(ax, "f", dx=-0.02)
    fig.text(0.01, 0.06, "a-d: filled marker = the cohort's own clock; open marker = external clock of the tissue. "
             "Brackets: patients/controls.\nArrows: interval runs past the axis.", fontsize=6, color=INK2)  # fmt: skip
    return save(fig, 7, "cell_type_gaps", out)


# ---------------------------------------------------------------- driver


FIGURES: dict[int, tuple[Callable[[], object], Callable[..., list[Path]]]] = {
    1: (load_fig1, fig1),
    2: (load_fig2, fig2),
    3: (load_fig3, fig3),
    4: (load_fig4, fig4),
    5: (load_fig5, fig5),
    6: (load_fig6, fig6),
    7: (load_fig7, fig7),
}


def build(only: Sequence[int] = (), out: Path = OUT) -> list[Path]:
    style()
    paths: list[Path] = []
    for n, (load, draw) in FIGURES.items():
        if only and n not in only:
            continue
        paths += draw(load(), out=out)
    return paths
