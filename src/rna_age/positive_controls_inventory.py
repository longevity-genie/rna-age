"""RM34 step 4: one inventory of positive-control studies, merged from the four searches and scored per condition.

The scan (`positive_controls_usability`) read each study's metadata and gave a verdict; the three later searches
(GEO per age-related disease, the single-cell web and repository search, the HCA/DISCO/SCEA/PBMCpedia scan) each
kept their own columns. Here every study becomes one row per (accession, condition) with the same fields: donors
per arm, donors with an age, an assay kind and the source's own verdict. Under D14 a study counts for a condition
when each arm has at least ``MIN_ARM`` donors (with ages where the source counts them); studies are then pooled per
condition by meta-analysis, so the roll-up counts the studies that pass and the donors they bring.

A study found by several searches is kept once, from the search that read it most closely (``SOURCE_RANK``).
Conditions are named by a normalised label and grouped into the health clock's disease families
(`rna_age.train.health.disease_category`), else the family or system the search gave. Cancer is left out.
"""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl

from rna_age.positive_controls import is_cancer
from rna_age.train.health import disease_category

MIN_ARM = 3
# The searches' own family or system names, mapped onto the health clock's families where one fits.
FAMILY_ALIASES = {
    "autoimmune": "autoimmune_inflammatory", "immune": "autoimmune_inflammatory", "metabolic/islets": "metabolic",
    "endocrine": "metabolic", "renal": "kidney", "lung": "fibrotic_lung", "respiratory": "fibrotic_lung",
    "ageing syndromes": "progeroid",
}
# The scan scored metadata per donor; the GEO search parsed sample characteristics; the two web searches counted
# from portals and papers. A lower rank wins when one study appears in several.
SOURCE_RANK = {"scan": 0, "geo_agerel": 1, "dbscan": 2, "scweb": 3}

SCHEMA = {
    "search": pl.String,
    "accession": pl.String,
    "condition_label": pl.String,
    "tissue": pl.String,
    "assay_kind": pl.String,
    "n_case": pl.Int64,
    "n_control": pl.Int64,
    "n_case_age": pl.Int64,
    "n_control_age": pl.Int64,
    "source_verdict": pl.String,
    "family_hint": pl.String,
}


# Conditions the searches spell many ways, by a canonical name; the first match wins, so a label naming two
# (Down syndrome with Alzheimer's disease) goes to the one listed first. A label matching none keeps its own key.
CANON: list[tuple[str, str]] = [
    ("down syndrome", r"down syndrome|trisomy 21"),
    ("progeria", r"progeria|hutchinson|hgps|werner syndrome"),
    ("alzheimer disease", r"alzheimer"),
    ("parkinson disease", r"parkinson"),
    ("amyotrophic lateral sclerosis", r"amyotrophic|\bals\b"),
    ("frontotemporal dementia", r"frontotemporal|\bftd\b"),
    ("huntington disease", r"huntington"),
    ("multiple sclerosis", r"multiple sclerosis"),
    ("type 1 diabetes", r"type (1|i) diabet|\bt1d\b"),
    ("type 2 diabetes", r"type (2|ii) diabet|\bt2d\b"),
    ("cytomegalovirus infection", r"cytomegalovirus|\bcmv (infection|seropositive)"),
    ("covid 19", r"covid|sars cov 2"),
    ("sarcopenia", r"sarcopeni"),
    ("chronic obstructive pulmonary disease", r"chronic obstructive|\bcopd\b"),
    ("idiopathic pulmonary fibrosis", r"idiopathic pulmonary fibrosis|\bipf\b"),
    ("rheumatoid arthritis", r"rheumatoid"),
    ("osteoarthritis", r"osteoarthritis"),
    ("systemic lupus erythematosus", r"lupus|\bsle\b"),
    ("crohn disease", r"crohn"),
    ("ulcerative colitis", r"ulcerative colitis"),
    ("heart failure", r"heart failure"),
    ("coronary artery disease", r"coronary artery disease|coronary heart"),
    ("chronic kidney disease", r"chronic kidney|\bckd\b"),
    ("fatty liver disease", r"nafld|nash|masld|mash|fatty liver|steatohepatitis"),
    ("hiv infection", r"\bhiv\b"),
    ("schizophrenia", r"schizophreni"),
]


def condition_key(label: str | None) -> str | None:
    """A canonical name for a condition the searches spell many ways ('Alzheimer's disease (AD)' → 'alzheimer
    disease'), else the label lowercased with punctuation dropped: 'COVID-19 (severe)' → 'covid 19'."""
    if not label:
        return None
    s = re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()
    for name, rx in CANON:
        if re.search(rx, s):
            return name
    return s or None


def _assay(text: str | None, single_cell: bool | None = None) -> str:
    if single_cell:
        return "single-cell"
    t = (text or "").lower()
    if re.search(r"single|10x|snrna|scrna|smart-seq|drop-?seq|cell", t):
        return "single-cell"
    if re.search(r"array|affymetrix|illumina human|agilent", t):
        return "array"
    if re.search(r"rna-?seq|bulk|sequenc", t):
        return "bulk"
    return "unknown"


def from_scan(u: pl.DataFrame) -> pl.DataFrame:
    return u.select(
        search=pl.lit("scan"),
        accession=pl.col("dataset_id"),
        condition_label=pl.col("condition"),
        tissue=pl.col("tissue"),
        assay_kind=pl.when(pl.col("source") == "bulk").then(pl.lit("bulk")).otherwise(pl.lit("single-cell")),
        n_case=pl.col("n_case"),
        n_control=pl.col("n_control"),
        # donors inside the arms' common age support: the ones a matched comparison can use
        n_case_age=pl.col("n_case_support"),
        n_control_age=pl.col("n_control_support"),
        source_verdict=pl.col("verdict"),
        family_hint=pl.lit(None, dtype=pl.String),  # its target_system is a tissue class, not a disease family
    )


def from_geo_agerel(g: pl.DataFrame) -> pl.DataFrame:
    return g.select(
        search=pl.lit("geo_agerel"),
        accession=pl.col("gse"),
        condition_label=pl.col("disease"),
        tissue=pl.col("tissue"),
        assay_kind=pl.when(pl.col("is_single_cell")).then(pl.lit("single-cell"))
        .when(pl.col("is_rnaseq")).then(pl.lit("bulk")).otherwise(pl.lit("array")),
        n_case=pl.col("n_case"),
        n_control=pl.col("n_ctrl"),
        n_case_age=pl.col("n_case_age"),
        n_control_age=pl.col("n_ctrl_age"),
        source_verdict=pl.col("verdict"),
        family_hint=pl.col("system"),
    )


def from_scweb(s: pl.DataFrame) -> pl.DataFrame:
    # One row per series with its condition text; ages are counted over the series, not per arm.
    return s.filter(~pl.col("notes").fill_null("").str.contains("auto-excluded")).select(
        search=pl.lit("scweb"),
        accession=pl.col("accession"),
        condition_label=pl.col("conditions"),
        tissue=pl.col("tissue"),
        assay_kind=pl.col("assay").map_elements(_assay, return_dtype=pl.String),
        n_case=pl.col("n_case"),
        n_control=pl.col("n_healthy"),
        n_case_age=pl.lit(None, dtype=pl.Int64),
        n_control_age=pl.lit(None, dtype=pl.Int64),
        source_verdict=pl.when(pl.col("qualifies")).then(pl.lit("qualifies")).otherwise(pl.lit("not")),
        family_hint=pl.col("family"),
    )


def from_dbscan(d: pl.DataFrame) -> pl.DataFrame:
    """``disease_arms`` is 'label:n; label:n; label' → one row per arm, each against the study's healthy donors."""
    rows: list[dict] = []
    for r in d.iter_rows(named=True):
        for part in (r["disease_arms"] or "").split(";"):
            part = part.strip()
            if not part:
                continue
            label, _, n = part.rpartition(":")
            if not label or not n.strip().isdigit():
                label, n = part, ""
            rows.append({
                "search": "dbscan",
                "accession": r["accession"],
                "condition_label": label.strip(),
                "tissue": r["tissue"],
                "assay_kind": _assay(r["assay"]),
                "n_case": int(n) if n.strip().isdigit() else None,
                "n_control": r["n_healthy"],
                "n_case_age": None,
                "n_control_age": None,
                "source_verdict": "eligible" if r["eligible"] else "not",
                "family_hint": None,
            })
    return pl.DataFrame(rows, schema=SCHEMA)


def passes(df: pl.DataFrame, min_arm: int = MIN_ARM) -> pl.Expr:
    """D14's bar per study: each arm has ``min_arm`` donors, counted with ages where the search counted them."""
    case = pl.coalesce("n_case_age", "n_case")
    ctrl = pl.coalesce("n_control_age", "n_control")
    return (case >= min_arm) & (ctrl >= min_arm)


def merge(tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    parts = [f(tables[k]).cast(SCHEMA) for k, f in (
        ("scan", from_scan), ("geo_agerel", from_geo_agerel), ("dbscan", from_dbscan), ("scweb", from_scweb),
    ) if k in tables]
    df = pl.concat(parts).filter(pl.col("accession").is_not_null() & pl.col("condition_label").is_not_null())
    labels = df["condition_label"].to_list()
    df = df.with_columns(
        condition=pl.Series([condition_key(x) for x in labels], dtype=pl.String),
        is_cancer=pl.Series([is_cancer(x) for x in labels], dtype=pl.Boolean),
        family=pl.Series([disease_category(x) for x in labels], dtype=pl.String),
        rank=pl.col("search").replace_strict(SOURCE_RANK, return_dtype=pl.Int64),
    )
    df = df.filter(~pl.col("is_cancer") & (pl.col("family").fill_null("") != "control")).drop("is_cancer")
    hint = pl.col("family_hint").replace(FAMILY_ALIASES)
    df = df.with_columns(family=pl.coalesce("family", hint, pl.lit("other")))
    df = df.with_columns(passes=passes(df).fill_null(False))
    # one row per (accession, condition): the closest reading wins; the searches that also found it are kept
    found_in = df.group_by("accession", "condition").agg(
        found_in=pl.col("search").unique().sort().str.join(",")
    )
    return (
        df.sort("rank", maintain_order=True)
        .unique(["accession", "condition"], keep="first", maintain_order=True)
        .join(found_in, on=["accession", "condition"], how="left")
        .drop("rank")
        .sort("family", "condition", "accession")
    )


def roll_up(studies: pl.DataFrame) -> pl.DataFrame:
    """Per condition: studies found, studies passing D14's bar, and the donors the passing ones bring."""
    ok = pl.col("passes")
    return (
        studies.group_by("condition")
        .agg(
            # one family per condition: the commonest the studies gave, "other" only when none gave a family
            family=pl.col("family").filter(pl.col("family") != "other").mode().sort().first().fill_null("other"),
            n_studies=pl.len(),
            n_passing=ok.sum(),
            case_donors_passing=pl.col("n_case").filter(ok).sum(),
            control_donors_passing=pl.col("n_control").filter(ok).sum(),
            assays=pl.col("assay_kind").filter(ok).unique().sort().str.join(","),
            accessions_passing=pl.col("accession").filter(ok).sort().str.join(","),
            searches=pl.col("found_in").str.split(",").list.explode(keep_nulls=False, empty_as_null=False).unique().sort().str.join(","),
        )
        .with_columns(poolable=pl.col("n_passing") >= 2)
        .select("family", pl.exclude("family"))
        .sort(["poolable", "n_passing", "case_donors_passing"], descending=True)
    )


TABLES = {
    "scan": "positive_controls_usability.parquet",
    "geo_agerel": "positive_controls_geo_agerel_series.parquet",
    "dbscan": "positive_controls_dbscan.parquet",
    "scweb": "positive_controls_scweb.parquet",
}


def run(summary: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    tables = {k: pl.read_parquet(summary / f) for k, f in TABLES.items() if (summary / f).exists()}
    studies = merge(tables)
    conditions = roll_up(studies)
    studies.write_parquet(summary / "positive_controls_inventory.parquet", compression="zstd")
    conditions.write_parquet(summary / "positive_controls_inventory_conditions.parquet", compression="zstd")
    return studies, conditions
