import polars as pl

from rna_age.positive_controls_inventory import condition_key, from_dbscan, merge, roll_up


def _dbscan(arms: str, healthy: int) -> pl.DataFrame:
    return pl.DataFrame({
        "accession": ["GSE1"], "disease_arms": [arms], "tissue": ["blood"], "assay": ["10x 3'"],
        "n_healthy": [healthy], "eligible": [True],
    })


def _geo(gse: str, disease: str, case: int, ctrl: int) -> pl.DataFrame:
    return pl.DataFrame({
        "gse": [gse], "disease": [disease], "tissue": ["blood"], "is_single_cell": [False], "is_rnaseq": [True],
        "n_case": [case], "n_ctrl": [ctrl], "n_case_age": [case], "n_ctrl_age": [ctrl], "verdict": ["usable"],
        "system": ["neurodegenerative"],
    })


def test_condition_key():
    assert condition_key("COVID-19 (severe)") == "covid 19"
    assert condition_key("Alzheimer's disease (AD)") == condition_key("Alzheimer disease") == "alzheimer disease"
    assert condition_key("Down syndrome with Alzheimer's disease") == "down syndrome"
    assert condition_key("type II diabetes mellitus") == "type 2 diabetes"
    assert condition_key("gout") == "gout"
    assert condition_key(None) is None


def test_dbscan_arms_split():
    d = from_dbscan(_dbscan("COVID-19:40; Hypertension; sepsis:2", 10))
    assert d["condition_label"].to_list() == ["COVID-19", "Hypertension", "sepsis"]
    assert d["n_case"].to_list() == [40, None, 2]


def test_merge_keeps_closest_reading_and_drops_cancer():
    tables = {
        "geo_agerel": pl.concat([_geo("GSE1", "COVID-19", 5, 5), _geo("GSE2", "lung cancer", 9, 9)]),
        "dbscan": _dbscan("COVID-19:40", 10),
    }
    s = merge(tables)
    assert s.height == 1
    row = s.row(0, named=True)
    assert row["search"] == "geo_agerel" and row["found_in"] == "dbscan,geo_agerel" and row["passes"]
    assert row["family"] == "infection"


def test_roll_up_poolable_needs_two_passing_studies():
    tables = {"geo_agerel": pl.concat([_geo("GSE1", "Alzheimer's disease", 5, 5),
                                       _geo("GSE2", "Alzheimer's disease", 4, 3),
                                       _geo("GSE3", "Alzheimer's disease", 2, 9)])}
    c = roll_up(merge(tables))
    r = c.row(0, named=True)
    assert (r["n_studies"], r["n_passing"], r["poolable"]) == (3, 2, True)
    assert r["case_donors_passing"] == 9
