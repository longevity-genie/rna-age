import numpy as np
import polars as pl

from rna_age.sources.ncbi_geo import map_counts
from rna_age.train import bulk_controls
from rna_age.train.bulk_controls import BulkControl, labels, run_predictions, score_control


def test_map_counts_drops_unmapped_sums_shared_and_fills_zero():
    counts = pl.DataFrame({"geneid": [1, 2, 3, 4], "GSM1": [5, 7, 11, 13], "GSM2": [1, 2, 3, 4]})
    ann = pl.DataFrame({"geneid": [1, 2, 3], "gene_id": ["ENSG2", "ENSG2", "ENSG1"]})  # 4 has no Ensembl id
    m = map_counts(counts, ann, ["ENSG1", "ENSG2", "ENSG3"])
    assert m["gene_id"].to_list() == ["ENSG1", "ENSG2", "ENSG3"]
    assert m["GSM1"].to_list() == [11, 12, 0]
    assert m["GSM2"].to_list() == [3, 3, 0]


def _table(rng: np.random.Generator, n: int = 160, shift: float = 4.0) -> pl.DataFrame:
    age = rng.uniform(5, 70, n)
    case = rng.random(n) < 0.5
    pred = 25 + 0.6 * age + shift * case + rng.normal(0, 2, n)
    return pl.DataFrame({
        "gse": "GSE1", "gsm": [f"GSM{i:04d}" for i in range(n)], "donor": [f"d{i}" for i in range(n)],
        "arm": np.where(case, "case", "normal"), "age_years": age,
        "sex": np.where(rng.random(n) < 0.5, "male", "female"), "batch": np.where(rng.random(n) < 0.5, "A", "B"),
        "exclude_reason": None, "pred": pred,
    })  # fmt: skip


def test_score_control_recovers_shift_and_respects_age_subset():
    tab = _table(np.random.default_rng(0))
    spec = BulkControl("GSE1", "trisomy", "blood", "clock", "accelerates", "adults", min_age=18, batch=True)
    out = score_control(spec, tab, n_boot=200)
    (p,) = out["predictions"]
    assert p["counted"] and p["verdict"] == "hold" and p["lo"] < 4.0 < p["hi"]
    (t,) = out["type"]
    assert t["n_donors"] == int((tab["age_years"] >= 18).sum()) and abs(t["slope"] - 0.6) < 0.15
    assert out["contrast"][0]["covariates"].endswith("+batch")


def test_contaminated_series_is_exploratory():
    tab = _table(np.random.default_rng(1))
    spec = BulkControl("GSE1", "sarcopenia", "muscle", "clock", "accelerates")
    (p,) = score_control(spec, tab, n_train=3, n_boot=100)["predictions"]
    assert not p["counted"] and p["prediction"] == "exploratory" and p["contaminated"]


def test_labels_keep_usable_arms_only():
    lab = pl.DataFrame(
        {
            "gse": ["G"] * 4,
            "gsm": list("abcd"),
            "arm": ["case", "normal", None, "case"],
            "exclude_reason": [None, None, None, "single_nucleus"],
            "age_years": [1.0, 2.0, 3.0, 4.0],
        }
    )
    assert labels("G", lab)["gsm"].to_list() == ["a", "b"]


def test_series_predictions_average_the_members(tmp_path, monkeypatch):
    monkeypatch.setattr(bulk_controls, "OUTPUT", tmp_path / "output")
    monkeypatch.setattr(bulk_controls, "PRED_DIR", tmp_path / "pred")
    monkeypatch.setattr(bulk_controls, "ATLAS_MEMBERS", {"ens": ("m1", "m2")})
    (tmp_path / "pred").mkdir()
    pl.DataFrame(
        {
            "sample_id": ["a", "b", "a", "b", "c"],
            "run": ["m1", "m1", "m2", "m2", "m1"],
            "pred": [10.0, 20.0, 30.0, 40.0, 5.0],
        }
    ).write_parquet(tmp_path / "pred" / "G.parquet")
    out = run_predictions("ens", ["a", "b", "c"], "G").sort("sample_id")
    assert out["sample_id"].to_list() == ["a", "b"] and out["pred"].to_list() == [20.0, 30.0]
    assert run_predictions("ens", ["a"], "OTHER").height == 0


def _timepoints(rng: np.random.Generator, n: int = 60, shift: float = 3.0) -> pl.DataFrame:
    """Donors with basal / post / recovery samples, all men; a stable donor trait gives test-retest."""
    age = rng.uniform(46, 68, n)
    case = np.arange(n) % 2 == 0
    bmi = rng.normal(28, 3, n)
    trait = rng.normal(0, 2, n)
    rows = []
    for i in range(n):
        for k, tp in enumerate(("basal", "post", "recovery")):
            rows.append({"gse": "GSE202295", "gsm": f"GSM{i:03d}{k}", "donor": f"d{i:03d}",
                         "arm": "case" if case[i] else "normal", "age_years": age[i], "sex": "male", "batch": None,
                         "exclude_reason": None, "timepoint": tp, "bmi": bmi[i],
                         "pred": 20 + 0.5 * age[i] + shift * case[i] + trait[i] + rng.normal(0, 0.7)})  # fmt: skip
    return pl.DataFrame(rows)


def test_t2d_units_basal_and_donor_mean_with_one_sex():
    tab = _timepoints(np.random.default_rng(4))
    basal = BulkControl("GSE202295", "type 2 diabetes", "muscle", "clock", "accelerates", "basal",
                        timepoint="basal", retest=("basal", "recovery"))  # fmt: skip
    assert bulk_controls.units(basal, tab).height == 60
    out = score_control(basal, tab, n_boot=200)
    (t,) = out["type"]
    assert t["n_donors"] == 60 and t["n_controls"] == 30 and t["n_cases"] == 30
    assert t["n_test_retest"] == 30 and t["test_retest_r"] > 0.7  # trait SD 2 vs noise 0.7
    (p,) = out["predictions"]
    assert p["counted"] and p["verdict"] == "hold" and p["lo"] < 3.0 < p["hi"]
    assert out["contrast"][0]["covariates"] == "age+age2 (one sex)"
    mean = BulkControl("GSE202295", "type 2 diabetes", "muscle", "clock", "exploratory", "donor mean",
                       unit="donor_mean")  # fmt: skip
    u = bulk_controls.units(mean, tab)
    assert u.height == 60 and u["donor"].n_unique() == 60
    d0 = tab.filter(pl.col("donor") == "d000")["pred"].mean()
    assert abs(u.filter(pl.col("donor") == "d000")["pred"][0] - d0) < 1e-12
    (pm,) = score_control(mean, tab, n_boot=200)["predictions"]
    assert not pm["counted"] and pm["lo"] < 3.0 < pm["hi"]
    bmi = BulkControl("GSE202295", "type 2 diabetes", "muscle", "clock", "exploratory", "basal + BMI",
                      timepoint="basal", covariates=("bmi",))  # fmt: skip
    o = score_control(bmi, tab.with_columns(bmi=pl.when(pl.col("donor") == "d001").then(None).otherwise("bmi")),
                      n_boot=100)  # fmt: skip
    assert o["contrast"][0]["covariates"].endswith("+bmi") and o["type"][0]["n_donors"] == 59  # no BMI: leaves


def test_one_sex_design_leaves_the_case_effect_unchanged():
    from rna_age.train.sys_gap import case_effect, design

    rng = np.random.default_rng(0)
    n = 50
    age, case = rng.uniform(40, 70, n), rng.random(n) < 0.5
    y = 2.0 * case + 0.1 * age + rng.normal(0, 1, n)
    X = design(age, np.array(["male"] * n), None, case)
    a = age - age.mean()
    X0 = np.column_stack([np.ones(n), case.astype(float), a, a**2])
    assert np.isclose(case_effect(y, X), case_effect(y, X0))
    Xc = design(age, np.array(["male"] * n), None, case, covars=age[:, None])
    assert Xc.shape[1] == X.shape[1] + 1


def test_t2d_controls_registered():
    t2d = [c for c in bulk_controls.CONTROLS if c.gse == "GSE202295"]
    counted = [c for c in t2d if c.kind == "accelerates"]
    assert len(counted) == 1 and counted[0].clock == bulk_controls.HEADLINE and counted[0].timepoint == "basal"
    assert counted[0].condition == "type 2 diabetes" and counted[0].retest == ("basal", "recovery")
    assert {c.subset for c in t2d if c.clock == bulk_controls.HEADLINE} == {"basal", "donor mean", "basal + BMI"}
    assert any(c.clock == bulk_controls.ATLAS_PAIR for c in t2d)
    assert len({(c.gse, c.clock, c.subset) for c in bulk_controls.CONTROLS}) == len(bulk_controls.CONTROLS)
