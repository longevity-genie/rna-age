import numpy as np

from rna_age.train.sys_gap_meta import dersimonian_laird


def test_dl_equal_studies_is_fixed_effect():
    m = dersimonian_laird(np.array([0.5, 0.5]), np.array([0.2, 0.2]))
    assert abs(m["mu"] - 0.5) < 1e-9 and m["tau2"] == 0.0
    assert abs(m["se"] - 0.2 / np.sqrt(2)) < 1e-9


def test_dl_heterogeneity_widens():
    m = dersimonian_laird(np.array([0.0, 2.0]), np.array([0.1, 0.1]))
    assert m["tau2"] > 0 and m["se"] > 0.1 / np.sqrt(2) and m["i2"] > 0.9


def test_parkinson_pool_takes_external_d3cb449b_and_psychad_pd_own(tmp_path, monkeypatch):
    import polars as pl

    from rna_age.train import sys_gap_meta as sm
    from rna_age.train.sys_gap import PSYCHAD_PD, cohort_tag

    (pool,) = [p for p in sm.POOLS if p.condition == "Parkinson disease"]
    assert pool.cohorts == (("d3cb449b", ("external:brain",)), (cohort_tag(PSYCHAD_PD), ("own",)))
    assert pool.predictions == (("microglia", "accelerates"), ("microglia - OPC", "accelerates"))

    def row(cohort, clock, t, dz, status):
        return {"cohort": cohort, "clock": clock, "level": "coarse", "type": t, "status": status, "delta_z": dz,
                "lo_z": dz - 0.4, "hi_z": dz + 0.4, "n_case": 10, "n_control": 20}  # fmt: skip

    rows = []
    for cohort, clock in (("d3cb449b", "external:brain"), ("37a17b78-pd", "own")):
        rows += [row(cohort, clock, "microglia", 0.5, "ok"), row(cohort, clock, "OPC", 0.1, "ok"),
                 row(cohort, clock, "microglia - OPC", 0.4, "")]  # fmt: skip
    rows += [row("d3cb449b", "own", "microglia", -3.0, "ok"), row("37a17b78", "own", "microglia", -3.0, "ok")]
    pl.DataFrame(rows).write_parquet(tmp_path / "sys_gap_contrast.parquet")
    monkeypatch.setattr(sm, "SUMMARY", tmp_path)
    out = sm.run((pool,), write=False)
    m = out.filter(pl.col("type") == "microglia").row(0, named=True)
    assert m["k"] == 2 and m["cohorts"] == "d3cb449b:external:brain, 37a17b78-pd:own"
    assert abs(m["delta_z"] - 0.5) < 1e-9 and m["verdict_z"] == "hold"  # the own-clock / AD rows are not used
    assert out.filter(pl.col("type") == "microglia - OPC")["k"][0] == 2
