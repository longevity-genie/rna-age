"""Small-RNA libraries leave the age table (RM38): ARCHS4 marks them by library_selection."""

import polars as pl

from rna_age.sources.archs4 import small_rna


def test_size_fractionation_is_small_rna():
    df = pl.DataFrame({"library_selection": ["size fractionation", "cDNA", None, "Size Fractionation"]})
    assert df.select(small_rna(df.columns)).to_series().to_list() == [True, False, False, True]


def test_no_selection_column_marks_nothing():
    df = pl.DataFrame({"x": [1]})
    assert df.select(small_rna(df.columns)).to_series().to_list() == [False]
