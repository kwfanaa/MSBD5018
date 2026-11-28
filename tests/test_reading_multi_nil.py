from part1.common import read_multi_nil, DatasetType


def test_read_multi_nil():
    df_matched = read_multi_nil(DatasetType.MATCHED)
    assert len(df_matched) == 2500
    assert set(df_matched.genre.unique()) == {
        "telephone",
        "slate",
        "travel",
        "government",
        "fiction",
    }

    df_mismatched = read_multi_nil(DatasetType.MISMATCHED)
    assert len(df_mismatched) == 2500
    assert set(df_mismatched.genre.unique()) == {
        "oup",
        "letters",
        "nineeleven",
        "verbatim",
        "facetoface",
    }
