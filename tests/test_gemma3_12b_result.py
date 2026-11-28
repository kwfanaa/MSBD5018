from part1.gemma import get_gemma3_12b_result
from part1.common import DatasetType


def test_get_gemma3_12b_20_rows():
    output = get_gemma3_12b_result(DatasetType.MATCHED, 20)
    assert len(output) == 20
