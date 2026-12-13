"""Tests of :func:`utespac.load_data.load_data`."""
import numpy as np
import pytest

from utespac.load_data import load_data

INFO = {"tableNames": ["X_1s"], "tableScanFrequency": [1], "tableNumberOfColumns": [5]}
#: year, day of year, HHMM, seconds, value
ROWS = ["2020,10,0,1,4.0", "2020,10,0,2,5.0", "2020,10,0,3,6.0"]


@pytest.mark.parametrize("rows, loaded", [(ROWS, True), ([], False)],
                         ids=["three-rows", "no-rows"])
def test_a_file_without_rows_leaves_its_table_unloaded(tmp_path, rows, loaded):
    """A file holding no data row is reported and its table stays None; a
    file with rows loads with its values in file order."""
    path = tmp_path / "X_1s_2020_01_10.csv"
    path.write_text("".join(r + "\n" for r in rows))
    if loaded:
        data, data_info = load_data([str(path)], 1, 1, INFO, ["X_1s"])
        np.testing.assert_array_equal(data[0][:3, 4], [4.0, 5.0, 6.0])
        assert data_info[0] == ["file: X_1s_2020_01_10.csv"]
    else:
        with pytest.warns(UserWarning, match="no data rows"):
            data, data_info = load_data([str(path)], 1, 1, INFO, ["X_1s"])
        assert data[0] is None
        assert data_info[0] == []
