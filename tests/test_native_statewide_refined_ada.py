import pytest

from teadata.manifest import ContractError
from teadata.native_statewide_refined_ada import _final_report_line


def test_archived_sof_reads_only_the_named_final_line_one_cell():
    rows = [
        ("2012-2013 Statewide Summary of Finances", None, None),
        ("Payment Cycle: Final", "Run ID: 31190", "FEB 25, 2021"),
        ("Students", "LPE", "Final"),
        ("1.", "Refined Average Daily Attendance (ADA)", "4699615.846"),
    ]
    assert _final_report_line(rows, 2013, "31190", 2, "FEB 25, 2021", 4) == "4699615.846"
    with pytest.raises(ContractError, match="identity"):
        _final_report_line(rows, 2013, "39999", 2, "FEB 25, 2021", 4)
    with pytest.raises(ContractError, match="Line 1 cell"):
        _final_report_line(rows, 2013, "31190", 1, "FEB 25, 2021", 4)
    with pytest.raises(ContractError, match="physical statewide SOF Line 1 row"):
        _final_report_line(rows, 2013, "31190", 2, "FEB 25, 2021", 5)
    with pytest.raises(ContractError, match="one statewide Refined ADA row"):
        _final_report_line([*rows, rows[-1]], 2013, "31190", 2, "FEB 25, 2021", 4)
