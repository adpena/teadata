import pytest

from teadata.manifest import ContractError
from teadata.native_state_enrollment import _count_column


def test_count_column_reads_only_the_reviewed_table():
    page = "Table 25\nYear Number\n2024-25 435,000 0.3 7.1\n2025-26 446,633 2.4 8.2\nTable 26\n2025-26 999 0.0"
    assert _count_column(page, 25, 2025) == {2025: "435,000", 2026: "446,633"}


@pytest.mark.parametrize("rows", [
    "2024-25 100 1.0 2.0\n2025-26",         # count absent
    "2025-26 123 1.0 2.0",                       # absent first year
    "2024-25 100 1.0 2.0\n2024-25 123 1.0 2.0",    # duplicate
    "2024-25 100 1.0 2.0\n2025-27 123 1.0 2.0",    # mismatched ending year
    "2024-25 100 1.0 2.0\n2025-26 * 1.0 2.0",      # unexpected suppression
    "2024-25 100 1.0 2.0\n2025-26 1,23 1.0 2.0",   # malformed count
])
def test_count_column_refuses_incomplete_or_changed_rows(rows):
    with pytest.raises(ContractError):
        _count_column("Table 25\nYear Number\n" + rows, 25, 2025)


def test_count_column_requires_publisher_column_order():
    page = "Table 25\nYear Representation Number\n2025-26 123 1.0 2.0"
    with pytest.raises(ContractError):
        _count_column(page, 25, 2026)
