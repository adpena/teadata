"""The TAPR student membership series uses original, independently reported percentages."""
from decimal import Decimal

import pyarrow as pa
import pytest

from teadata.manifest import ContractError
from teadata.native_membership_groups import _append_groups, _codes, _FIELD, _FIELDS, _review


def _row(scope, updates=None):
    # 1/16 is exactly halfway between two tenths. Retain both publisher rounding choices.
    row = {"INDC": "1", "INDP": "6.3", "ASIC": "1", "ASIP": "6.2", "PCIC": "0", "PCIP": "0",
           "TWOC": "0", "TWOP": "0.0", "BLAC": "4", "BLAP": "25", "HISC": "6", "HISP": "37.5",
           "WHIC": "4", "WHIP": "25.0", "LEPC": "8", "LEPP": "50"}
    row.update(updates or {})
    header = [scope[0].upper() + "PET" + code for code in reversed(row)]
    return _append_groups(pa.table({_FIELD: [16]}), scope, header, [list(reversed(row.values()))])


@pytest.mark.parametrize("scope", ["campus", "district", "state"])
def test_groups_preserve_zero_ties_and_overlapping_language_population(scope):
    data = _row(scope)
    assert data["american_indian_membership_percent"][0].as_py() == Decimal("6.3")
    assert data["asian_membership_percent"][0].as_py() == Decimal("6.2")
    assert data["eb_students_el_membership_count"][0].as_py() == 8
    assert data["tapr_raw_pacific_islander_membership_percent"][0].as_py() == "0"
    assert data["tapr_raw_two_or_more_races_membership_percent"][0].as_py() == "0.0"
    assert data["tapr_status_pacific_islander_membership_count"][0].as_py() == "observed"


@pytest.mark.parametrize("mutation", [
    {"PCIC": "-1"}, {"PCIP": "*"}, {"LEPP": ""}, {"INDP": "6.4"}, {"WHIC": "3", "WHIP": "18.8"},
    {"LEPC": "17"}, {"ASIP": "6.25"}, {"BLAC": "04"},
])
def test_unreviewed_mask_or_inconsistent_published_pair_does_not_become_zero(mutation):
    with pytest.raises(ContractError):
        _row("campus", mutation)


def test_group_projection_preserves_scope_and_only_revises_two_downloads():
    registry = _review()
    assert set(registry) == {f"{scope}-{year}" for scope in ("campus", "district", "state")
                             for year in range(2013, 2026)} | {"region-2013", "region-2014"}
    assert {k for k, v in registry.items() if "replacement" in v} == {"campus-2024", "campus-2025"}
    assert {k for k, v in registry.items() if "master" in v} == {f"state-{year}" for year in range(2013, 2024)}
    assert not _FIELDS.keys() & _codes("region").keys()
    assert _codes("district")["eb_students_el_membership_count"] == "DPETLEPC"
    assert _codes("state")["two_or_more_races_membership_percent"] == "SPETTWOP"


def test_rollup_rejects_offsetting_district_differences_and_missing_zero_rows():
    from teadata.native_membership_groups import _check_rollup

    columns = ("PETALLC", "PETSPEC")
    expected = {"015910": (10, 2), "015911": (10, 4), "001902": (0, 0)}
    _check_rollup(expected, dict(reversed(expected.items())), columns)
    with pytest.raises(ContractError, match="015910 PETSPEC"):
        _check_rollup(expected, {**expected, "015910": (10, 3), "015911": (10, 3)}, columns)
    with pytest.raises(ContractError, match="rosters"):
        _check_rollup(expected, {"015910": (10, 2), "015911": (10, 4)}, columns)
