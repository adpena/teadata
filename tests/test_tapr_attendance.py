"""Historical TAPR attendance preserves literal observations and masking states."""

from decimal import Decimal, localcontext

import pytest

from teadata.manifest import ContractError
from teadata.tapr_attendance import _attendance_fields, _parse, _reviewed_request


def test_attendance_exact_rounding_and_distinct_nonobserved_states():
    assert _parse(("900.5", "1000.0", "90.1")) == ("observed", (Decimal("900.5"), Decimal("1000.0"), Decimal("90.1")))
    with localcontext(prec=3):
        assert _parse(("82927", "87343", "94.9"))[0] == "observed"
    assert _parse(("0", "900", "0")) == ("observed", (Decimal(0), Decimal(900), Decimal(0)))
    assert _parse(("-1", "-1", "-1")) == ("suppressed", (None, None, None))
    assert _parse(("", "", "")) == ("missing", (None, None, None))


@pytest.mark.parametrize("source", [
    ("900.5", "1000.0", "90.0"), ("500", "899", "55.6"), ("1000.1", "1000", "100"),
    ("-1", "900", "-1"), ("", "-1", ""), ("-2", "-2", "-2"), ("0", "9e2", "0"),
])
def test_unreviewed_attendance_tuple_is_rejected(source):
    with pytest.raises(ContractError):
        _parse(source)


@pytest.mark.parametrize(("edition", "scope", "key", "code"), [
    (2024, "state", None, "SA0AT23N"),
    (2025, "region", "region_number", "RA0AT24N"),
    (2024, "district", "district_number", "DA0AT23N"),
    (2024, "campus", "campus_number", "CA0AT23N"),
])
def test_attendance_fields_follow_the_measurement_period_and_original_geography(tmp_path, edition, scope, key, code):
    request = _reviewed_request(tmp_path, scope, edition=edition)
    fields = _attendance_fields(request, scope=scope)
    assert request.key_field == key
    assert fields[0]["field"] == "attendance_all_students_days_present"
    assert fields[0]["code"] == code
    assert len(fields) == len({field["code"] for field in fields}) == 42


def test_attendance_will_not_substitute_a_different_geography_or_edition(tmp_path):
    request = _reviewed_request(tmp_path, "region", edition=2025)
    with pytest.raises(ContractError, match="geography and report edition"):
        _attendance_fields(request, scope="district")
    with pytest.raises(ContractError, match="geography and report edition"):
        _reviewed_request(tmp_path, "state", edition=2026)
