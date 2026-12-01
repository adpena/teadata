"""Historical TAPR attendance preserves literal observations and masking states."""

from decimal import Decimal, localcontext

import pytest

from teadata.manifest import ContractError
from teadata.tapr_attendance import _parse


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
