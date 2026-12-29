"""Publisher controls for one offline profile comparison."""

from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pytest

from teadata.campus_enrollment import (
    ABSENT,
    DATASET,
    RAW,
    STATUS,
    TOTAL,
    Cell,
    Comparison,
    Grades,
    Hold,
    Projection,
    Review,
    Window,
    _identity,
    _verify_counts,
    change,
)
from teadata.manifest import ContractError
from teadata.values import ValuePolicy


def observed(n, record=1):
    return Cell(n, str(n), "observed", record)


def subject(a, b, flags=Hold.CLEAR):
    return Projection(
        "f" * 64,
        "b" * 64,
        Window(2015, 2025),
        {"072801101": Comparison(a, b, flags)},
        "{}",
    )


def review(n):
    return Review(
        "f" * 64,
        "b" * 64,
        Window(2015, 2025),
        "072801101",
        n,
        True,
        Grades.CHANGED,
        "e" * 64,
        "Reported grades changed from 6–12 to 9–12.",
    )


def test_october_change_requires_review_and_keeps_references():
    p = subject(observed(177, 6260), observed(176, 6548))
    assert p.lookup(72801101) == p.lookup("'072801101")
    assert p.evaluate(72801101).hold & Hold.NO_REVIEW
    unvalidated: Any = SimpleNamespace(
        campus="072801101",
        tapr_end=176,
        directory_clear="false",
        grades="unresolved",
        manifest=p.manifest,
        build=p.build,
        window=p.window,
    )
    with pytest.raises(ContractError, match="validated"):
        p.evaluate(72801101, unvalidated)
    checked = p.evaluate(72801101, review(176))
    assert checked.percent == Decimal("-0.6") and not checked.hold
    assert checked.counts.start.record == 6260 and checked.counts.end.record == 6548
    assert checked.review and "9–12" in checked.review.grade_note
    for mismatch in (
        dict(manifest="a" * 64),
        dict(build="a" * 64),
        dict(window=Window(2016, 2026)),
        dict(campus="072801102"),
    ):
        with pytest.raises(ContractError):
            p.evaluate(72801101, replace(review(176), **mismatch))
    for bad in (dict(grade_note=""), dict(directory_clear=1), dict(evidence_sha256="")):
        with pytest.raises(ContractError):
            replace(review(176), **bad)
    for key in (True, 0, "000000000", "0123456789", "tefa:001902101", "00190x101"):
        with pytest.raises(ValueError):
            p.lookup(key)


MASK = Cell(None, "-9999999", "suppressed", 2)


@pytest.mark.parametrize(
    "first,last,control,hold",
    [
        (observed(0), observed(12), 12, Hold.ZERO_START),
        (ABSENT, observed(0), 0, Hold.ABSENT_START),
        (observed(20), ABSENT, 17, Hold.ABSENT_END),
        (MASK, observed(15), 15, Hold.SUPPRESSED_START),
        (observed(8), MASK, 1, Hold.SUPPRESSED_END),
        (observed(212), observed(142), 102, Hold.OTHER_END_TOTAL),
        (observed(17), observed(17), None, Hold.NO_TAPR_CONTROL),
    ],
)
def test_withheld(first, last, control, hold):
    result = subject(first, last).evaluate(72801101, review(control))
    assert result.percent is None and result.hold == hold


def test_continuity_and_grade_holds_are_cumulative():
    p = subject(observed(3), observed(0), Hold.ROSTER_GAP)
    assert p.evaluate(72801101, review(0)).hold == Hold.ROSTER_GAP
    uncertain = replace(
        review(0), directory_clear=False, grades=Grades.UNRESOLVED, grade_note=""
    )
    result = p.evaluate(72801101, uncertain)
    assert result.hold == Hold.DIRECTORY | Hold.GRADES | Hold.ROSTER_GAP
    assert result.percent is None
    assert subject(observed(3), observed(0)).evaluate(
        72801101, review(0)
    ).percent == Decimal("-100.0")
    assert change(80, 81) == Decimal("1.2")
    assert change(80, 79) == Decimal("-1.2")


def test_mask_policy_is_edition_specific():
    policy = ValuePolicy.from_dict(
        {
            "policy_id": "test",
            "tokens": {
                "<10": {"reason": "publisher_ferpa_suppression", "status": "suppressed"}
            },
        }
    )

    def check(raw="<10", count=None, status="suppressed"):
        table = pa.table(
            {
                "present": [True, True, False],
                RAW: ["2", raw, None],
                TOTAL: [2, count, None],
                STATUS: ["observed", status, None],
            }
        )
        _verify_counts(table, "", policy)

    check()
    for bad in (
        dict(raw="-9999999"),
        dict(count=0),
        dict(status="observed"),
        dict(raw="0"),
    ):
        with pytest.raises(ContractError):
            check(**bad)


def test_annual_roster():
    selector = {
        "sources": [
            {
                "school_year": y,
                "provenance": {
                    "edition": {
                        "dataset": DATASET,
                        "edition": str(y),
                        "grain": "one per campus",
                        "revision_sha256": "a" * 64,
                        "table": "campus",
                        "scope": "campus",
                    }
                },
            }
            for y in range(2023, 2026)
        ]
    }

    def run(**middle):
        def table(key):
            record = dict(
                school_year=f"{int(key.edition) - 1}-{key.edition}",
                campus_number="015910101",
                district_number="015910",
                campus_name="A",
                district_name="D",
                county_number="015",
            )
            if key.edition == "2024":
                record.update(middle)
            data = pa.Table.from_pylist(
                [record] * (2 if record.pop("duplicate", False) else 1)
            )
            return SimpleNamespace(
                select=lambda *_: SimpleNamespace(
                    to_arrow=lambda: data,
                    provenance=lambda: SimpleNamespace(to_dict=lambda: {}),
                )
            )

        release: Any = SimpleNamespace(table=table)
        return Hold(_identity(release, selector, Window(2023, 2025))[0]["015910101"])

    assert run() == Hold.CLEAR
    assert run(campus_number="015910102") == Hold.ROSTER_GAP
    assert run(campus_name="B") == Hold.CAMPUS_LABEL_CHANGED
    assert run(county_number="016") == Hold.COUNTY_CHANGED
    for bad in (
        dict(duplicate=True),
        dict(school_year="2024-2025"),
        dict(district_number="015911"),
    ):
        with pytest.raises(ContractError):
            run(**bad)
