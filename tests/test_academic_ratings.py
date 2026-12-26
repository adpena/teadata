"""Final TEA workbook review must preserve identity, scores, blanks and reporting reasons."""

from copy import deepcopy
from types import SimpleNamespace
from typing import cast

import pytest

from teadata import academic_ratings as ratings, verification
from teadata.release import DataRelease


def _sheets():
    ids = ("District Number", "District", "Campus Number", "Campus", "Region", "County")
    labels = (*ids, *map(str, range(7)), "Overall Rating", "Overall Score", "Support Label")
    district = ("001001", "Example", None, None, "01", "Example")
    campus = ("001001", "Example", "001001005", "Example", "01", "Example")
    old = [labels, (*district, *range(7), "B", 82, None), (*campus, *range(7), "F", 50, "CSI")]
    new = [labels, (*district, *range(7), "B", 83, None), (*campus, *range(7), "Not Rated", ".", None)]
    history = [(*ids, "2026 Overall Rating", "2026 Overall Score"), (*district, "B", 83),
               (*campus, "Not Rated: Minimum Size rules", ".")]
    expected = {"001001": {"Overall Score": [82, 83]},
                "001001005": {"Overall Rating": ["F", "Not Rated"], "Overall Score": [50, "."],
                              "Support Label": ["CSI", None]}}
    return old, new, history, expected, {3: ("001001005", "Not Rated: Minimum Size rules")}


def test_workbook_preserves_rating_reasons_and_cleared_cells():
    assert ratings._join_summaries(*_sheets()) == {
        "districts": 1, "campuses": 1, "minimum_size": 1, "not_rated": 1, "changed_fields": 4,
    }


@pytest.mark.parametrize("fault", [
    "header", "parent", "trimmed", "duplicate", "missing", "extra", "score", "reason", "blank", "witness", "zero",
])
def test_rejects_unreviewed_rows_or_tokens(fault):
    old, new, history, expected, checks = _sheets()
    if fault == "header":
        new[0] = (*new[0][:-1], "Other")
    elif fault in {"parent", "trimmed"}:
        for rows in (old, new, history):
            cid = "002001005" if fault == "parent" else "1001005"
            rows[-1] = (*rows[-1][:2], cid, *rows[-1][3:])
    elif fault == "duplicate":
        for rows in (old, new, history):
            rows.append(rows[1])
    elif fault == "missing":
        history.pop()
    elif fault == "extra":
        new.append(new[1])
    elif fault == "score":
        history[1] = (*history[1][:-1], 82)
    elif fault == "reason":
        history[2] = (*history[2][:-2], "Not Rated", ".")
    elif fault == "blank":
        new[2] = (*new[2][:-1], "")
    elif fault == "zero":
        new[2] = (*new[2][:-2], 0, None)
        history[2] = (*history[2][:-1], 0)
        expected["001001005"]["Overall Score"] = [50, 0]
    else:
        checks[8] = ("001001", "B")
    with pytest.raises(ValueError):
        ratings._join_summaries(old, new, history, expected, checks)


@pytest.fixture
def final_inputs():
    ref = ratings.reference_2026()
    final = ref["final_accountability"]
    book = ref["accountability"]
    transfer = ref["campus_transfers"]
    return {
        "accountability": {
            "status": "loaded", "requested_year": 2026, "resolved_year": 2026,
            "artifact": {"sha256": final["sha256"]},
            "metadata": {"version": "2026", "period": {"kind": "calendar_year", "year": 2026},
                         "field_year": 2026, "download_url": book["url"], "source_url": final["publication_url"],
                         "source_qualifiers": {"family": "accountability", "publisher_release_status": "final",
                                               "reference_id": "publication"},
                         "references": [
                             {"reference_id": "campus_enrollment_type", "url": final["type_url"],
                              "reviewed_sha256": final["type_sha256"],
                              "provenance_ids": [final["references"]["campus_enrollment_type"]]},
                             {"reference_id": "publication", "url": final["publication_url"],
                              "reviewed_sha256": final["publication_sha256"],
                              "provenance_ids": [final["references"]["publication"]]},
                             {"reference_id": "publisher_workbook", "url": book["url"],
                              "reviewed_sha256": final["sha256"],
                              "provenance_ids": [final["references"]["publisher_workbook"]]}]},
        },
        "campus_transfer_reports": {
            "status": "loaded", "requested_year": 2026, "resolved_year": 2026,
            "artifact": {"sha256": transfer["sha256"]},
            "metadata": {"version": "2026", "period": {"kind": "school_year", "start_year": 2025, "end_year": 2026},
                         "references": [{"reference_id": "masking", "provenance_ids": [transfer["references"]["masking"]]}]},
        },
    }


def test_final_publisher_cases_and_evidence_required(final_inputs, tmp_path):
    ref = verification._publisher_reference_for_release(final_inputs)
    active = ref["release_validation"]["case_ids"]
    actual = {}
    for case in ref["cases"]:
        if case["case_id"] not in active:
            continue
        for fact in case["facts"]:
            if fact["field"] == "overall_rating":
                assert fact["source"]["source_id"] == "accountability_2026"
                actual[case["entity"]["number"]] = (fact["source"]["cell"], fact["expected"]["value"])
    assert {"learn4life-enrollment-type-2026", "lake-granbury-enrollment-type-2026"} <= set(active)
    assert actual["108915"] == ("G6162", "C")
    assert actual["101912013"] == ("G4929", "Not Rated")
    assert actual["101912039"] == ("G4944", "A")
    assert actual["046802029"] == ("G1966", "Not Rated: Minimum Size rules")
    release = SimpleNamespace(catalog=SimpleNamespace(datasets=final_inputs), path=tmp_path / "release.json")
    with pytest.raises(verification.ReceiptError, match="retained provenance store"):
        verification._validate_publisher_cases(cast(DataRelease, release))


@pytest.mark.parametrize("fault", ["preliminary", "unknown", "status", "receipt", "duplicate", "url", "digest",
                                    "transfer", "requested", "period", "field_year"])
def test_release_cannot_mix_publisher_revisions(final_inputs, fault):
    data = final_inputs["accountability"]
    meta = data["metadata"]
    refs = meta["references"]
    if fault == "preliminary":
        data["artifact"]["sha256"] = ratings.reference_2026()["accountability"]["sha256"]
    elif fault == "unknown":
        data["artifact"]["sha256"] = "a" * 64
    elif fault == "status":
        meta["source_qualifiers"]["publisher_release_status"] = "preliminary"
    elif fault == "receipt":
        refs[-1]["provenance_ids"] = [ratings.reference_2026()["accountability"]["references"]["publisher_workbook"]]
    elif fault == "duplicate":
        refs.append(deepcopy(refs[0]))
    elif fault == "url":
        refs[0]["url"] = refs[1]["url"]
    elif fault == "digest":
        refs[-1]["reviewed_sha256"] = "b" * 64
    elif fault == "requested":
        data["requested_year"] = 2025
    elif fault == "period":
        meta["period"]["year"] = 2025
    elif fault == "field_year":
        meta["field_year"] = 2025
    else:
        del final_inputs["campus_transfer_reports"]
    with pytest.raises(verification.ReceiptError, match="2026 publisher"):
        verification._publisher_reference_for_release(final_inputs)


@pytest.mark.parametrize("duplicate", [True, False])
def test_preliminary_workbook_rejects_mixed_evidence(final_inputs, duplicate):
    original = ratings.reference_2026()["accountability"]
    data = final_inputs["accountability"]
    data["artifact"]["sha256"] = original["sha256"]
    metadata = data["metadata"]
    metadata["source_qualifiers"]["publisher_release_status"] = "preliminary"
    refs = [{"reference_id": name, "provenance_ids": [receipt]} for name, receipt in original["references"].items()]
    final_id = ratings.reference_2026()["final_accountability"]["references"]["publication"]
    if duplicate:
        refs.insert(0, {"reference_id": "publication", "provenance_ids": [final_id]})
    else:
        refs[0]["provenance_ids"].append(final_id)
    metadata["references"] = refs
    with pytest.raises(verification.ReceiptError, match="Accountability evidence"):
        verification._publisher_reference_for_release(final_inputs)


@pytest.mark.parametrize("reference", ["publication", "publisher_workbook", "campus_enrollment_type"])
@pytest.mark.parametrize("status", ["unreviewed", "not_found", "not_applicable"])
def test_rejects_unavailable_required_evidence(final_inputs, reference, status):
    refs = final_inputs["accountability"]["metadata"]["references"]
    next(r for r in refs if r["reference_id"] == reference)["status"] = status
    with pytest.raises(verification.ReceiptError, match=reference):
        verification._publisher_reference_for_release(final_inputs)
