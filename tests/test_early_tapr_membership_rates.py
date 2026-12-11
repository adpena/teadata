from decimal import Decimal

import pyarrow as pa
import pytest

from teadata.manifest import ContractError
from teadata.native_early_tapr_membership import _append_publisher_rate, _special_program_control
from teadata.native_tapr_membership_history import _SPECIAL_PERCENT


def test_published_student_rate_excludes_neighbor_and_teacher_values():
    heading = "2012-13 District Profile"
    page = f"""{heading} District Number: 227901
Program Information      Count Percent  Count Percent
Student Enrollment by Program:
   Special Education    8,597  10.0%  431,041 8.5%
Teachers by Program (population served):
   Special Education    900  12.0%"""
    assert _special_program_control(page, heading, "district") == (8597, Decimal("10.0"))
    for invalid in (page.replace("227901", "227902"), page.replace("Teachers by Program", ""),
                    page.replace("8,597", "*"), f"{page}\f{page}"):
        with pytest.raises(ContractError):
            _special_program_control(invalid, heading, "district")


def test_early_special_percent_follows_original_record_and_preserves_exact_tokens():
    table = pa.table({"tapr_source_record": [3, 2]})
    header = [str(i) for i in range(95)] + ["DPETSPEP"]
    rows = [header[:-1] + [literal] for literal in ("10", "0.0")]
    actual = _append_publisher_rate(table, header, rows, "DPETSPEP", _SPECIAL_PERCENT)
    assert actual[_SPECIAL_PERCENT].to_pylist() == [Decimal("0.0"), Decimal("10.0")]
    assert actual[f"tapr_raw_{_SPECIAL_PERCENT}"].to_pylist() == ["0.0", "10"]
    with pytest.raises(ContractError, match="column"):
        _append_publisher_rate(table, header[1:], rows, "DPETSPEP", _SPECIAL_PERCENT)
    for token in ("", "*", "-", "100.1", "10.01"):
        rows[0][-1] = token
        with pytest.raises(ContractError, match="numeric"):
            _append_publisher_rate(table, header, rows, "DPETSPEP", _SPECIAL_PERCENT)


def test_special_education_header_needs_the_correct_retained_dictionary(tmp_path):
    from unittest.mock import Mock

    from teadata.dataset_metadata import EditionKey, ReferenceDocument

    from teadata.native_early_tapr_membership import _rate_header

    key = EditionKey("campus_tapr_student_membership", "2014", "a" * 64, "campus", "student_membership", "campus")
    ref = ReferenceDocument("student_dictionary", "data_dictionary", provenance_ids=("p",), reviewed_sha256="d", url="source")
    record = {"artifact": {"sha256": "d"}, "resolved_year": 2014, "requested_url": "source"}
    source = tmp_path / "dictionary.html"
    store = Mock(read_record=lambda _: record, verify_artifact=lambda _: source)
    description = "Campus 2014 Student: Special Ed Percent"
    source.write_text(f"<tr><td>CPETSPEP</td><td>Numeric</td><td>8</td><td>{description}</td></tr>")
    binding = _rate_header(key, _SPECIAL_PERCENT, (ref,), store)
    assert (binding["dictionary_status"], binding["label"], binding["publisher_type"]) == (
        "documented", description, "Numeric",
    )
    with pytest.raises(ContractError, match="dictionary"):
        _rate_header(key, _SPECIAL_PERCENT, (), store)
    source.write_text(source.read_text().replace("2014", "2013"))
    with pytest.raises(ContractError, match="dictionary"):
        _rate_header(key, _SPECIAL_PERCENT, (ref,), store)
