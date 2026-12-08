from dataclasses import replace

import pytest

from teadata import native_tapr_membership_history as membership
from teadata.manifest import ContractError


def test_campus_membership_normalizes_identity_without_changing_the_publisher_cell(tmp_path, monkeypatch):
    source = membership._campus_history()[0]
    fields = {
        "total_membership_count": ("CPETALLC", 2, "count"),
        "economically_disadvantaged_membership_count": ("CPETECOC", 3, "count"),
        "economically_disadvantaged_membership_percent": ("CPETECOP", 4, "percent"),
    }
    source = replace(source, selection=replace(source.selection, row_count=2), fields=fields)
    bulk = tmp_path / source.raw_sha256
    monkeypatch.setattr(membership, "_input", lambda *_: bulk)
    header = "CAMPUS,CPETALLC,CPETECOC,CPETECOP\n"
    bulk.write_text(header + "'015905001,100,23,23.0\n234903001,0,0,0\n")

    labels, data = membership._campus_rows(None, source)

    assert labels == header.strip().split(",")
    assert data["campus_number"].to_pylist() == ["015905001", "234903001"]
    assert data["tapr_raw_campus_number"].to_pylist() == ["'015905001", "234903001"]
    assert data["tapr_raw_economically_disadvantaged_membership_percent"].to_pylist() == ["23.0", "0"]
    assert data["tapr_status_total_membership_count"].to_pylist() == ["observed", "observed"]

    bulk.write_text(header + "'015905001,100,23,23.0\n015905001,0,0,0\n")
    with pytest.raises(ContractError, match="one valid publisher campus identifier per row"):
        membership._campus_rows(None, source)


def test_historical_pdf_witness_requires_the_reviewed_year_and_campus():
    source = membership._campus_history()[0]
    report = (
        "Campus Name: HIGHLAND PARK EL 2014-15 Campus Profile\n"
        "Campus Number: 227901119\n"
        "Student Information\n"
        "Total Students: 638   100.0%\n"
        "Economically Disadvantaged   37   5.8%\n"
    )
    assert membership._historical_campus_report_cells(report, source, pdf_extraction=True) == {
        "CPETALLC": "638", "CPETECOC": "37", "CPETECOP": "5.8",
    }
    for wrong in (report.replace("2014-15", "2015-16"), report.replace("227901119", "227901118")):
        with pytest.raises(ContractError, match="campus and measurement year"):
            membership._historical_campus_report_cells(wrong, source, pdf_extraction=True)
