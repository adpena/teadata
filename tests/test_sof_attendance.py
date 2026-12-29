"""SOF attendance uses the original numeric decimal tokens and explicit units."""

from decimal import Decimal
from datetime import datetime, timezone
from hashlib import sha256
import json

import pyarrow as pa
import pytest

from teadata.dataset_metadata import MetricDefinition
from teadata.manifest import ContractError
from teadata.sof_attendance import exact_decimal


@pytest.mark.parametrize("raw", ["543.68900000000008", "-0.000000000000001", "0", "1.2300", "1e-15"])
def test_original_sof_decimal_roundtrips_without_float(raw):
    value = exact_decimal(raw, precision=21, scale=15)
    assert value == Decimal(raw)
    projected = pa.array([value], type=pa.decimal128(21, 15))
    assert projected[0].as_py() == value
    assert -value.as_tuple().exponent == -Decimal(raw).as_tuple().exponent


@pytest.mark.parametrize("raw", ["0.0000000000000001", "1000000", "NaN", "inf", "-", "", "1,000"])
def test_sof_unreviewed_numeric_token_or_overflow_fails(raw):
    with pytest.raises(ContractError):
        exact_decimal(raw, precision=21, scale=15)


def test_sof_missing_is_distinct_from_observed_zero_and_headcounts():
    assert exact_decimal(None, precision=23, scale=17) is None
    assert exact_decimal("0", precision=23, scale=17) == Decimal(0)
    metadata = MetricDefinition.from_dict({"field": "inputs_lpe_ada_tot_refined", "unit": "attendance_equivalent"})
    assert metadata.unit == "attendance_equivalent"


def test_sof_generated_source_contract_has_closed_dictionary_and_reference_bindings(tmp_path, monkeypatch):
    from openpyxl import Workbook

    from teadata import sof_attendance as source_module
    from teadata.dataset_metadata import DatasetMetadata, ResolvedDataset
    from teadata.manifest import BuildRecorder
    from teadata.provenance import ProvenanceStore
    from teadata.teadata_config import load_config_bytes

    store = ProvenanceStore(tmp_path / "provenance")
    grid = source_module.definition()
    raw = tmp_path / "source.xlsx"
    raw.write_bytes(b"synthetic workbook source; source semantic qualification is separate")
    grid["workbook_sha256"] = sha256(raw.read_bytes()).hexdigest()
    descriptor = ResolvedDataset("fixture", "reference", 2026, 2026, "", DatasetMetadata(version="47422"))
    receipt = store.record_acquisition(raw, descriptor, downloaded_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                                       requested_url="https://example.org/source.xlsx")
    grid["workbook_receipt"] = receipt
    index = tmp_path / "index.html"
    index.write_text("synthetic source publication index")
    grid["index_receipt"] = store.record_acquisition(index, descriptor,
        downloaded_at=datetime(2026, 1, 1, tzinfo=timezone.utc), requested_url="https://example.org/index.html")
    dictionary = tmp_path / "dictionary.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Variable Listing"
    for code, description in grid["definitions"].items():
        sheet.append((code, "inputs", "Num", description))
    workbook.save(dictionary)
    workbook.close()
    grid["dictionary_sha256"] = sha256(dictionary.read_bytes()).hexdigest()
    origin = tmp_path / "origin.json"
    origin.write_text(json.dumps({"url": "https://example.org/dictionary.xlsx",
        "sha256": grid["dictionary_sha256"], "size_bytes": dictionary.stat().st_size}) + "\n")
    grid["dictionary_origin_sha256"] = sha256(origin.read_bytes()).hexdigest()
    monkeypatch.setattr(source_module, "definition", lambda: grid)
    stage = tmp_path / "stage"
    stage.mkdir()
    raw_config, acquisition = source_module._configuration(store, stage, dictionary, origin)
    path = stage / "source-config.input"
    path.write_bytes(raw_config)
    config = load_config_bytes(raw_config, path=path)
    selected = config.resolve_dataset(source_module.DATASET, 2026, exact=True, reader_profile="source")
    contract = config.column_contract(source_module.DATASET, 2026, reader_profile="source")
    assert contract is not None and BuildRecorder(config, store).processor_sha256
    closure = store.verify_record_closure([acquisition])
    references = {item.reference_id: item for item in selected.metadata.references}
    dictionary_record = closure[references["dictionary"].provenance_ids[0]]
    assert dictionary_record["method"] == "local_observation" and dictionary_record["downloaded_at"] is None
    assert dictionary_record["requested_url"] is None and dictionary_record["resolved_url"] is None
    assert dictionary_record["source_metadata"]["source_url"] == "https://example.org/dictionary.xlsx"
    assert dictionary_record["parameters"]["origin_observation_receipt"] in closure
    assert references["dictionary_origin"].reviewed_sha256 == grid["dictionary_origin_sha256"]


def _line_one_sheet(sheet, records):
    field = sheet + "_ada_tot_refined"
    numbers, runs, values = zip(*records, strict=True)
    return pa.table({
        "district_number": numbers, "sof_run_id": runs,
        field: pa.array(values, type=pa.decimal128(24, 15)),
        "financial_raw_" + field: [str(v) if v is not None else None for v in values],
        "financial_column_" + field: [7] * len(records),
        "financial_source_row": list(range(2, len(records) + 2)),
    })


@pytest.mark.parametrize("year,run,lpe,dpe,second,residuals", [
    (2026, "47660", "4975024.377000000105458", "4977513.953000000102693", "NF", ("302.742", "302.630")),
    (2027, "47665", "4902349.344000000115340", "4902349.344000000115340", "DPE", ("0.000", "0.000")),
])
def test_same_run_line_one_controls(year, run, lpe, dpe, second, residuals):
    from decimal import localcontext

    from teadata.sof_attendance import SOFAttendanceRevision, _line_one_check, definition

    revision = SOFAttendanceRevision.latest(year)
    grid = definition(revision)
    assert revision.value == grid["edition"] == grid["publication_run_id"] == run
    assert grid["year"] == year and grid["max_columns"] == 271
    assert grid["definitions"] == {"ADA_TOT_REFINED": "Refined Average Daily Attendance (ADA)"}
    # Synthetic subtotals. Both sub-mill fractions would disappear if rounded row by row.
    tables = {}
    for sheet, total in (("inputs_lpe", lpe), ("inputs_dpe", dpe)):
        part = Decimal("0.0004")
        values = [None, Decimal(0), part, part, Decimal(total) - 2 * part]
        tables[sheet] = _line_one_sheet(sheet, [(f"{i:06d}", run, value) for i, value in enumerate(values)])
    with localcontext() as ctx:
        ctx.prec = 4
        result = _line_one_check(revision, tables)
    if year == 2026:
        assert result["status"] == "HOLD_SOF_RECONCILIATION"
    else:
        assert "status" not in result
    control = result["line_1_reconciliation"]
    if year == 2026:
        assert control["single_recipient_matches"] == []
    else:
        assert "single_recipient_matches" not in control
    assert control["matches_at_display_precision"] is (year == 2027)
    assert control["run"] == run and control["school_year_ending"] == year
    for sheet, basis, total, difference in zip(("inputs_lpe", "inputs_dpe"), ("LPE", second),
                                                (lpe, dpe), residuals, strict=True):
        row = control["comparison"][sheet]
        assert row["missing"] == row["zero"] == 1
        assert row["statewide_basis"] == basis and row["recipient_sum"] == total
        assert row["difference_at_display_precision"] == difference


def test_latest_direct_statewide_is_separate_from_recipient_replay(tmp_path, monkeypatch):
    from teadata import sof_attendance as sof

    tx = sof.latest_statewide_line_one(2026)
    assert (tx.run, tx.stage, tx.second_basis, tx.lpe_raw, tx.second_raw) == (
        "47680", "Near Final", "NF", "4,974,721.635", "4,977,211.323")
    assert "run=47680&" in tx.source and tx.school_year_ending == 2026
    assert tx.last_update == "DEC 17, 2026"
    future = sof.latest_statewide_line_one(2027)
    assert (future.run, future.stage, future.second_basis, future.lpe_raw, future.second_raw) == (
        "47665", "Preliminary", "DPE", "4,902,349.344", "4,902,349.344")
    with pytest.raises(ValueError, match="school year ending 2025"):
        sof.latest_statewide_line_one(2025)
    monkeypatch.setattr(sof, "files", lambda _: tmp_path)
    with pytest.raises(FileNotFoundError):
        sof.latest_statewide_line_one(2026)
    folder = tmp_path / "reference_cases"
    folder.mkdir()
    (folder / "sof-statewide-47680.json").write_text("{}")
    with pytest.raises(ContractError, match="47680"):
        sof.latest_statewide_line_one(2026)


def test_residual_requires_both_columns_and_never_clears_hold(monkeypatch):
    from teadata import sof_attendance as sof

    monkeypatch.setattr(sof, "latest_statewide_line_one", lambda _: pytest.fail("replay used a moving selector"))
    # Omitting either small row would round to the printed LPE. Subtracting
    # separately rounded rows would instead miss both possible explanations.
    a, b, c = "015910", "015911", "220814"
    lpe = [(a, "1", Decimal("0.0004")), (b, "2", Decimal("0.0004")), (c, "3", Decimal("4974721.635"))]
    dpe = [(c, "3", Decimal("4977211.323")), (b, "2", None), (a, "1", Decimal(0))]

    def check(rows):
        result = sof._line_one_check(sof.SOFAttendanceRevision.FY2026_NEAR_FINAL_47660, {
            "inputs_lpe": _line_one_sheet("inputs_lpe", lpe), "inputs_dpe": _line_one_sheet("inputs_dpe", rows),
        })
        assert result["status"] == "HOLD_SOF_RECONCILIATION"
        comparison = result["line_1_reconciliation"]
        assert comparison["run"] == "47660"
        return comparison["single_recipient_matches"]

    assert check(dpe) == [{"district_number": a, "row_run": "1", "inputs_lpe": {"cell": "G2", "raw": "0.0004"},
                           "inputs_dpe": {"cell": "G4", "raw": "0"}}]
    dpe[1] = (b, "2", Decimal(0))
    assert [row["district_number"] for row in check(dpe)] == [a, b]
    for invalid in ((b, "1", None), (a, "1", None), ("015912", "2", None)):
        with pytest.raises(ContractError, match="district numbers and row runs"):
            check([dpe[0], invalid, dpe[2]])


def test_sof_candidate_rejects_different_report_even_with_identical_totals():
    from teadata.native_statewide_refined_ada import statewide_line_one_tokens
    from teadata.sof_attendance import SOFAttendanceRevision, definition

    report = definition(SOFAttendanceRevision.latest(2026))["statewide_line_1"]
    for change in ({"source": report["source"].replace("47660", "47680")}, {"run": "47680"},
                   {"heading": [line.replace("generic: NF", "generic: DPE") for line in report["heading"]]},
                   {"heading": [line.replace("2025 - 2026", "2026 - 2027") for line in report["heading"]]}):
        with pytest.raises(ContractError, match="statewide SOF"):
            statewide_line_one_tokens({**report, **change}, run="47660", year=2026, update="DEC 08, 2026",
                                      status="Near Final", second="NF")


def test_sof_refresh_explicit_selection_and_hold_exit(tmp_path, monkeypatch):
    from teadata import sof_attendance as sof
    from teadata.scripts.refresh_attendance import main

    selected = []

    def prepare(*args, revision, **kwargs):
        selected.append(revision.value)
        return {"status": "HOLD_SOF_RECONCILIATION" if revision.value == "47660" else "PREPARED_SOF_ATTENDANCE"}

    monkeypatch.setattr(sof, "materialize_sof_attendance", prepare)
    args = ["--store", str(tmp_path), "--output", str(tmp_path / "out"),
            "--dictionary", "dict.xlsx", "--dictionary-origin", "origin.json"]
    for options in ([], ["--sof-revision", "47422-december-2026"], ["--sof-revision", "47562"],
                    ["--sof-latest-year", "2027"]):
        assert main(["sof", *args, *options]) == 0
    assert main(["sof", *args, "--sof-latest-year", "2026"]) == 1
    for family, options in (("sof", ["--sof-revision", "47562"]), ("chronic", []), ("sof", ["--sof-latest-year", "2024"])):
        with pytest.raises(SystemExit) as error:
            main([family, *args, "--sof-latest-year", "2026", *options])
        assert error.value.code == 2
    assert selected == ["47422", "47422-december-2026", "47562", "47665", "47660"]
    assert sof.definition()["edition"] == "47422"
    assert sof._line_one_check(sof.SOFAttendanceRevision.FY2027_PRELIMINARY, {}) == {}
