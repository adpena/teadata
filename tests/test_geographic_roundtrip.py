"""Geographic identity and observed-zero fidelity across public export surfaces."""
from io import BytesIO, StringIO
import csv
import json

from openpyxl import load_workbook
import pyarrow as pa
import pytest
from sqlalchemy import Column, Integer, JSON, MetaData, String, Table, Text, create_engine, select

from teadata.dataset_metadata import DataPeriod
from teadata.export_provenance import ExportProvenance
from teadata.release import DataRelease
from test_catalog_projections import make_edition_fixture


@pytest.mark.parametrize(("scope", "key", "identifiers", "selected", "canonical"), [
    ("region", "region_number", ("01", "13", "02", "20"), 1, "01"),
    ("region", "region_number", ("01", "13", "02", "20"), "01", "01"),
    ("county", "county_fips", ("48227", "48453", "48003", "48005"), 48227, "48227"),
])
def test_geographic_id_text_and_observed_zero_survive_exports(tmp_path, scope, key, identifiers, selected, canonical):
    fixture = make_edition_fixture(
        tmp_path, families=("student",), normalized=True, unique_entity_key=True,
        identifiers=identifiers, scope=scope, identity_field=key,
        amount_period=DataPeriod("school_year", 2024, 2025).to_dict(),
    )
    release = DataRelease(fixture["root"], offline=True)
    series = release.series(scope + "_student", "amount", scope=scope, years=[2025], ids=[selected])
    assert series.ids == (canonical,)
    raw = series.to_arrow()
    assert pa.types.is_string(raw.schema.field(key).type)
    assert raw[key].to_pylist() == [canonical]
    assert raw["amount"].to_pylist() == [0]
    assert raw["amount_status"].to_pylist() == ["observed"]
    assert raw["VALUE"].to_pylist() == ["0"]

    frame = series.to_df()
    assert frame[key].tolist() == [canonical]
    assert frame["amount"].tolist() == [0]
    assert frame["amount_status"].tolist() == ["observed"]
    assert frame.attrs["teadata_provenance"] == series.provenance()

    text = BytesIO()
    series.to_csv(text)
    row, = csv.DictReader(StringIO(text.getvalue().decode()))
    assert (row[key], row["amount"], row["amount_status"], row["VALUE"]) == (canonical, "0", "observed", "0")

    xlsx = BytesIO()
    series.to_excel(xlsx)
    book = load_workbook(xlsx, data_only=True)
    try:
        table = book["Data"]
        columns = {c.value: c.column for c in table[1]}
        identifier = table.cell(2, columns[key])
        amount = table.cell(2, columns["amount"])
        assert identifier.value == canonical and identifier.data_type == "s"
        assert amount.value == 0 and amount.data_type == "n"
        assert table.cell(2, columns["amount_status"]).value == "observed"
        assert table.cell(2, columns["VALUE"]).value == "0"
    finally:
        book.close()

    # Replaying the recorded exact publisher filter cannot retype the key.
    source = series.provenance()["sources"][0]["provenance"]
    replay = ExportProvenance.from_dict(source).replay_table(release).to_arrow()
    assert replay[key].to_pylist() == [canonical] and replay["amount"].to_pylist() == [0]
    assert json.loads(raw.schema.metadata[b"teadata_provenance"]) == series.provenance()

    meta = MetaData()
    receipts = Table("imports", meta, Column("id", String(64), primary_key=True), Column("receipt", JSON))
    facts = Table("facts", meta, Column("import_id", String(64), nullable=False))
    for field in series.schema:
        facts.append_column(Column(field.name, Integer if pa.types.is_integer(field.type) else Text))
    engine = create_engine("sqlite://")
    try:
        meta.create_all(engine)
        with engine.begin() as connection:
            result = series.to_sql(connection, facts, receipts=receipts)
            assert not result.missing_entity_years
            assert connection.execute(select(facts.c[key], facts.c.amount, facts.c.amount_status, facts.c.VALUE)).one() == (
                canonical, 0, "observed", "0",
            )
            assert connection.exec_driver_sql(f"SELECT typeof({key}), typeof(amount), typeof(VALUE) FROM facts").one() == (
                "text", "integer", "text",
            )
            batch, = list(series.iter_sql_batches(connection, facts, receipts=receipts, import_id=result.import_id))
            assert batch[key].to_pylist() == [canonical]
            assert batch["amount"].to_pylist() == [0]
    finally:
        engine.dispose()


def test_county_id_namespace_confusion_is_not_a_short_fips(tmp_path):
    fixture = make_edition_fixture(
        tmp_path, families=("student",), normalized=True, unique_entity_key=True,
        identifiers=("48227", "48453", "48003", "48005"),
        scope="county", identity_field="county_fips",
        amount_period=DataPeriod("school_year", 2024, 2025).to_dict(),
    )
    release = DataRelease(fixture["root"], offline=True)
    # The three-digit TEA county code 227 is Travis, but Census 48227 is Howard.
    # Do not guess, prefix, or pad a county code into a different geography.
    for ambiguous in (227, "227", "00227", "0227", " 48453", "48453.0", 48453.0, True):
        with pytest.raises(ValueError):
            release.series("county_student", "amount", scope="county", years=[2025], ids=[ambiguous])
    howard = release.series("county_student", "amount", scope="county", years=[2025], ids=["48227"])
    travis = release.series("county_student", "amount", scope="county", years=[2025], ids=["48453"])
    assert howard.to_arrow()["county_fips"].to_pylist() == ["48227"]
    assert travis.to_arrow()["county_fips"].to_pylist() == ["48453"]


def test_seeded_geographic_id_normalization_and_rejection():
    import random
    import re
    from decimal import Decimal

    import numpy as np
    import pandas as pd

    from teadata.source_series import _geographic_series_ids

    rng = random.Random(20261231)
    # Enumerate all valid namespaces independently of the implementation.
    county_ids = {str(48000 + n) for n in range(1, 508, 2)}
    region_ids = {f"{n:02d}" for n in range(1, 21)}
    for scope, valid in (("county", county_ids), ("region", region_ids)):
        for token in sorted(valid):
            reps = [token, int(token), np.int64(int(token)), np.uint64(int(token)), np.str_(token)]
            if scope == "region":
                reps.append(str(int(token)))
            for value in reps:
                actual = _geographic_series_ids([value], scope)
                assert actual == (token,), (scope, value)
                assert type(actual[0]) is str
            with pytest.raises(ValueError, match="same geographic ID"):
                _geographic_series_ids([token, int(token)], scope)
        for value in [None, True, False, np.bool_(True), np.timedelta64(13, "ns"), np.datetime64("2025-01-01"), pd.NA, float("nan"), 1.0, Decimal("1"), b"01", {"id": "01"}, ["01"]]:
            with pytest.raises(ValueError):
                _geographic_series_ids([value], scope)
        # Generate both random inputs and near-valid single-character mutations.
        alphabet = '0123456789\'"\\,;.:-+ =@\t\n\r\x00\x1bαé０１١٢\u200b\u2028\ufeff'
        candidates = [''.join(rng.choices(alphabet, k=rng.randrange(0, 12))) for _ in range(6000)]
        for token in sorted(valid):
            for char in alphabet[10:]:
                pos = rng.randrange(len(token)+1)
                candidates.append(token[:pos] + char + token[pos:])
        candidates.extend(str(rng.randrange(0, 100000)) for _ in range(3000))
        for token in candidates:
            if scope == "county":
                expect = token if token in valid else None
            else:
                expect = f"{int(token):02d}" if re.fullmatch("[0-9]{1,2}", token) and 1 <= int(token) <= 20 else None
            try:
                result = _geographic_series_ids([token], scope)
            except ValueError:
                assert expect is None, (scope, repr(token))
            else:
                assert expect is not None and result == (expect,), (scope, repr(token), result)


def test_exact_text_escaping_and_excel_fail_closed(tmp_path):
    from dataclasses import dataclass

    from teadata.source_views import write_excel, write_csv

    @dataclass
    class Provenance:
        def to_dict(self):
            return {"test": "text transport, not source qualification"}

        def _append_sheet(self, workbook, *, rows=None):
            sheet = workbook.create_sheet("Provenance")
            sheet.append(["Rows", rows])

    class Table:
        def __init__(self, labels):
            self.schema = pa.schema([("region_number", pa.string()), ("label", pa.string()), ("count", pa.int64())])
            self.labels = labels
            self.headers = (tuple(self.schema.names),)
            self.rows_hint = len(labels)
            self.restore_original_headers = False

        def batches(self):
            yield pa.RecordBatch.from_arrays([
                pa.array(["01"] * len(self.labels)), pa.array(self.labels), pa.array([0] * len(self.labels)),
            ], schema=self.schema)

        def provenance(self):
            return Provenance()

    import random
    rng = random.Random(40137)
    safe_chars = list("Abc 0123'\"\\,;&<>[]{}-=+@!\t\n") + ["é", "ñ", "—", "中", "🐈"]
    safe = ["O'Brien, \"East\" & West", "A\\B", "=1+1", "+42", "@campus", "-2", "<school>", "Café — 中 🐈"]
    safe.extend(''.join(rng.choice(safe_chars) for _ in range(rng.randrange(1, 48))) for _ in range(150))
    # Excel intentionally rejects control characters and literal escape tokens
    # it cannot preserve. CSV preserves the source text, including these.
    unsafe = ["a\x00b", "a\x01b", "a\x0bb", "a\rb", "_x0041_", "ab_x000D_cd", "x"*32768]
    incoming = Table(safe+unsafe)
    csv_path = tmp_path / "raw.csv"
    write_csv(incoming, csv_path)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["label"] for row in rows] == safe+unsafe
    assert {row["region_number"] for row in rows} == {"01"}
    assert {row["count"] for row in rows} == {"0"}

    excel_path = tmp_path / "safe.xlsx"
    write_excel(Table(safe), excel_path)
    wb = load_workbook(excel_path, data_only=False)
    try:
        cells = list(wb["Data"].iter_rows(min_row=2))
        assert [row[1].value for row in cells] == safe
        assert all(row[0].value == "01" and row[0].data_type == "s" for row in cells)
        assert all(row[1].data_type == "s" and row[2].value == 0 and row[2].data_type == "n" for row in cells)
    finally:
        wb.close()
    for idx, label in enumerate(unsafe):
        path = tmp_path / f"unsafe-{idx}.xlsx"
        with pytest.raises(ValueError, match="Use CSV"):
            write_excel(Table([label]), path)
        assert not path.exists()
