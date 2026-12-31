"""SQL transactions, publisher-grain rows and pinned materialization receipts."""

from hashlib import sha256
import os
from pathlib import Path
import runpy
import sqlite3

import pyarrow as pa
import pytest
from sqlalchemy import Column, Integer, JSON, MetaData, String, Table, Text, create_engine, func, select
from sqlalchemy.exc import IntegrityError

from teadata.manifest import ContractError, canonical_json
from teadata.persistence import SeriesCoverageError
from teadata.release import DataRelease
from test_source_series import releases, use_children


def test_sql_projection_preserves_support_and_transactional_coverage(tmp_path, monkeypatch):
    children = releases(tmp_path)
    parent = children[2023]
    use_children(parent, children, monkeypatch)
    series = parent.series("campus_student", "amount", scope="campus", years=[23, 24], ids=[2, 4])
    metadata = MetaData()
    receipts = Table("imports", metadata, Column("id", String(64), primary_key=True), Column("receipt", JSON))
    facts = Table("facts", metadata, Column("import_id", String(64), nullable=False))
    for field in series.schema:
        datatype = Integer if pa.types.is_integer(field.type) else Text
        facts.append_column(Column("publisher_token" if field.name == "VALUE" else field.name, datatype, key=field.name))
    legacy = getattr(sqlite3, "LEGACY_TRANSACTION_CONTROL", None)
    engine = create_engine("sqlite://", connect_args={"autocommit": legacy} if legacy is not None else {})
    metadata.create_all(engine)

    opaque = series.query("amount is None")
    with engine.begin() as connection:
        with pytest.raises(ContractError, match="recorded with record=True"):
            opaque.to_sql(connection, facts, receipts=receipts)
        with pytest.raises(ContractError, match="recorded with record=True"):
            list(opaque.iter_sql_batches(connection, facts, receipts=receipts, import_id="0" * 64))
        assert connection.scalar(select(func.count()).select_from(receipts)) == 0

    with engine.connect() as connection:
        with pytest.raises(ValueError, match="active SQLAlchemy transaction"):
            series.to_sql(connection, facts, receipts=receipts)
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection, connection.begin():
        with pytest.raises(ValueError, match="autocommit disabled"):
            series.to_sql(connection, facts, receipts=receipts)
    with engine.begin() as connection, connection.begin_nested():
        with pytest.raises(ValueError, match="top-level transaction"):
            series.to_sql(connection, facts, receipts=receipts)
    with engine.begin() as connection:
        result = series.to_sql(connection, facts, receipts=receipts)
    assert result.rows_by_year == {2023: 2, 2024: 2}
    assert not result.missing_entity_years
    missing = parent.series("campus_student", "amount", scope="campus", years=[23, 24], ids=[4, 999])
    with pytest.raises(SeriesCoverageError) as error, engine.begin() as connection:
        missing.to_sql(connection, facts, receipts=receipts)
    assert error.value.result.missing_entity_years == ((2023, "000000999"), (2024, "000000999"))
    with pytest.raises(IntegrityError), engine.begin() as connection:
        series.to_sql(connection, facts, receipts=receipts)
    with engine.connect() as connection:
        document = connection.execute(select(receipts.c.receipt)).scalar_one()
        assert document.pop("materialization") == {
            "import_id": result.import_id, "rows_by_year": {"2023": 2, "2024": 2}, "missing_entity_years": [],
        }
        assert sha256(canonical_json(document).encode()).hexdigest() == result.import_id
        assert document["selection"] == series.provenance()
        assert document["release"]["manifest_sha256"] == parent.manifest_sha256
        assert document["destination"]["schema"] == "main"
        assert document["destination"]["columns"]["VALUE"] == "publisher_token"
        assert str(parent.path) not in canonical_json(document)
        rows = connection.execute(select(facts.c.amount, facts.c.VALUE, facts.c.amount_status)
                                  .order_by(facts.c.measurement_school_year, facts.c.campus_number)).all()
        assert rows == [(None, "-999", "suppressed"), (6, "6", "observed"),
                        (None, "-999", "suppressed"), (7, "7", "observed")]
    with engine.begin() as connection:
        partial = missing.to_sql(connection, facts, receipts=receipts, require_complete=False)
        stored = connection.execute(select(receipts.c.receipt).where(receipts.c.id == partial.import_id)).scalar_one()
        assert stored["materialization"]["missing_entity_years"] == [[2023, "000000999"], [2024, "000000999"]]
        assert connection.scalar(select(func.count()).select_from(facts)) == 6
    with engine.connect() as connection:
        connection.exec_driver_sql("CREATE TEMP TABLE facts AS SELECT * FROM main.facts WHERE 0")
        connection.exec_driver_sql("CREATE TEMP TABLE imports AS SELECT * FROM main.imports WHERE 0")
        batches = list(series.iter_sql_batches(connection, facts, receipts=receipts, import_id=result.import_id,
                                               years=["2023-24"]))
        batch, = batches
        assert batch.schema == series.schema
        assert sorted(zip(batch["amount"].to_pylist(), batch["VALUE"].to_pylist(),
                          batch["amount_status"].to_pylist(), strict=True), key=lambda row: row[1]) == [
            (None, "-999", "suppressed"), (7, "7", "observed"),
        ]
        with pytest.raises(ContractError, match="selection differs"):
            list(series.iter_sql_batches(connection, facts, receipts=receipts, import_id=partial.import_id))
        with pytest.raises(ContractError, match="destination table or column mapping differs"):
            list(series.iter_sql_batches(connection, facts.to_metadata(MetaData(), schema="temp"),
                                         receipts=receipts, import_id=result.import_id))
        with pytest.raises(ValueError, match="distinct years"):
            series.iter_sql_batches(connection, facts, receipts=receipts, import_id=result.import_id, years=[2025])
        connection.exec_driver_sql("DROP TABLE temp.facts")
        connection.exec_driver_sql("DROP TABLE temp.imports")

    with engine.begin() as connection:
        connection.execute(facts.update().where(facts.c.import_id == result.import_id).values(amount=7.5))
        with pytest.raises(ContractError, match="expected type.*amount"):
            list(series.iter_sql_batches(connection, facts, receipts=receipts, import_id=result.import_id))
        stored = connection.execute(select(receipts.c.receipt).where(receipts.c.id == result.import_id)).scalar_one()
        stored["destination"]["table"] = "elsewhere"
        connection.execute(receipts.update().where(receipts.c.id == result.import_id).values(receipt=stored))
        with pytest.raises(ContractError, match="plan digest differs"):
            list(series.iter_sql_batches(connection, facts, receipts=receipts, import_id=result.import_id))
    engine.dispose()


def test_official_peims_sql_golden():
    """Independent 2021–22 TEA HTML witness, receipt 0183affa…1555e.

    The original is linked in docs/enrichment.md. Set TEADATA_SQL_GOLDEN_MANIFEST
    to the released manifest or a verified offline copy to run this check.
    """
    manifest = os.getenv("TEADATA_SQL_GOLDEN_MANIFEST")
    if not manifest:
        pytest.skip("Set TEADATA_SQL_GOLDEN_MANIFEST to the pinned 2019–22 PEIMS manifest")
    example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/materialize_research_db.py"))
    release = DataRelease(manifest, expected_sha256=example["MANIFEST_SHA256"])
    series = release.series(example["DATASET"], example["FIELD"], scope="campus",
                            years=[2020, 2021, 2022], ids=[57829001, "'227901002"])
    engine = create_engine("sqlite://")
    facts = example["observations"]
    receipts = example["receipts"]
    field = example["FIELD"]
    try:
        with engine.begin() as connection:
            example["metadata"].create_all(connection)
            result = series.to_sql(connection, facts, receipts=receipts)
            assert result.rows_by_year == {2020: 12, 2021: 12, 2022: 12}
            assert not result.missing_entity_years
            batches = series.iter_sql_batches(connection, facts, receipts=receipts,
                                              import_id=result.import_id, years=[2022])
            assert {(row["ethnicity"], row[field], row[f"peims_raw_{field}"], row[f"peims_status_{field}"])
                    for batch in batches for row in batch.to_pylist() if row["campus_number"] == "057829001"} == {
                ("Asian", None, "<10", "suppressed"), ("Black or African American", 33, "33", "observed"),
                ("Hispanic/Latino", 796, "796", "observed"), ("Two or more races", None, "<10", "suppressed"),
                ("White", 17, "17", "observed"),
            }
    finally:
        engine.dispose()


def test_sql_reads_receipts_with_legacy_export_descriptions(tmp_path, monkeypatch):
    children = releases(tmp_path)
    parent = children[2023]
    use_children(parent, children, monkeypatch)
    series = parent.series("campus_student", "amount", scope="campus", years=[23, 24], ids=[4]).query(
        "amount > 0", record=True)
    metadata = MetaData()
    receipts = Table("imports", metadata, Column("id", String(64), primary_key=True), Column("receipt", JSON))
    facts = Table("facts", metadata, Column("import_id", String(64), nullable=False))
    for field in series.schema:
        facts.append_column(Column(field.name, Integer if pa.types.is_integer(field.type) else Text))
    engine = create_engine("sqlite://")
    try:
        metadata.create_all(engine)
        with engine.begin() as connection:
            original = series.to_sql(connection, facts, receipts=receipts)
            plan = connection.scalar(select(receipts.c.receipt).where(receipts.c.id == original.import_id))
            materialization = plan.pop("materialization")
            for source in plan["selection"]["sources"]:
                provenance = source["provenance"]
                provenance["schema_version"] = 1
                del provenance["source_downloads"], provenance["artifact"]["processing_recorded_at"]
                body = {key: value for key, value in provenance.items() if key not in {"description_sha256", "citation"}}
                provenance["description_sha256"] = sha256(canonical_json(body).encode()).hexdigest()
            legacy_id = sha256(canonical_json(plan).encode()).hexdigest()
            connection.execute(receipts.insert().values(id=legacy_id, receipt={
                **plan, "materialization": dict(materialization, import_id=legacy_id)}))
            connection.execute(facts.update().where(facts.c.import_id == original.import_id).values(import_id=legacy_id))
        with engine.connect() as connection:
            batches = list(series.iter_sql_batches(connection, facts, receipts=receipts, import_id=legacy_id))
            assert sorted(row['amount'] for batch in batches for row in batch.to_pylist()) == [6, 7]
    finally:
        engine.dispose()


@pytest.mark.parametrize(("scope", "key", "identifiers", "selected", "absent"), [
    ("county", "county_fips", ("48001", "48453", "48003", "48005"), "48453", "48007"),
    ("region", "region_number", ("01", "13", "02", "20"), "13", "03"),
    ("region", "region_number", ("'01", "'13", "02", "20"), "13", "03"),
])
def test_sql_geographic_series_records_exact_coverage_and_rolls_back_missing(
    tmp_path, scope, key, identifiers, selected, absent,
):
    from teadata.dataset_metadata import DataPeriod
    from test_catalog_projections import make_edition_fixture

    fixture = make_edition_fixture(
        tmp_path, families=("student",), normalized=True, unique_entity_key=True,
        identifiers=identifiers, scope=scope, identity_field=key,
        amount_period=DataPeriod("school_year", 2024, 2025).to_dict(),
    )
    release = DataRelease(fixture["root"], offline=True)
    series = release.series(scope + "_student", "amount", scope=scope, years=[2025], ids=[selected])
    missing = release.series(scope + "_student", "amount", scope=scope, years=[2025], ids=[selected, absent])
    metadata = MetaData()
    receipts = Table("imports", metadata, Column("id", String(64), primary_key=True), Column("receipt", JSON))
    facts = Table("facts", metadata, Column("import_id", String(64), nullable=False))
    for field in series.schema:
        facts.append_column(Column(field.name, Integer if pa.types.is_integer(field.type) else Text))
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    try:
        with engine.begin() as connection:
            result = series.to_sql(connection, facts, receipts=receipts)
            assert result.rows_by_year == {2025: 1} and not result.missing_entity_years
        with pytest.raises(SeriesCoverageError) as e, engine.begin() as connection:
            missing.to_sql(connection, facts, receipts=receipts)
        assert e.value.result.missing_entity_years == ((2025, absent),)
        with engine.begin() as connection:
            assert connection.scalar(select(func.count()).select_from(receipts)) == 1
            assert connection.scalar(select(func.count()).select_from(facts)) == 1
            partial = missing.to_sql(connection, facts, receipts=receipts, require_complete=False)
            assert partial.missing_entity_years == ((2025, absent),)
            saved = connection.scalar(select(receipts.c.receipt).where(receipts.c.id == partial.import_id))
            assert saved["selection"] == missing.provenance()
            assert saved["materialization"]["missing_entity_years"] == [[2025, absent]]
        with engine.connect() as connection:
            batch, = list(series.iter_sql_batches(connection, facts, receipts=receipts, import_id=result.import_id))
            assert batch[key].to_pylist() == [next(raw for raw in identifiers if raw.removeprefix("'") == selected)]
            assert batch["amount_status"].to_pylist() == ["suppressed"]
    finally:
        engine.dispose()
