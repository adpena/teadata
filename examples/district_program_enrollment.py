"""Compare October special education program enrollment with the direct Texas report."""

import argparse
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa

from teadata.manifest import ContractError
from teadata.release import DataRelease
from teadata.source_series import ObservationSeries

MANIFEST = "https://github.com/adpena/teadata/releases/download/v0.0.192/release.json"
SHA256 = "49cedda7a3cf013c07b0a94dba86906828c40b25d7a1bf3ad1b89d5b4ea33608"
DATASET = "peims_student_programs_and_special_populations"
PROGRAM = "special_education_program_count"
TOTAL = "total_enrollment_count"


def display_rows(series: ObservationSeries) -> list[str]:
    # Publisher row order can differ from the requested cohort order.
    table = series.to_df()
    if series.scope == "district":
        if series.ids is None:
            raise ValueError("Select a district cohort by ID or name.")
        table = table.set_index(["measurement_school_year", "district_number"])
        keys = [(year, district) for year in series.years for district in series.ids]
    else:
        table = table.set_index("measurement_school_year")
        keys = list(series.years)
    if not table.index.is_unique:
        raise ValueError(f"Multiple publisher rows for the same {series.scope} and school year.")
    lines = []
    for key in keys:
        year, place = key if isinstance(key, tuple) else (key, "Texas")
        prefix = f"{year - 1}–{year % 100:02d}  {place:>6}  "
        if key not in table.index:
            lines.append(prefix + "No publisher row")
            continue
        row = table.loc[key]
        statuses = tuple(row[f"peims_status_{field}"] for field in (PROGRAM, TOTAL))
        tokens = [row[f"peims_raw_{field}"] for field in (PROGRAM, TOTAL)]
        if statuses == ("observed", "observed"):
            count, denominator = int(row[PROGRAM]), int(row[TOTAL])
            share = f"{100 * Decimal(count) / denominator:.2f}%" if denominator else "Undefined (zero denominator)"
        else:
            share = "Unavailable (" + ", ".join(statuses) + ")"
        lines.append(prefix + f"{tokens[0]} / {tokens[1]}  {share}")
    return lines


def write_database(path: Path, selections: list[ObservationSeries]) -> None:
    from sqlalchemy import BigInteger, Column, ForeignKey, JSON, MetaData, String, Table, Text, URL, create_engine

    metadata = MetaData()
    receipts = Table("research_imports", metadata, Column("id", String(64), primary_key=True),
                     Column("receipt", JSON, nullable=False))
    engine = create_engine(URL.create("sqlite", database=str(path)))
    try:
        with engine.begin() as connection:
            for series in selections:
                columns = [Column("import_id", String(64), ForeignKey(receipts.c.id), primary_key=True)]
                for field in series.schema:
                    if pa.types.is_integer(field.type):
                        storage = BigInteger()
                    elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                        storage = Text()
                    else:
                        raise ValueError(f"Review the SQL mapping for {field.name} ({field.type}).")
                    columns.append(Column(field.name, storage, primary_key=field.name in {
                        "measurement_school_year", "district_number",
                    }))
                observations = Table(f"{series.scope}_programs", metadata, *columns)
                metadata.create_all(connection)
                series.to_sql(connection, observations, receipts=receipts, require_complete=False)
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for this export")
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--district", action="append", help="District ID, repeat to compare several")
    cohort.add_argument("--name", action="append", help="Exact current-directory district name, repeatable")
    parser.add_argument("--year", action="append", help="Measurement school year, repeatable")
    parser.add_argument("--format", choices=("csv", "excel", "sqlite"), default="csv")
    parser.add_argument("--cache", type=Path, help="Existing TEA Data release cache")
    parser.add_argument("--offline", action="store_true", help="Require every selected resource in the cache")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new output directory.")
    release = DataRelease(MANIFEST, expected_sha256=SHA256, cache_dir=args.cache, offline=args.offline)
    selection = {"names": args.name} if args.name else {"ids": args.district or ["057829", "227901"]}
    years = args.year or [2019, 2023, 2026]
    try:
        district = release.series(DATASET, PROGRAM, TOTAL, scope="district", years=years, **selection)
        texas = release.series(DATASET, PROGRAM, TOTAL, scope="state", years=years)
        selections = [district, texas]
        lines = [line for series in selections for line in display_rows(series)]
    except (ValueError, ContractError) as error:
        parser.error(str(error))
    with TemporaryDirectory(dir=args.output.parent) as temp:
        export = Path(temp) / "result"
        export.mkdir()
        if args.format == "sqlite":
            write_database(export / "programs.sqlite", selections)
        else:
            for series in selections:
                if args.format == "csv":
                    series.to_csv_bundle(export / f"{series.scope}.zip")
                else:
                    series.to_excel(export / f"{series.scope}.xlsx")
        # A completed result directory is always nonempty. Concurrent runs cannot
        # replace one another's result, and readers see both exports together.
        if args.output.exists() or args.output.is_symlink():
            parser.error("The output directory was created during the export.")
        export.rename(args.output)
    print("School year  Entity  Program enrollment / total October enrollment  Derived share")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
