# Query guide

Start by deciding whether you need entities, published observations, or a
materialized DataFrame. The following interfaces can be used in one workflow.

| Task | Interface |
| --- | --- |
| Select districts or campuses and apply spatial or entity conditions | `engine >> ("district", district_id)` and chained [Query operators](#discover-query-operators) |
| Select the measurement year and fields for a cohort | `query.observations(...)` with [school-year selection](#school-years-and-source-editions) |
| Filter and project publisher rows before reading them | [Lazy table brackets](#filter-a-source-table-before-loading-it-into-pandas) or [parameterized query strings](#write-a-query-string) |
| Compare published rates and counts within the same report context | [Statewide comparison](#compare-a-published-measure-with-texas) |
| Analyze already loaded rows with pandas | `to_df()`, then pandas filtering and projection |

An observation view can span multiple native partitions and uses the same
filtering and projection syntax. Use Arrow `Expression` values for Python
filters, `EditionKey` for an exact publisher revision and scope, and
`DataPeriod` where an operation accepts an explicit measurement period.
The [operator inventory](#discover-query-operators) identifies which arguments
can be serialized and which require live Python values.

## Basics

```python
# Start a query from a district TEA number, expand to campuses, then score
district_q = engine >> ("district", "101902")

top5 = (
    district_q
    >> ("campuses_in",)
    >> ("filter", lambda c: (c.enrollment or 0) > 1000)
    >> ("sort", lambda c: c.enrollment or 0, True)  # True -> descending
    >> ("take", 5)
    >> ("map", lambda c: (c.name, c.enrollment))
)

print(top5)  # list[(name, enrollment)]
```

Each shift returns a result from the original selection. Assign the returned
query to keep a filtered or sorted branch. Branches share the same entity
objects, so editing an entity is visible through any branch that contains it.
Transfer predicates propagate exceptions. A predicate can explicitly accept
or reject a missing destination.

## Common Operators

- `districts >> ("campuses_in",)` expands districts to their non-private member campuses.
- `engine >> ("within", boundary[, charter_only[, covers]])` finds campuses geographically inside a district boundary or a WGS84 Polygon or MultiPolygon. The chained form is `districts >> ("within", None, None)`, which uses the first input district. General containment excludes boundary points unless `covers=True`.
- `districts >> ("privates_within",)` selects private campuses inside or on reported district boundaries. The engine entry form is `engine >> ("privates_within", district)`. Geographic containment is separate from institutional governance, and border points can match multiple districts.
- `>> ("filter", predicate)` or `>> (lambda x: ...)`
- `>> ("sort", key_fn, descending: bool=False)`
- `>> ("take", n)` takes an integer and uses Python slice semantics, including zero and negative counts.
- `>> ("radius", (longitude, latitude), miles)` — campuses within an inclusive great-circle distance. Radius and KNN use valid longitude and latitude coordinates.
- `>> ("nearest_charter", coords, limit, max_miles)` selects nearby charter campuses. `limit` defaults to one.
- `first()` — take first element
- Attribute fall-through: `Query.attr` proxies to `first().attr` for convenience.

!!! tip "Chaining"
    You can mix spatial and attribute filters easily:
    
    ```python
    engine >> ("charters_within", district) >> (lambda c: c.rating in {"A", "B"})
    ```

## Discover Query operators

`describe_operators()` returns a versioned, JSON-ready description of the
operators you can use after creating a `Query`. It lists names, aliases,
supported positional forms, argument types and defaults, and result shapes.
Read it without loading a release or constructing an engine.

```python
import json
from teadata.query import describe_operators

print(json.dumps(describe_operators(), indent=2))
```

The result has `schema_version`, `receiver`, `operators` and
`release_methods` keys. A tuple
form lists its arguments after the operator name. A callable form represents
`query >> predicate`. Arguments list their supported type alternatives.
An alternative with `python_only: true` needs a live Python value, such as
a callable, an `EditionKey` or a `DataRelease`. `optional` means the slot
may be omitted, and `nullable` means you can pass `None` explicitly. For
example, the `observations` tuple requires the school year slot and accepts
`None` there. `availability: "custom_repository"` means a Query operator
needs a method outside the stock engine.

The operator list covers Query shifts. `release_methods` describes
`DataRelease.series()` with argument positions, types, defaults and result
methods. The `DataEngine` entry syntax and the
[`SourceTable.query()` expression syntax](#write-a-query-string) are separate.
Chained operators report missing and extra positional arguments. Use `True`
or `False` in flag slots, integers in count slots, and numeric coordinates
and distances. For `nearest`, `nearest_charter`, `radius`, and `knn`, pass
`None` as the seed to use the first input item. An explicit seed must resolve
to coordinates. `within` resolves a district or polygon as described above.
`DataEngine` entry selectors have their own positional forms. Entry
`nearest` and `nearest_charter` require a seed. Pass a point-bearing entity
or a longitude and latitude pair. A valid ID absent from the engine returns
an empty selection.
Use `release.catalog.editions()`, `release.catalog.variables()` and
`release.observation_years()` to find datasets, fields and periods in your
selected release.

### Find dictionaries and methods for a data point

For a quick inventory, use `release.catalog_inventory()`. To
[stream native editions](data-releases.md#stream-native-editions) across
attachments, use `release.iter_catalog_editions(dataset=dataset, scope=scope)`.
Add `include_variables=True` to read verified field metadata as you iterate.
Standalone native catalogs also support `release.catalog.variables()`.
To find documentation for an actual result, select the measure and school
year first. The selection’s provenance identifies the exact publisher
edition and its references without reading observation rows.

```python
from teadata.release import current_release

release = current_release()
dataset = "campus_tapr_dropout_attendance"
field = "chronic_absence_all_students_percent"
scope = "campus"
print(release.observation_years(dataset, field, scope=scope)[field])

selection = release.observations(dataset, field, school_year="2023-24", scope=scope)
description = selection.provenance().to_dict()
print("Publisher edition", description["edition"]["edition"])
roles = {"data_dictionary", "glossary", "masking_methodology", "methodology"}
for reference in description["source"]["references"] or ():
    if reference["role"] in roles and reference["status"] == "available" and reference.get("url"):
        print(reference.get("title", reference["reference_id"]), reference["url"])
```

The URL links to the publisher’s copy. When available, the reviewed checksum
and acquisition receipt identify the copy used by the pinned release.
Where a release supplies a source replay archive, its provenance
records and objects provide the retained copy. The `schema` and
`source_notes` roles can also identify TEA Data crosswalks, source notes
and independent report checks.

Cite the original publisher report or download and the measurement school
year first. Add the pinned TEA Data version for a result accessed through
the library. Include the exact hashes in the result’s provenance for replay.

## School years and source editions

Select by ending year. `2025`, `"2025"`, `25`, `"25"`, `"2024-25"`
and `"2024–2025"` all select 2024–25. Integers 0–99 and exactly
two-digit strings mean 2000–2099. A four-digit string selects the
literal year, including `"0025"` for a period ending in year 25.
A label requires a four-digit start and a consecutive ending year.
For example, `"1999-00"` resolves to 2000. These spellings work in
the observation and statewide-comparison methods and tuple operators.

`Query` starts from entities in the loaded snapshot. When the entity build pins
a native source, `observations` selects its fields by measurement school year.
Pass a supported year spelling for an exact selection. Omit it to use the
latest school year when every selected field has that same latest year and one
publisher edition provides them together. The result is a lazy `SourceTable`,
or a `PartitionedSourceTable` when a routed campus query spans partitions.

```python
dataset = "tprs_student_membership_enrollment_reports"
field = "membership_total_students_count"
years = release.observation_years(dataset, field, scope="district")[field]
districts = engine >> ("district", "Austin ISD")
observations = districts.observations(dataset, field, school_year=2026)
period = observations.measurement_period
frame = observations.to_df()

# Read the direct publisher statewide observation from the same entity release.
texas = release.observations(dataset, field, school_year=2026, scope="state").to_df()
```

The equivalent chain operation is `districts >> ("observations", dataset,
2026, (field,))`. Use `None` in the year slot for latest. Empty entity queries
require an explicit `scope`. An unavailable year raises with the available
measurement years for each field. Use an exact `EditionKey` when several
eligible editions match. To reopen a saved entity
build, pass its pinned `DataRelease` as `release=` or enter its `using_release`
context. The DataFrame lineage records both the entity manifest and the native
manifest, edition, artifact and measurement period.

Source row identity and entity selection are separate. A district transfer
report can contain many rows for its reporting district. Newly qualified
contracts can declare that reporting role without changing the publisher's
unique source-input/record keys. The normal namespace and observation query
use that declaration; they do not add another transfer store or sum rows.

```python
transfers = district.dataset("district_transfer_reports").at(26).select(
    "student_transfer_count", "transfer_direction", "partner_district_number",
)
outgoing = transfers.query("transfer_direction == @direction", params={"direction": "out"}, record=True)
frame = outgoing.to_df()
provenance = outgoing.provenance().to_dict()
outgoing.to_csv_bundle("outgoing.zip")  # CSV plus canonical provenance and member checksums.
```

This requires a release containing the explicit reporting-district binding.
Earlier immutable releases retain their original source-table access; an
unavailable entity binding raises an actionable error. The selected district
is the district whose report is read. Direction identifies origin and
destination; it is not automatically the district of residence. Retain detail
versus publisher-total rows and raw suppression statuses explicitly. Scalar
dot access refuses multiple published rows. Multi-year retrieval keeps those
rows; `pair_years()` still requires one unique observation per entity/year.

Use the totals selector when comparing annual transfers with another measure.
It reads TEA's district total rows and preserves the raw value, suppression
status, and source provenance. Plan the series before reading any rows.

```python
latest = district.total_transfers_out
history = district.transfer_totals(years=[24, 25, 26], direction="out")
historical_ids = release.district_transfer_totals(years=[24, 25, 26], ids=["246913"])
```

A suppressed scalar is `None`; a missing district total raises an error. The
series retains suppressed observations and has no row where TEA publishes no
total. TEA's six campus editions from 2020–21 through 2025–26 provide transfer
detail without total rows. Suppression in those detail rows can prevent an
exact sum. The district selector does not aggregate campus edges.

The same year selection works directly on a separately published native
`DataRelease`. Filter its source keys to reach historical entities absent from
the current snapshot. For several years, iterate the desired values from
`observation_years`. To pass each year back literally, use `f"{year:04d}"`.
Check each edition's definitions before comparing.

The 2024–25 campus TAPR membership child exposes the published all-student
count and the economic disadvantage and special education counts and
percentages. The offline builder accepts the retained statewide download and
named TAPR report stores:

```sh
uv run --offline python -m teadata.scripts.build_tapr_membership_history \
  OUTPUT --campus-2025 --source-store BULK_STORE --source-store REPORT_STORE
```

The builder checks the full campus roster, original header order and tokens,
and an independently published campus report. Its manifest is a private
candidate until it is approved and selected in the normal release.

Use `--campus-history` with the retained statewide and named report stores to
build 2014–15 through 2023–24. The edition registry binds each original
download and named report by SHA-256. The release qualifies total membership
and the published economically disadvantaged counts and percentages for
those years. It includes special education fields in the years where the
named report independently confirms the corresponding count or percentage.
Editions ending in 2015 through 2023 have one publisher code header. The
2024 edition provides a label row and a code row. CSV export restores the
publisher codes in their original order and preserves the source tokens.

Discovery and planning may read selected catalog metadata, while execution
opens the data leaf. Online releases can fetch that metadata and the selected
leaf into their verified cache. Offline releases require those bytes locally.
The 2025 annual dropout edition measures school year 2024–25, even though
TEA published it in 2026. Check field periods separately from the report
period. See [entity build inputs](source-coverage.md) for snapshot coverage.


## Retrieve a time series

Use `release.series()` to collect several published fields across explicit
measurement years. Pass `ids` for a fixed public district, campus, county, or
ESC region cohort. District and campus IDs are integers or strings with or
without an Excel apostrophe, padded to six or nine digits. For county scope,
use exact five-digit Texas Census FIPS (e.g., 48453), not an AskTED or
Comptroller county number. For region scope, use region numbers 1–20, normalized
to two digits. Geographic selection is available for native tables with the
single canonical `county_fips` or `region_number` key in the reviewed native projection.
Selection is recorded and replayable; the historical region publisher spellings
`01` and `'01` resolve to the same place without modifying the original row.
Malformed keys and duplicate canonical IDs are rejected before rows are emitted,
including unselected places. This is not an inferred relationship or school entity binding. County FIPS may be a reviewed Census crosswalk of the publisher county name. Geographic name selection and `pair_years()` remain unsupported. SQL exports
retain the exact geographic selection and use the existing
`missing_entity_years` receipt field for missing requested place/year rows.
Omit both `ids` and `names` to read the full publisher roster.

```python
travis = release.series(
    "peims_county_october_enrollment", "public_school_enrollment_count",
    scope="county", years=[2025, 2026], ids=["48453"],
)
region13 = release.series(
    "tea_esc_october_enrollment", "public_school_enrollment_count",
    scope="region", years=[2025, 2026], ids=[13],
)
```

These are direct published area observations, not sums of the school districts
that intersect each geography. Source gaps remain absent, not zero.
This example requires a release containing all three PEIMS editions.

```python
series = release.series(
    "peims_special_education_by_primary_disability",
    "primary_specific_learning_disability_count",
    "primary_autism_count",
    scope="district",
    years=[13, "2018–19", 2022],
    ids=[227901, "'246909"],
)
frame = series.to_df()
one_year = series.for_year("2018–19")  # The same pinned SourceTable interface
```

Pass a mapping of dataset names to field sequences to plan several sources for
the same cohort. The result is keyed by dataset, so repeated field
names retain their identity. The collection streams `(dataset, batch)` pairs.
Each batch keeps its source's types, raw values, statuses and provenance.

```python
from contextlib import closing

selected = release.series(
    {
        "district_tapr_student_membership": ["total_membership_count"],
        "peims_special_education_by_primary_disability": ["primary_autism_count"],
    },
    scope="district", years=[25], ids=[227901],
)
with closing(selected.iter_batches()) as batches:
    for dataset, batch in batches:
        print(dataset, batch.num_rows)
```

Pass `years={"first_dataset": [24, 25], "second_dataset": [25, 26]}` when sources
cover different periods. The release must contain each selected field for its requested years. For
ambiguous editions, pass `editions` as a mapping from dataset names to each
dataset's year-to-`EditionKey` mapping. Use `selected[dataset]` for the existing
per-source CSV, Excel or transactional SQL export. Each source retains its own
publisher roster and measurement definitions. To align sources for analysis,
use the normalized entity ID and measurement year and inspect
`selected.provenance()` for the selected editions.

For partitioned TPRS campus Student Information and Class Size products, select
an explicit campus cohort with `ids` or `names`. The same `series()` planner
uses the publisher's verified report rosters to locate each selected campus;
it reads only the required physical partitions when you collect or export.
`for_year()` returns all selected partitions through the shared table interface.
Every partition retains its own edition, artifact, selected IDs and provenance.
Whole-file partition downloads are still required by the current storage format.
Omitting a cohort does not silently combine independent same-year editions;
select an exact edition when the source is ambiguous.

```python
campuses = release.series(
    "tprs_student_membership_enrollment_reports",
    "membership_total_students_count",
    scope="campus", years=[26], ids=["057905286", "'227901001"],
)
frame = campuses.to_df()  # Missing report/year errors identify the coverage gap.
```

For large selections, `iter_batches()` provides the same lazy Arrow interface
on a single-year view, a routed campus view, or a multi-year series. It retains
the selected fields and their raw values, statuses, keys and source context.
No observation artifact opens until the first batch is requested. The current
storage format still requires whole artifact downloads; this is incremental
processing, not row-level remote access. Release/catalog metadata can be read
during planning, subject to the release's existing offline policy.

```python
from contextlib import closing
import json
import pyarrow.compute as pc

with closing(campuses.iter_batches()) as batches:
    for batch in batches:
        provenance = json.loads(batch.schema.metadata[b"teadata_provenance"])
        observed_total = pc.sum(batch["membership_total_students_count"])
        # Consume this batch before pulling the next; no full DataFrame needed.
```

Each batch carries the complete pinned selection receipt in its Arrow schema
metadata. `view.provenance()` also works independently of row scanning; keep
that receipt for empty selections, which may emit no batches. Use `to_arrow()`
when you need a typed empty table. Iterators are one-shot; call `iter_batches()`
again for another scan. Use `closing` when stopping early, so later partitions
and years are not opened. Source failures propagate when consumed, including
failures after earlier batches have been yielded. Do not treat a partial stream
as a completed export. Existing file writers provide atomic path creation.
Batch processing does not establish longitudinal scientific comparability.

For multiple years, the selected release must contain compatible observations
for every requested year. A later publisher edition is not substituted for a
missing measurement year. Paired comparisons validate every selected source
partition and reject duplicate normalized campus IDs across them. They do not
establish longitudinal comparability or historical entity continuity.

Use `names=["Austin ISD"]` in place of `ids` for case-insensitive exact
name selection. An entity release uses its own directory by default.
With a native-only release, pass a specific entity release as
`entity_release`. This opens the verified entity directory, while the
observation tables remain lazy. Provenance identifies that directory and
records the requested names and resolved IDs. Use the directory edition
appropriate to your question. The directory match alone establishes no
historical name or affiliation.

Exact engine selectors `engine.district_named(name)` and
`engine.campus_named(name)`, and the exact-name forms of
`engine >> ("district", name)` and `engine >> ("campus", name)`, raise
`EntitySelectionError` on a miss or on multiple exact matches.
`error.to_dict()` returns a reason and candidate names with IDs. The exception message
shows up to five name and ID pairs. Structured ambiguity errors retain
all exact matches. Suggestions account for common punctuation and word-order
differences, preserve numbered names, and leave the original labels intact.
Use a wildcard for a search that can return several matches. A valid absent
numeric ID still yields an empty engine query.

Source fields in `observations()`, `observation_years()` and `series()`
accept case-insensitive names. Observation tables and series preserve the
canonical spelling. The `observation_years()` dictionary keys preserve
the requested spelling. Selection errors distinguish an unknown field from a field that is
unavailable for the requested school year. Suggested spellings are advisory.
A series requires the same canonical field in each selected edition.
Renamed fields need a reviewed mapping that accounts for changes in method,
population and denominator.

The output adds `measurement_school_year` and retains each source's key,
raw values, and status columns. It preserves year order and publisher row
order within each year. An ID with no published row for a year remains
part of the requested cohort in provenance. Edition-specific context
columns are null where the source lacks them. Select compatible
field types, source grain, and value support across years. A requested year with unavailable
fields or multiple revisions raises with the available choices. Pass
`editions={2019: key}` to pin a revision for that year.

`iter_batches()` scans the selected source leaves one year at a time.
`to_arrow()` and `to_df()` collect the selected data. The Arrow schema
metadata and DataFrame attrs carry `teadata_provenance`, including the
pinned source, period and selection for each year. Call `provenance()`
to inspect that record before opening data leaves. Use
`release.observation_years()` to discover field coverage and
`describe_operators()["release_methods"]` for the input contract.
Format discovered years as four digits when passing them back literally.
Review publisher
definitions and historical identity before calculating changes.

Use [`series.to_sql()`](enrichment.md#materialize-selected-observations-into-your-own-tables)
to stream the same projected records and provenance into caller-defined
SQL tables. For ad hoc DuckDB queries, register the series' Arrow batches.

### Compare district special education enrollment with Texas

From a checkout, run the [district program enrollment example](../examples/district_program_enrollment.py)
to export October PEIMS program counts for a fixed cohort alongside the publisher's
statewide series. This example pins the v0.0.192 manifest and its SHA-256 so
another researcher can repeat the selection after a new release.

```sh
uv run python examples/district_program_enrollment.py comparison \
    --name "A+ Academy" --name "Austin ISD" --year 2019 --year 2026
```

The command prints each group's special education program count, its total
enrollment and the share calculated from those counts. The year is the school
year ending in the specified calendar year. A missing publisher row is shown
for the requested district and year. A masked input or zero denominator
leaves the share undefined. The Texas denominator comes from the separate
state report. These are enrollment snapshots. Use the TAPR or TPRS series
for membership, and consult each edition's definitions before interpreting a trend.

The new output directory contains separate district and state CSV bundles with
publisher values, status columns and provenance. Use `--format excel` for
workbooks or `uv run --extra database python examples/district_program_enrollment.py`
with `--format sqlite` for two observation tables linked to their import receipts.
The displayed percentages are derived at read time. Repeat `--district` in
place of `--name` for stable identifiers, including historical entities.
Use `--cache PATH --offline` to reproduce the selection from verified cached artifacts.

### Filter a multidimensional series

Starting with 0.0.179, `ObservationSeries.query()` applies the same source
predicate to every pinned year. It validates the predicate against the selected
schemas before reading observations. Course, district and year remain separate
columns. You can retain the exact filter in every source receipt with `record=True`.

```python
def course_series(scope, **cohort):
    return release.series(
        "peims_teacher_course_enrollment", "course_enrollment_count",
        scope=scope, years=[25, 26], **cohort,
    ).query("course_code == @course", params={"course": "03100500"}, record=True)

district = course_series("district", ids=[175904])
texas = course_series("state")
district.to_csv_bundle("district-course.zip")
texas.to_excel("texas-course.xlsx")
```

Use the directly reported Texas rows for the statewide comparison. Keep masked
tokens and zero counts distinct. Course membership measures the reporting-date
snapshot. Review the source definitions before comparing years.

Recorded filters may contain the supplied parameter values. If recording is
disabled, the export describes the filter as opaque. SQL receipt-based imports
require recorded filters. A missing entity/year pair after filtering means no
row matched the selection. Use separate long-form outputs for filtered results,
since `pair_years()` requires an unfiltered series with one publisher row per
entity and school year.

## Align two years by public ID

Use `series.pair_years(from_year=13, to_year=2022)` to align two years
already in the series. Both editions must publish one row per district or
campus for the selected year. The returned plan exposes `schema` and
`provenance()` before it opens data. Call `to_arrow()` or `to_df()` to
read the two endpoints.

The output retains both publishers' raw values and key columns, plus any
status columns the source provides, with `from_` and `to_` prefixes. The leading district or campus number is
the normalized alignment key. The two presence flags distinguish an
absent row from a published row with suppressed or missing values. A
requested ID remains in the output even when absent from both years.
Without an ID or name cohort, the output is the sorted union of the two
publisher rosters.

Alignment keeps source editions pinned. It checks both complete endpoint
projections for duplicate canonical IDs before selecting the cohort. When
a publisher has a physical `school_year` key, the supported spelling is the
bound full period, such as `2021-2022`. Pairing makes no determination about
historical entity continuity or whether changes in the measure are
comparable. Inspect both source definitions before calculating change.

### Compare October enrollment across campuses

For profile preparation, use the PEIMS October count at **both** endpoints.
The older TAPR field used by the archived campus percentage represents
membership. Do not use that percentage to describe October enrollment.

```python
from teadata.campus_enrollment import project

comparison = project(release)  # once per pinned release, outside web requests
pair = comparison.lookup("072801101")
print(comparison.window.label, pair.start, pair.end)
result = comparison.evaluate("072801101", reviews.get("072801101"))
print(result.percent, result.hold.reasons())
```

Here `release` is a DataRelease with annual campus PEIMS programs and
`reviews` maps nine-digit IDs to independently prepared `Review` records.
For another period, pass a `Window` of two school year ends as the second
argument to `project`. The default takes dates only from the two profile
editions. The query pairs enrollment counts and checks the intervening
campus rosters. Lookups reuse this in-memory index.

The review binds the campus, release manifest, build, window, independent
TAPR enrollment control, directory decision, grade disposition and digest
of the retained evidence. Verify that evidence separately. A digest alone
does not establish continuity. Show any grade change note beside the result.
Missing evidence, ambiguous histories, masked counts, zero baselines and
conflicting endpoints withhold the percentage. An observed zero end count
is valid. Values are percentage changes rounded once to tenths, ties to even.

Retain `comparison.lineage` once per projection with both PEIMS editions
and their source receipts. Export each endpoint's source record, status
and observed count alongside the campus identifier. Interpret a change as
a comparison of reported counts, without attributing it to a cause.

## Select an entity's published source fields

Public districts and campuses in a release-bound engine expose qualified
Student Information and class-size fields through `.tprs`:

```python
from teadata import DataEngine

engine = DataEngine.from_snapshot()
district = (engine >> ("district", 227901)).first()
campus = (engine >> ("campus", "227901001")).first()
count = district.tprs.membership_total_students_count
names = campus.tprs.variables(r"^membership_total_students_")
years = district.tprs.years("membership_total_students_count")
selected = district.tprs.select("membership_total_students_count", school_year="2025-26")
frame = selected.to_df()
provenance = selected.provenance()
```

The namespace itself opens no native files. `variables()` and `dir()` enumerate
canonical names from metadata indexes, without loading observation values.
They list the fields admitted for that scope, not a guarantee that the entity
has a row for every year. `years(name)` lists measurement years; report editions
remain separate. Names match exactly first, then case insensitively, and
unknown names suggest alternatives. Ambiguous names and mixed source families
raise errors instead of choosing one. Use `tprs["field"]` when a name conflicts
with a method.

The default is the latest eligible measurement year in this pinned release.
Use `district.tprs.at(25)` for 2024–25 or `.at(None)` to return to latest.
`select()` plans a lazy, single-family projection; its measurement period is
visible before reading values. An explicit unavailable year raises an error
with available years. Multiple selected fields must share the same latest
year, or require an explicit common year. Missing or suppressed values never
cause a fallback to older observations. Scalar access returns the normalized
value, including zero or null; `select()` keeps the raw tokens, available
status columns, source identities and export provenance.

Keep the bound entity and source when retrieving multiple years:

```python
membership = district.tprs
field = "membership_total_students_count"
series = membership.series(field, years=membership.years(field))
series.provenance()  # Inspect each source and measurement period before reading.
frame = series.to_df()
series.to_excel("district-membership.xlsx")
```

The requested years must actually be attached and available for the field. This
is the same `ObservationSeries` as `release.series(...)`, filtered to this exact
entity ID; generic dataset namespaces provide the same `.series()` method.
Planning opens metadata rather than data leaves, and all existing series export
and comparability limits apply. Years are explicit: remove any `.at(...)` pin
with `.at(None)` before calling `.series(..., years=...)`. Use `tprs["series"]`
if a source variable has the same name as this method.

Both access paths use the existing observation resolver. Campus Student
Information routes through its admitted report index. Campus class size uses
that same Student index and the exact class-size partition identity, so its
parent release must include the corresponding Student attachment. The
namespace includes only qualified `tprs_student_membership_enrollment_reports`
and `tprs_class_size` sources attached for that scope; it does not expose every
TPRS domain just because another domain is configured or being acquired.

Default snapshot loading pins native access to the selected release. Changing
the global release afterward does not change `.tprs` or the default native
observation queries on that engine. For an explicit trusted snapshot path,
call `engine.bind_release(release)` with its matching parent entity release.
An engine cannot be rebound to a different manifest. Rebinding an equivalent
manifest retains the first offline/cache context. This runtime reference is
excluded from pickle: explicit deserialization, including copying through
pickle, requires binding again. No native values are added to `meta`, and
existing metadata keys and flat dot access remain available. A literal
`meta["tprs"]` collision is reported and remains accessible explicitly.

Unregistered, private school, or SQL-only entities cannot infer a parent
release from their ID. Use the explicit release interface below for a
standalone or SQL public entity. Initial `.tprs` discovery reads selected
edition indexes, then retains a small immutable name index per scope. Each
reuse checks its manifest, metadata files and access context. POSIX uses the
existing file-identity checks; platforms without `O_NOFOLLOW` reverify file
hashes. A changed or missing resource rebuilds through the canonical verifier
and can raise an integrity or offline error. Private discovery buffers are
released after use. This cache holds no observation values and is separate
from the app's workspace variable cache. It is excluded from pickle.

Repeated campus class-size planning also reuses the existing guarded Student
route and a separate class-size plan, retaining both source identities. That
plan optimization requires the existing POSIX file-identity guarantees;
other platforms retain canonical uncached planning. No change in cache state
changes the selected year or converts missing values to older observations.

A native release or an entity release with attached native sources can expose
fields in dataset namespaces. Start with a public district or campus and the
publisher edition. The edition can describe a fiscal period.

```python
sources = release.for_entity(district, edition="2026")
student = sources.tprs_student_membership_enrollment_reports
count = student.membership_total_students_count
fields = student.variables(r"^membership_total_students_")
table = student.select(*(entry["field"] for entry in fields))
```

`sources.datasets()` lists exact source identities without opening data files.
Selecting a dataset verifies the attached release when applicable.
`variables()` reads the chosen source's catalog metadata. `select()` reads a
single native table and retains its keys and available raw and status columns.
Use the dataset namespace for source variables. It reads through the same
source table as the query and export APIs and does not populate the entity's
`meta` dictionary. Canonical entity properties remain available directly.
Use `student["field_name"]` when a field name conflicts with a method.
Pass an exact key from `sources.datasets()` to `sources.dataset(key)` when a
name resolves to more than one table or revision. Dataset and scalar field
names match exact spelling first and then a unique case-insensitive name.
Spelling suggestions come from the selected scope and edition.
Scalar access distinguishes no published row for the entity in that edition
from multiple matching rows. For the latter, pass a PyArrow
expression to `select(..., where=...)` to narrow its grain.

Campus TPRS Student namespaces use the release-pinned report index to select
the campus's physical partition. Routing reads metadata before field access
opens the selected source table. A campus without an admitted report receives
an error identifying the campus and publisher edition. Explicit `EditionKey`
selection remains available; competing revisions and other ambiguous datasets
still require an exact key.

An entity query routes partitioned TPRS Student reports automatically. For example,
`(engine >> ("campus", "001902103")).observations(dataset, field, school_year=26)`
uses the selected campus and exact measurement year. A cohort spanning
partitions supports the same filters and Arrow, pandas, CSV, and Excel
exports. Inspect `observations.editions` on a partitioned result or
`observations.edition` on a single table. Partitioned exports carry each
source record, and their XLSX output puts those records in one Provenance
worksheet. If a requested campus has no report or its partition lacks a
selected field for that period, the query identifies the affected campus
IDs. Select an explicit edition to restrict a read to that partition.

For direct release queries, prepare the campus index once and reuse it. The
index reads the pinned report ledgers without opening the data tables.

```python
import pyarrow.dataset as ds

campus_index = release.tprs_student_campus_index(edition="2026")
campus_number = "001902103"
key = campus_index.edition_for(campus_number)
if key is not None:
    table = release.observations(
        "tprs_student_membership_enrollment_reports",
        "membership_total_students_count",
        school_year=2026,
        scope="campus",
        edition=key,
    )
    rows = table.where(ds.field("campus_number") == campus_number).to_arrow()
```

`edition` is the publisher's four-digit report edition. It does not set the
measurement year of every field. Pass the returned exact key and the
measurement year to `release.observations()`. A missing route means the
selected release did not admit a Student report for that campus in this
edition; it does not establish that the campus did not exist or that a
measure was zero. An index belongs to one release hash; rebuild it when
switching releases.

#### Campus class-size observations

Use the campus index from the exact Student Information attachment behind
the class-size release. Convert the selected Student key to its class-size
key. This preserves the report revision and opens only the selected
class-size partition through the native observations API.

```python
import pyarrow.dataset as ds

from teadata.release import DataRelease
from teadata.tprs_class_size_native import class_size_campus_edition

releases = "https://github.com/adpena/teadata/releases/download"
student_attachment = DataRelease(
    f"{releases}/v0.0.138/tprs-student-2026-campus-complete.release.json",
    expected_sha256="c96effc9bcbfd01c7cd969082cf701a2dc4e1900b6d6973b23c0ed2d21559f9e",
)
class_sizes = DataRelease(
    f"{releases}/v0.0.147/tprs-class-size-2026.release.json",
    expected_sha256="1512f0ef1a8b1df41f969c683c3ec1dab0d607499dddb589127c6f5a41b9af4e",
)
campus_number = "057905286"
student_key = student_attachment.tprs_student_campus_index(edition="2026").edition_for(campus_number)
if student_key is not None:
    view = class_sizes.observations(
        "tprs_class_size", "class_size_kindergarten_avg_size", school_year=2026,
        scope="campus", edition=class_size_campus_edition(student_key),
    )
    rows = view.where(ds.field("campus_number") == campus_number).to_arrow()
```

A campus without an admitted Student report has no route. An admitted campus
whose report omits the table still has a row with missing measurements. For
local builds, use the same pinned Student attachment used by the producer.
Automatic campus partition routing in the entity Query API currently covers
Student Information observations.

These views leave existing entity properties and `meta` keys in place. A raw
source field returns its published token. A typed field returns its published
projection, with missing or masked values represented by `None`. Select its
source support to distinguish those cases.

`Query.to_df(restore_original_headers=True)` uses reviewed publisher labels
where the bound snapshot supplies them. Unmapped fields keep their canonical
names. The DataFrame's `attrs["teadata"]` records the build and restored
label/code pairs. These describe the columns, including when callers have
edited entity values. Use this mode with queries of a single bound entity
scope. Duplicate output labels raise an error. To restore the headers of an
entire source table, use the [native export methods](data-releases.md#exact-retained-source-parity).

## Filter a source table before loading it into pandas

Use `release.table(edition_key)` for a lazy view of one native edition. For
example, with the district edition of the 2025–26 TPRS student source:

```python
table = release.table(edition_key)
count = table["membership_total_students_count"]
selected = table[(count >= 1_000) & (count < 20_000)][["membership_total_students_count"]]
frame = selected.to_df()
```

Column expressions use Arrow comparisons, `&`, `|`, `~`, `.isin()`,
`.is_null()` and `.is_valid()`. A comparison excludes null values. Select a typed field to keep
its raw token and status in the result alongside its numeric value. Raw-only
tables compare the publisher's literal strings. A predicate may use columns
in the native table that are absent from the result. Unknown fields fail when
the scan binds. `select()` and `where()` offer named equivalents for column
selection and filtering. Each call returns a new view. `to_arrow()`, `to_df()`,
`to_csv()` and `to_excel()` execute the scan over the selected leaf or leaves.
Excel writes timezone-aware timestamps as ISO 8601 text to preserve their
offsets and fractional seconds.
Parenthesize each comparison in a bracket filter. Use `field.is_valid()` to
select non-null values. Use the source's exported status column to distinguish
different reasons for a null value, such as suppression and missingness.

The DataFrame records its manifest, edition and artifact identity in
`attrs["teadata"]`. Its `attrs["teadata_provenance"]` and the Excel
`Provenance` worksheet describe the exported columns, publisher codes and
definitions, measurement periods, report edition, value policy, and available
source references. The acquisition entries describe the edition and the
processing receipt identifies the exported artifact. Excel reports the
observed row count separately from the source description. The DataFrame
reports it in `attrs["teadata_export"]["rows"]`.

`restore_original_headers=True` restores reviewed publisher headings in
publisher order for raw TAPR tables, the code-only RDA district table,
and native PEIMS teacher course tables. PEIMS course exports use the
single original header row and the retained source text, including
suppression tokens and leading zeros. Filters still use the typed
columns, and subsets retain their source keys. CSV retains its tabular
layout. Write a companion workbook using the same header mode as the
data export.

```python
selected.to_csv("membership.csv")
selected.provenance().to_excel("membership-provenance.xlsx")
record = selected.provenance().to_dict()
```

`provenance()` can read release catalog resources but leaves the data leaf
unopened. Use `release.provenance(edition)` with a direct `release.to_csv()`
export. The worksheet's numbered canonical record rows contain the same
JSON in base64-encoded UTF-8 for machine readback. The description checksum
covers the structured record excluding the runtime citation and checksum.
Filters are opaque by default and their text and values are omitted.
Opt in with `record=True` on every source query in a selection to include
its expression and the parameter values it uses. A selection that also
uses an Arrow filter or an unrecorded query stays opaque. Only opt in when
the expression and values can travel with the exported file.

```python
from teadata.export_provenance import ExportProvenance

selected = table.query("district_number == @district", params={"district": "001001"}, record=True)
saved = ExportProvenance.from_dict(selected.provenance().to_dict())
replayed = saved.replay_table(release)
frame = replayed.to_df(restore_original_headers=saved.restore_original_headers)
```

Open the exact native manifest named in the provenance, which can be a child
of the release used to select entities. Use the saved header mode with CSV
and Excel too. The description checksum detects changes to the record.

## Write a query string

The same scan can take a bounded query string with explicit `@` parameters.

```python
frame = table.query(
    "@minimum <= membership_total_students_count < @maximum",
    params={"minimum": 1_000, "maximum": 20_000},
).select("membership_total_students_count").to_df()
```

The published `0.0.173` string syntax includes comparisons, `and`, `or`,
`not`, `in`, `not in`, `is None` and `is not None`. Use the corresponding
bracket form on that release if you prefer overloaded operators.

Starting with `0.0.174`, query strings also accept pandas-style `&` and `|`.
Comparisons bind first, followed by `&` and then `|`. Group the operand of
`~` with parentheses. Both forms below use the same lazy scan.

```python
selected = table.query(
    "membership_total_students_count >= @minimum & ~(district_number in @excluded)",
    params={"minimum": 1_000, "excluded": ["001001"]},
)
same_selection = table[
    (table["membership_total_students_count"] >= 1_000)
    & ~table["district_number"].isin(["001001"])
]
```

Field names are canonical identifiers. Membership follows
Arrow's `.isin()` behavior. To exclude nulls from a negated membership test,
also add `field is not None`. Query strings and total parameter use each have
an 8 KiB limit. Parameters accept only scalar values and bounded membership
lists. The syntax rejects function calls, attribute access, arithmetic and
implicit local variables.

Numeric literals retain their exact digits for integer and decimal columns.
For a threshold between two representable values, comparisons include the
same rows as an exact comparison against the original threshold. Membership
matches only representable values. Pass `Decimal` values for decimal
parameters. To compare a decimal column with a floating-point column, use an
explicit cast in an Arrow filter.

After materialization, the result supports pandas `.loc` and boolean
indexing. Use [pandas `.query()`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.query.html)
only with trusted expressions on that DataFrame because it can execute Python code.

### Range filters and previews

The development API adds `between()` and `head()` to regular and partitioned
source views. A range accepts a canonical field name, two numeric or text
bounds, and `inclusive="both"`, `"left"`, `"right"`, or `"neither"`.
Use `Decimal` for exact decimal fields. Text ranges use publisher strings and
compare lexicographically. Null rows are excluded.

```python
selected = table.between(
    "membership_total_students_count", 1_000, 20_000,
    inclusive="left", record=True,
)
preview = selected.head(5)
```

`between()` uses the same bound parameters and replay as `.query()`.
`head(n)` returns an Arrow table of at most `n` rows in scan order. It closes
the scan once it has enough rows. Limits must be nonnegative integers. The
Arrow schema carries `teadata_preview` with the requested limit and
`teadata_provenance` for the full selection. Use a full export to share that
selection as a complete dataset.

The preview bounds returned rows. Artifact verification and entity ID
resolution can read more bytes. Preparing a single source can verify its
artifact even for `head(0)`. Later partitions are unopened if the preview
is complete.

## Compare a published measure with Texas

`Query.compare_statewide()` selects the publisher's statewide observation for
the exact local source edition. Results retain both edition identities, the
measurement period, raw tokens, value statuses and numeric values. A percent
comparison exposes its difference in percentage points as `difference_pp`.

Pass `school_year=2025` to select measurements for 2024–25 within the
pinned editions. A wildcard selects the reviewed metrics for that year.
A named metric must cover that same school year. An unavailable year
raises `ContractError` before the comparison reads observation data.
Omit the year or pass `None` to keep the reviewed periods of the selected
metrics. Use `period=DataPeriod("fiscal_year", 2024, 2025)` for an exact
fiscal period. The period kind is part of the match. Supply at most one
selector. The tuple form takes `school_year` after `dimensions`, then the
optional `period`. For the source contract and retained citation fields,
see [Federal Report Card spending per pupil](frc-sources.md#compare-with-texas).

```python
result = districts >> ("compare_statewide", release, local, texas, "*", None, 2025)
```

Prepared [2026 TPRS student bundles](config.md#selected-2026-tprs-student-membership-and-enrollment-reports)
use this same interface. The original projection has 168 reviewed
Membership/Enrollment count and percent fields; the 174-field projection
adds six Membership disability counts, and the 179-field projection adds five
disability-composition Membership percentages. Select the local and direct Texas editions from one explicit
bundle; engine entities supply identifiers only, not observations from their
own build. For example, with Austin ISD included in the selected intake:

```python
from teadata import DataRelease
from teadata.dataset_metadata import EditionKey

students = DataRelease("prepared/tprs-students-2026/release.json", offline=True)

def student_edition(scope):
    entry, = students.catalog.editions(
        dataset="tprs_student_membership_enrollment_reports",
        scope=scope, include_metadata=False,
    )
    return EditionKey.from_dict({name: entry[name] for name in EditionKey.__dataclass_fields__})

result = (engine >> ("district", "227901")).compare_statewide(
    release=students, local=student_edition("district"),
    statewide=student_edition("state"),
    metric="membership_total_students_count",
).first()
print(result.local_raw, result.statewide_raw, result.difference)
```

Both editions cover 2025–26 and use the same population and measure: Membership is not
Enrollment. Most published percentages use Total Students within that same
population; the five disability-composition percentages use Total Students with
Disabilities in Membership. Count differences remain counts; percent differences are percentage
points. The Texas observation comes from its state report, never a sum of the
selected local reports or an embedded benchmark. Omit `metric` for every field
qualified in that pinned projection. An older 168-field release retains its
original interpretation; requesting one of the six newer counts raises an
error rather than substituting a current value.

Student comparisons admit three explicitly reviewed captured-grid profiles.
Both sides must use the same profile: mixing the 168-, 174- or 179-field
projections is rejected. Exact source metadata, policy,
processing recipe and captured-grid identity remain checked. A historical
projection requires its captured grid; a source without roster attachments
supports only the current reviewed contract. Unknown or changed contracts are
rejected with their unsupported identity rather than interpreted automatically.

Selected coverage remains explicit. An entity absent from the bundle is
`unavailable`; an omitted campus grade row remains `missing`, with a null raw
token, rather than zero. Private campuses are `not_applicable`. Masked and
no-students tokens retain their separate statuses; a difference requires two
observed values. The six newer disability counts use the publisher's broad
groupings; its Intellectual Disabilities group includes learning disability,
developmental delay and traumatic brain injury, not only intellectual disability.
The five composition percentages are included only in the 179-field contract.
Blank disability Enrollment/total-percent cells, CTE, lagged discipline and
embedded benchmarks remain outside this comparison contract. No regional or longitudinal
comparison, default engine activation, or statewide local-entity coverage is implied.

For tested-grade STAAR, prepare a grade bundle containing the local and state
scopes using the [source preparation workflow](config.md#tested-grade-staar-sources).
Select exact catalog editions from that bundle. The example below uses a
2025–26 Grade 3 bundle and an existing engine containing Austin ISD. Set
`edition` and the bundle path together to select another prepared edition;
`2024`, `2025` and `2026` describe the 2023–24, 2024–25 and 2025–26
measurement years, respectively.

```python
from teadata import DataRelease
from teadata.dataset_metadata import EditionKey

edition = "2026"
release = DataRelease(f"prepared/staar-{edition}-grade-3/release.json", offline=True)

def edition_for(scope):
    dataset = f"{scope}_tapr_staar_tested_grade_3"
    entry, = (
        row for row in release.catalog.editions(dataset=dataset, include_metadata=False)
        if row["edition"] == edition
    )
    return EditionKey.from_dict({key: value for key, value in entry.items() if key != "edition_id"})

metric = (
    "staar_performance_reading_language_arts_grade_3_all_students_"
    "percent_at_meets_gl_standard_or_above"
)
comparison = (engine >> ("district", "227901")).compare_statewide(
    release=release,
    local=edition_for("district"),
    statewide=edition_for("state"),
    metric=metric,
)
result = comparison.first()
print(result.local_raw, result.local_status, result.statewide_raw)
print(result.period, result.difference_pp)
```

Omit `metric` to select all reviewed measures common to the two editions.
Tested-grade bindings cover 630 reviewed published-rate selectors across the
six grades in each of 2023–24, 2024–25 and 2025–26. These selectors have stable
names across the three editions; each binding retains its own publisher code,
original header, source field, period and source identity. A stable selector
does not establish that a student group's definition is comparable over time.
The raw source catalog retains numerator and denominator
fields alongside these rates. A separately published observed rate can be
compared when its underlying counts are masked.

The same interface supports 210 published rates per year for each of
`staar_all_grades` and `staar_end_of_course` in 2023–24, 2024–25 and 2025–26.
Select the local and direct state editions from a release that contains
both scopes. For example, use
`staar_performance_all_subjects_all_students_percent_at_meets_gl_standard_or_above`
with the All Grades editions. These bindings cover the named report groups
within the STAAR accountability subset. SAT/ACT and the all-tested reports
are separate populations. The
[normal release (v0.0.183)](https://github.com/adpena/teadata/releases/tag/v0.0.183)
includes all four All Grades scopes in each of these school years. The standalone
[End-of-Course (v0.0.132)](https://github.com/adpena/teadata/releases/tag/v0.0.132)
manifest contains all four scopes for each of the three source editions.

Education service centers use their literal two-digit identifiers. A regional
comparison uses the same interface with a query of region codes and a bundle
containing the regional and statewide editions.

```python
from teadata.query import Query

region = Query(["13"], repo=None).compare_statewide(
    release=release,
    local=edition_for("region"),
    statewide=edition_for("state"),
    metric=metric,
).first()
print(region.identifier, region.scope, region.difference_pp)
```

Inspect the reviewed rate definitions and their interpretation references
before reading observations. This uses the same contract as the comparison.

```python
from teadata.staar_comparison import staar_rate_contract

district_edition = edition_for("district")
contract = staar_rate_contract(release, district_edition)
print(contract.metadata.period)
print(contract.metadata.metrics[metric])
for reference in contract.metadata.references:
    print(reference.reference_id, reference.url, reference.provenance_ids)
print(contract.value_policy)
print(release.catalog.metadata(district_edition.dataset, edition=district_edition).references)
```

For 2025–26 End-of-Course, `staar_rate_legend` is the interpretation
reference for the 210 reviewed rate fields. In the named TPRS reports
checked, `*` matched raw rate `-1`, which the comparison marks `suppressed`.
The report's `-` matched an empty raw rate string. The comparison preserves
that empty string and marks it `missing`. A numeric rate can remain observed
when the raw component counts are `-3`. The comparison does not infer those
counts or a masking threshold.

The raw bulk edition's `masking` reference is still `unreviewed`. TEA's
[TPRS glossary](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/comprehensive-tprs-glossary.pdf)
dates the linked TAPR masking rules to 2024–25. The reviewed rate legend
does not govern the entire 2025–26 bulk table or other products.

Some published percentages use a narrower population than all students. When
the source contract declares a denominator, metadata discovery and native export
field descriptions include `denominator`. The five 2025–26 disability-composition
Membership percentages use `membership_total_students_with_disabilities_count`.
This is a source attribution, not permission to reconstruct suppressed counts.
Selecting a percentage does not also load its denominator's observations.
DataFrame provenance and CSV companions retain the declaration; Excel adds a
Denominator column to the existing Provenance field table only when needed.
An absent declaration stays absent. Conflicting declarations for two aliases of
one physical field raise an error. See [the source qualification and remaining
holds](attendance-sources.md#disability-counts-and-composition-distinct-denominators-and-source-holds)
and the current inventory before selecting a source revision.

The source must contain both selected editions. Each comparison requires the
same grade, school year, subject, student group and criterion. Suppression,
missing values and unavailable entities retain their individual statuses.
Observed zero is numeric. A difference is available when both rates are
observed. The population is the STAAR accountability subset described by
[TEA's TPRS guidance](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/texas-performance-reporting-system).

## Look up names in a dated AskTED directory

The [offline archive reader](spatial.md#archived-administrative-geography)
accepts a pinned receipt and season. It resolves names case-insensitively
within that directory. An ambiguous or suggested name reports its ID
and, where the selected edition has a single usable value, its site city
and administrative county.

Pass other verified directories explicitly as `aliases_from` to search
names observed in those editions as well. Results retain the exact names,
source receipts and record numbers. Repeated occurrences for one ID are
one candidate. A name used by different IDs remains ambiguous.
Place labels come from the selected directory. A historical ID absent
from that directory has no inferred city or county. Resolve names or
cohorts first, then pass the IDs explicitly to `series()` for the desired
performance-report periods.

## Streaming projections and memory

Source selection and provenance discovery remain lazy. Plain selected-column
reads use an owned Parquet reader; explicit Arrow filters and query expressions
use Arrow Dataset. Both executors admit the same pinned artifact and preserve
its values, statuses, field metadata and source identity. A selected entity
cohort first validates the complete identifier column, so this is bounded
local scanning, not a claim of row-selective remote downloading. A Parquet
artifact still requires its full verified download when absent from cache.

Use `iter_batches()` for bounded processing and close its generator when
stopping early. CSV and Excel exports stream; `to_arrow()` and `to_df()` collect
the requested result. Arrow tables and batches retain the canonical receipt in
`schema.metadata[b"teadata_provenance"]`; DataFrames expose that same receipt in
`attrs["teadata_provenance"]`. Exact attached-source selections also identify
the normal parent release. A standalone source has no inferred parent.

The optional `speedups` extra uses the public Arrow C Data interface for flat
primitive conversion on supported CPython wheel targets. The ordinary encoder
remains functional elsewhere. This avoids initializing Pandas for plain native
reads when the accelerator is installed; DataFrame output intentionally uses
Pandas. Installing TEA Data, creating an empty engine and discovering its API
do not acquire the observation corpus.

A matched November 16, 2026 Tertiary ARM64 / Python 3.14.10 measurement used the
same retained 159 release, interpreter and dependency lock for both readers.
Texas, one district, all 1,202 reporting districts, one campus and a three-campus
cohort produced identical row digests over two reads each. Peak process RSS
fell from 352.7 to 285.2 MiB and total fresh-process time from 4.46 to 3.48 seconds.
Small warm-query timings were mixed. These measurements describe that workload;
they do not establish Linux container capacity, concurrent web throughput or
an improvement for every query.
