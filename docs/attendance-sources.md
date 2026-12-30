# Attendance and population sources

Select the source and measurement year before comparing values. TPRS Membership,
PEIMS Enrollment, published attendance/chronic-absence percentages and SOF average
daily attendance equivalents are distinct measures. A report edition or finance
run is not a measurement year. The selected release's catalog records the exact
fields, available scopes and source receipts; no source lookup falls back to an
older nonmissing value.

Both narrowly qualified families below entered the v0.0.154 normal release
and remain attached in v0.0.157 through the shared lazy entity/source machinery.
The current manifest is recorded in [source integration status](source-integration-status.md).
Candidate construction, publisher-source qualification, normal access/export
acceptance, publication and application activation remain separate stages.

## Current population

The published baseline for this extension, v0.0.164, retains 2025–26 TPRS Membership and
Enrollment at district, campus and direct Texas scopes, PEIMS programs for
2022–23 through 2025–26 and ethnicity enrollment for 2018–19 through 2025–26.
The TPRS acquisition contains 9,105 admitted campus reports in 23 partitions;
that coverage is for the selected Student Information reports, not every TPRS
domain. PEIMS ethnicity keeps one row per published group, and overlapping
program counts are not additive. Use the direct program total where offered.

Retained normal-parent checks separately exercised public districts, a charter
district, public and charter campuses, direct Texas, suppressed ethnicity cells
and DataFrame/CSV/Excel/SQL exports. Texas 2025–26 Membership was 5,454,059 and
Enrollment 5,467,642. These are retained-source checks; they do not establish
that every released record was freshly reacquired from TEA.

### Disability counts and composition: distinct denominators and source holds

The v0.0.164 normal release includes six Membership counts: the published disability
total and five primary-disability groups. Intellectual Disabilities groups ID,
learning disability, developmental delay and traumatic brain injury; it is not
an ID-only count. These counts need no percentage denominator. The separate
179-field source contract adds the five published disability-group Membership
percentages. Their denominator is **Total Students with Disabilities in
Membership**, not all students. Its shared source gate replayed all 10,308
retained reports on November 17, 2026. Normal release publication and application
adoption are separate gates; consult the [selected release inventory](source-integration-status.md).
The 168- and 174-field captured contracts remain unchanged.

Total-disability percent and disability Enrollment cells are blank in the
three publisher witnesses; no corresponding observations are manufactured.
CTE dots lack a documented interpretation and stay held. Lagged disciplinary,
mobility, attrition, retention and data-quality cells need their own definitions,
periods and denominators. The retained glossary has inconsistent years in its
discipline and mobility explanations. No silent period correction is applied.
The core projection stops at Mobility; the separate full-report inventory
accounts for all data cells before Class Size without admitting tail measures.
Class Size continues through its existing qualified reader.

On November 17, 2026, the existing producer materialized all 24 retained intakes:
9,105 campuses, 1,202 districts and direct Texas. All 174 fields passed producer
readback; every original field, raw token and status matched the prior Parquet
across 10,308 rows. The six added fields provide 61,848 observations, including
suppressed and unavailable states. No report was downloaded again for that run.
These are checks against frozen publisher extracts, not fresh live verification.
The three independent HTML/XLSX witnesses remain a distinct check.

The full inventory matched all 1,298 data cells in the three retained exports:
476 campus, 548 district and 274 Texas cells. Physical empty XML cells remain
distinct from absent cells and numeric zero. These witnesses contain 79, 78 and
39 explicit empty XML cells, respectively, and no absent data-cell addresses.
That finding describes these named witnesses, not every campus workbook.
The raw HTML/XLSX and download receipts remain authoritative.

A separate November 17, 2026 retained-source census accounted for all
10,308 selected reports (9,105 campus, 1,202 district and one direct Texas
report), covering 4,709,972 physical data cells before Class Size or the actual
campus report endpoint. No new download or numerical admission followed from
that census. Of the campus reports, 301 omit both retention and Class Size,
311 omit only Class Size, and 168 publish Class Size without retention. These
are observed publisher layouts, not failed joins or zero-valued measurements.
Embedded benchmark cells, blanks and measures awaiting separate definitions
remain explicitly held. The existing 179-field projection is unchanged.

```python
from teadata.tprs_student_inventory import inventory_student_report

audit = inventory_student_report(
    retained_html_bytes, scope="district", identifier="227901",
    contract=captured_student_grid,
)
for cell in audit.cells:
    if cell.disposition == "held":
        print(cell.section, cell.label, cell.row, cell.column, cell.raw, cell.reason)
```

Inventory coordinates are one-based parsed HTML table coordinates. Whitespace
normalization follows the existing HTML reader; original bytes retain styling,
merged-cell and whitespace evidence. Inventory is an audit, not another entity
dataset or a shortcut around source qualification. A changed or unrecognized
layout raises an error. No network lookup or fallback year is performed.
Some campus reports end after attrition or retention and do not publish the
later sections; others publish Class Size without retention rows.
For these exact layouts, `unpublished_sections` names the
absent sections and `class_size_boundary_row` is `None`. The reader accepts
only the source's complete disclosure legend and optional publisher footer at
that endpoint. It does not invent retention/class-size cells or interpret the
absence as zero. District/state reports still require their complete layout.

The published normal release and live app remain unchanged until normal-release
integration and app ingestion pass. A source-only candidate is not a selected
normal release. Derived grid and crosswalk references retain their actual
processing receipt through typed local-acquisition edges; they are not publisher
downloads. Invalid reference types now fail before report parsing or staging.

## Named attendance and chronic absence

### Historical TAPR chronic absence

The normal release provides the original TAPR chronic absence rates, counts,
and disclosure tokens through the `{scope}_tapr_dropout_attendance` datasets.
Pass the measurement school year to `DataRelease.series()`. The catalog
identifies the exact report edition, original CSV fields, download receipt,
and each edition's independent named report.

| Measurement school years | TAPR report edition | Scopes |
| --- | --- | --- |
| 2018–19 and 2019–20 | 2020–21 | Texas, ESC, district and campus |
| 2020–21 and 2021–22 | 2022–23 | Texas, ESC, district and campus |
| 2022–23 | 2023–24 | Texas, district and campus |
| 2023–24 | 2024–25 | District and campus |

Chronic absence is the share of K–12 students enrolled for at least ten
days who missed at least ten percent of their enrolled days. The eligible
population comes from the original TAPR report. Attendance rate uses days
present and days in membership and has separate reporting notes. Review
the edition's glossary and TEA remote instruction guidance before drawing
comparisons across school years affected by the pandemic.

The two older downloads use a single code header. The 2023–24 and 2024–25
downloads use descriptive labels and codes. Exports with original headers preserve both
formats and the positions of the selected columns in the original file.
The published populations include all students, seven racial and ethnic
groups, economically disadvantaged students, students receiving special
education services, the edition's English learner group, and the at risk
group. See the year-specific field descriptions for the original labels.

A published rate can remain visible when TEA masks both operands with
`-3`. The library retains that rate, including observed zero, and
leaves both counts suppressed. `-1` is suppressed, a literal period
is inapplicable, and a blank is missing with unresolved publisher meaning.
For 2022–23 ESC chronic absence, TEA supplied two clean downloads on
December 14, 2026 (December 15 UTC). The original November downloads end
with a SAS error and remain excluded from this measure. Each replacement
matches its predecessor through the final data row. The full download and
the chronic absence download agree on all 720 raw cells across 20 regions
and 12 populations. Named reports corroborate 220 rates across 11 groups.
The at risk group appears only in the downloads. Match by field code because
the reports order special education and economic disadvantage differently.

Stage the separate regional supplement with `materialize_tapr_attendance`,
passing `chronic_year=2023, region_only=True`. The default preserves the
original state, district and campus cohort. The 2024 report edition measures
2022–23. Check the [release inventory](source-integration-status.md) before
assuming this supplement is available in a normal release.

The 2024–25 TAPR download contributes its 2023–24 measurement rows.
Replay verifies all 1,208 district and 9,084 campus records, with 11
independent named observations checked at each scope. The all-student
controls are 26.4% for Austin ISD and 24.3% for Austin High School.
The separately qualified TPRS editions supply Texas and ESC for 2023–24
and later periods where available.

[TEA 2020–21 download and masking rules](https://rptsvr1.tea.texas.gov/perfreport/tapr/2021/download/DownloadData.html)
[TEA 2022–23 attendance dictionary](https://rptsvr1.tea.texas.gov/perfreport/tapr/2023/download/ddrop_att.html)
[TEA 2023–24 advanced download](https://rptsvr1.tea.texas.gov/perfreport/tapr/2024/Advance%20Download/download-data-adv.html)
[TEA 2024–25 advanced download](https://rptsvr1.tea.texas.gov/perfreport/tapr/tapr_dd_download.html?year=2025)

### Named TPRS reports

The qualified `tprs_attendance_chronic_absence` source uses TEA's named **2025**
Attendance and Graduation reports, which explicitly publish **2024–25** and
**2023–24** attendance/chronic-absence rows. The similarly named retained bulk
fields for edition 2025 contain the older measurement year; they are not
substitutes for the newer named-report row. A bounded retry of the newer bulk
endpoint still returned the publisher's SAS error.

Each admitted local geography retains the all-students rate and ten subgroups:
African American, Hispanic, White, American Indian, Asian, Pacific Islander,
two or more races, special education, economically disadvantaged and EB/EL.
Neighboring state, region or district benchmark columns remain in the original
report; they are not relabeled as local subgroup observations. Student groups
may overlap. The 2025 edition qualifies direct Texas and all 20 ESC regions.
See [the later district rate attachment](#district-rates-for-school-year-202425)
for the overlap in the 2026 edition. Named campus rates continue to require separate qualification.

Chronic absence describes unduplicated K–12 students enrolled for at least ten
days who were absent at least ten percent of their enrolled days. Attendance
Rate describes days present divided by days in Membership for grades 1–12.
The published percentages are retained; neither numerator nor denominator is
reconstructed. The comprehensive glossary and the report's year-specific
period and legend statements are pinned in the methodology.

The parser distinguishes `*` (suppressed), `-` (no students in the group;
not applicable), `?` (invalid/out-of-range), observed zero and missing source
rows. Unknown or blank source tokens fail admission. Rates use Arrow
`decimal128(4, 1)`, with exact raw tokens and report row/column locators.
Current retained controls include Texas 18.0% and Region 04 17.8% chronic
absence for 2024–25; the adjacent Texas 2023–24 row is 19.0%.

The retained 2025 TAPR `DROP_ATT` files offer an earlier district and campus
series for **2023–24**. An arithmetic audit across all 1,208 district rows
and 9,084 campus rows checked 14 published groups. All 103,114 tuples with
nonnegative numeric fields and a positive denominator reproduced the
published rate to one decimal place. The audit left other tokens untouched.
In 5,899 checked tuples, the numerator or denominator had fractional days.
For example, the retained Austin ISD named report matches the district
bulk codes `DA0AT24N`, `DA0AT24D` and `DA0AT24R` at 9,784,626 days present,
10,719,604.5 membership days and 91.3%.

TEA Data 0.0.190 added the district and campus `AT24` tables for 2023–24.
Version 0.0.191 adds 2022–23 `AT23` at all four scopes and 2023–24 Texas
and ESC tables. All four scopes retain 14 populations, original published
rates, fractional student days, tokens and source record numbers. The
producer verifies both original headers, the original file hash and
rounding from the released operands. Uniform `-1` tuples are suppressed,
uniform blanks are missing, and mixed or unknown tokens stop admission.
Some denominator definitions are absent from the dictionary. These
fields retain their original Days Membership headings.

Named reports independently check 11 rate values per edition and scope.
Separate attendance-only downloads also check all 42 original fields
for each Texas and ESC row. The edition 2024 ESC and edition 2025 Texas
bulk files have a publisher error footer after their final data row.
The reader requires the exact reviewed footer in that position. Each
case is corroborated by the respective attendance-only download.
[2023–24 TAPR masking methodology](https://rptsvr1.tea.texas.gov/perfreport/tapr/2024/masking.html) ·
[2024–25 TAPR masking methodology](https://rptsvr1.tea.texas.gov/perfreport/tapr/2025/masking.html)

Run `teadata.scripts.refresh_attendance tapr` with retained `--store` and
`--witness-store` paths and a new `--output` directory. Add
`--expand-tapr-coverage` for the six additive tables. TAPR and the named
TPRS attendance/chronic-absence source have separate editions and
receipts. The app adopts a library release only with matching serving
artifacts.

### 2020–21 and 2021–22 legacy TAPR attendance

The 2022–23 TAPR edition includes both measurement years. Each year has
one Texas row, 20 ESC rows, 1,209 district and charter district rows and
9,044 campus rows. Use the four existing scope datasets and select the
measurement years explicitly with **2021** and **2022** as ending years.
The numerator is reported days present and the denominator is reported
membership days for grades 1–12. For 2020–21, TEA's reporting guidance
covered remote synchronous and asynchronous attendance. Comparisons
across these school years require attention to those reporting rules.
[2022–23 TAPR glossary](https://rptsvr1.tea.texas.gov/perfreport/tapr/2023/glossary.pdf#page=6) ·
[2020–21 TEA guidance](https://teadev.tea.texas.gov/sites/default/files/covid/SY-2020-21-Attendance-and-Enrollment.pdf)

The publisher's earlier GRAD download uses a single code header. The
native projection keeps 42 attendance values per row and preserves the
original spellings, status and record numbers. Restored-header exports
project those raw columns in their publisher order under one code
header. Provenance identifies the physical column position. Uniform
dot triples denote no membership days and have status `not_applicable`.
Uniform `-1` triples are suppressed and remain distinct from observed
zero and missing values. [2022–23 TAPR masking rules](https://rptsvr1.tea.texas.gov/perfreport/tapr/2023/masking.html)

Select `--tapr-archive-year 2021` or `--tapr-archive-year 2022` when
rebuilding a four-scope child from the retained source store. The
builder verifies the physical GRAD layout and the reviewed publisher
request. The independent named reports checked 88 rates in all.
Other fields in the legacy GRAD download remain source only.

### 2018–19 and 2019–20 legacy TAPR attendance

The 2020–21 TAPR edition reports attendance for both measurement years.
Each year has one Texas row, 20 ESC rows, 1,204 district and charter
district rows and 8,840 campus rows. The 2018–19 rate covers the full
school year. The 2019–20 rate covers attendance through the fourth six-week
period because of COVID-19. These period-specific source notes are included
in the Arrow, pandas, CSV bundle and Excel provenance. [2020–21 TAPR glossary](https://rptsvr1.tea.texas.gov/perfreport/tapr/2021/glossary.pdf#page=6)

The original code-only GRAD files carry 14 populations with 42 attendance
fields per scope and year. The source files preserve `-1` for suppression
when membership is positive and below 900 days. These GRAD files represent
zero membership with uniform dot triples, corresponding to the masking
guide's no-students case. The selected observations keep both raw spellings
distinct from missing values. [2020–21 TAPR masking rules](https://rptsvr1.tea.texas.gov/perfreport/tapr/2021/masking.html)

Rebuild a four-scope child with `--tapr-archive-year 2019` or
`--tapr-archive-year 2020` and the retained source and witness stores.
The packaged 0.0.193 selector includes both children. Select the
measurement ending years explicitly.

```python
series = release.series(
    "state_tapr_dropout_attendance",
    "attendance_all_students_percent",
    scope="state",
    years=(2019, 2020),
)
series.to_csv_bundle("texas-tapr-attendance-2019-2020.zip")
```

### 2012–13 through 2017–18 TAPR attendance

Build a four-scope child for each measurement school year with
`--tapr-archive-year` and an ending year from 2013 through 2018. The
Advanced Data Download uses `PERF` in the 2014–15 edition for 2012–13
and 2013–14 and in the 2016–17 edition for 2014–15 and 2015–16. The
2018–19 edition uses `GRAD` for 2016–17 and 2017–18. The projection
verifies the complete code-only header before reading the 42 attendance
fields for the selected year.
The published statewide rates are 95.8% in 2012–13 and 95.4% in
2017–18. [2014–15 Texas state TAPR](https://rptsvr1.tea.texas.gov/perfreport/tapr/2015/state.pdf) ·
[2018–19 TAPR attendance glossary](https://rptsvr1.tea.texas.gov/perfreport/tapr/2019/glossary.pdf)

These observations cover grades 1–12 and the full school year.
`attendance_lep_percent`, `attendance_lep_days_present` and
`attendance_lep_days_membership` preserve the historical `L0` subgroup
identified as `LEP` in the field dictionaries. TEA labeled it `ELL` in
the 2014–15 and 2016–17 named reports and `EL` in the 2018–19 report.
The typed fields use the measurement-year definitions and have no
`attendance_eb_el_*` aliases. Population comparability with modern EB/EL
remains unassessed. Uniform `-1` triples are suppressed and
uniform dot triples indicate zero membership days. The source exports
preserve the original tokens, column positions and record numbers.

## SOF attendance equivalents

The published November 2025–26 `summary_of_finances_attendance` edition projects
six selected fields from statewide run 47422, **Near Final**. It retains all
1,243 publisher rows in each of `inputs_lpe`, `inputs_dpe`, `outputs_lpe` and
`outputs_dpe`. The rows include charter school districts and other recipients.
Each worksheet retains the run used for each row.

| Field suffix | Meaning | Availability in this source |
| --- | --- | --- |
| `ada_tot_refined` | Refined Average Daily Attendance | 1,236 populated rows and seven missing per input table; 27 observed zeros remain zero. |
| `ada_adj_tot_refined` | General Adjusted Total Refined ADA | All 1,243 input rows are missing. No substitute or zero is supplied. |
| `adj_avg_ada` | The SAS-calculated adjusted ADA for HB 2's Support Staff Retention Allotment under section 48.1581 | A separate output calculation. It is not the missing general adjusted-ADA input. |

Canonical field names retain the worksheet prefix, such as
`inputs_lpe_ada_tot_refined`, `inputs_dpe_ada_tot_refined` and
`outputs_lpe_adj_avg_ada`. LPE and DPE remain different estimates, with original
input codes 2 and 1. A request across physical tables must select separate views;
it does not join or combine estimates implicitly. The unit
`attendance_equivalent` permits fractional funding attendance and is not a
student headcount, staffing FTE or class size.

Original OOXML numeric strings go directly into Decimal and Arrow decimals,
without a float conversion. Input fields use `decimal128(21, 15)` and outputs
`decimal128(23, 17)`. For example, the publisher token
`543.68900000000008` is preserved exactly. Raw tokens, token-specific scale,
original sheet/row/column, row run, school year and estimate basis accompany
the selected values. Overflow, excess scale or an unreviewed token fails.
The full eight-sheet finance candidate is not qualified by these six fields.
Direct state/sector reports are separate observations, not sums reconstructed
from these LEA rows.

The run 47422 dictionary's bytes and independent origin observation are retained.
The new dictionary receipt is explicitly a **local re-observation**. Its original
download time was not recorded, and the later observation time is not presented
as a download time. Original report/download receipts remain separately linked.

### Refined ADA on Summary of Finances line 1

TEA's report dictionaries map line 1 to `ADA_TOT_REFINED`. Use it for the
funding attendance equivalent. Line 2 reports regular program ADA after the
specified FTE deductions. Published TAPR/TPRS attendance rate reports how
often students in grades 1–12 were present in their membership days as a
percentage. October enrollment and membership count students. Apply each
measure to the question it answers. [TEA Summary of Finances](https://tea.texas.gov/about-tea/state-funding/foundation-school-program/summary-finances) ·
[TPRS glossary](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/comprehensive-tprs-glossary.pdf#page=9)

### Which funding revision to use

For new analyses, use the latest qualified report for the **same school year,
scope and estimate basis**. For reproduction, use the cited edition and file
hash. Each workbook has a publication run. Each recipient also has a row run.
Keep both, even when they differ. A newer statewide report cannot supply
new district rows.

The December 29, 2026 review found two newer [TEA workbooks](https://tea.texas.gov/about-tea/state-funding/state-funding).
These are **private preparation options**. They do not change a released series.

| School year | Recipient workbook and dictionary | Same-run statewide Line 1 check |
| --- | --- | --- |
| 2025–26 Near Final | [47660](https://tea.texas.gov/about-tea/state-funding/fy2025-2026-sof-data.xlsx) · [Dictionary](https://tea.texas.gov/about-tea/state-funding/fy2025-2026-sof-data-dictionary-runid-47660.xlsx) | **Hold.** Per sheet, 1,243 rows include seven blanks and 27 zeroes. The LPE sum exceeds [state LPE](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47660&charters=N&format=html) by 302.742. The DPE sum exceeds state NF by 302.630. |
| 2026–27 Preliminary | [47665](https://tea.texas.gov/about-tea/state-funding/fy2026-2027-sof-data.xlsx) · [Dictionary](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/fy2026-2027-sof-data-dictionary-runid-47665.xlsx) | Both sums equal [state LPE and DPE](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47665&charters=N&format=html) at the displayed 4,902,349.344. Each sheet contains 1,229 rows, 24 zeroes and no blanks. |

The later [statewide 47680](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47680&charters=N&format=html)
also reports 4,974,721.635 LPE and 4,977,211.323 Near Final.
Both gaps match the two Line 1 amounts for [Texas School of the Arts, 220814](https://tealprod.tea.state.tx.us/fsp/Reports/CrystalReportViewer.aspx?rpt=6&year=2026&run=47478&cdn=220814&charters=N&format=html)
in row run 47478. This observation cannot establish TEA’s statewide inclusion
rule. Keep the row and both source labels. Do not net out the difference.

To check the latest retained reports for an open funding year, select
the ending year separately for Texas and for recipients. Both lookups
work offline. They identify source evidence, including workbooks on hold.

```python
from teadata.sof_attendance import SOFAttendanceRevision, latest_statewide_line_one

texas = latest_statewide_line_one(2026)
print(texas.run, texas.stage, texas.second_basis, texas.second_raw)
# 47680 Near Final NF 4,977,211.323
print(SOFAttendanceRevision.latest(2026).value)  # 47660
```

Preparation and verification always compare against the workbook's own
run. On a mismatch, inspect `line_1_reconciliation.single_recipient_matches`.
Each entry identifies a recipient whose omission **would** reproduce both
printed totals, with each worksheet's cell and original token. The check
requires both values to be observed, includes reported zeroes and rounds
only after subtracting the full precision value. An empty list means no
single observed pair explains both differences. Even a unique match leaves
the hold in place. The difference is in ADA equivalents and establishes
neither a settlement amount in dollars nor its cause.

Both new input layouts contain 271 columns. The 2025–26 variable listing
omits the five new special education service group columns and eight tier
columns found in the 2026–27 listing. This reader selects only
`ADA_TOT_REFINED` for Line 1 in each input sheet.

**Which estimate?** TEA’s [finance timeline, page 1](https://tea.texas.gov/about-tea/state-funding/foundation-school-program/fsp-hot-topics/state-funding-data-elements-sources-and-timelines-feb2026.pdf#page=1)
calls LPE the Legislative Payment Estimate and DPE the District Planning
Estimate. LPE underlies scheduled payments. DPE reflects updated information
for planning. Both can change within one funding year. Preliminary, Near
Final and Final describe the stage of the report. See [how TEA reconciles
payments with earnings](#attendance-revisions-and-funding-settle-up).

The Variable Listing in both dictionaries above identifies refined ADA on
row 9. Row 88 describes an internal output code, `CALC_FORM_CD`, and
reverses “payment” and “planning” in the two expansions. Preserve that
description verbatim when exporting the dictionary. Use the worksheet and
the published Line 1 column to identify the estimate. Earlier teadata
titles also used “District Payment Estimate”. Keep those citations intact.

**When reports disagree.** For a current lookup, prefer the latest verified
revision for the same entity, measurement year, metric and estimate basis.
Check the printed heading and stage. Keep the earlier revision for a pinned
citation or a comparison with its own workbook. A later publication date
alone cannot resolve a change in definition or an unexplained discrepancy.

For example, in both dictionaries the *Summary of Finance Reports* sheet
maps Line 1 to `ADA_TOT_REFINED` and Line 2 to `ADA_REG_PGM_ACTUAL`.
Yet [San Vicente ISD’s 2025–26 report, run 47660](https://tealprod.tea.state.tx.us/fsp/Reports/CrystalReportViewer.aspx?rpt=6&year=2026&run=47660&cdn=022903&charters=N&format=html)
prints 9.786 on Line 2 under NF. In the same run, `outputs_dpe` row 138
for `022903` has 130 for `ADA_REG_PGM_ACTUAL` and 9.786 for `ADA_REG_PGM`.
Preserve both columns. This example leaves the general Line 2 mapping
unresolved. It does not change Line 1 or explain a payment adjustment.

### Historical release controls

The earlier December input projections use the same field names and retain one
worksheet per estimate basis. The 0.0.199 normal release includes the
original November 2025–26 inputs and the 2026–27 inputs. The revised December
2025–26 workbook remains separately staged under its own source identity.

| Revision | Publisher status | Line 1 coverage per worksheet |
| --- | --- | --- |
| `47422-december-2026` | 2025–26 Near Final | 1,243 rows, seven blank and 27 observed zero. The original November Line 1 tokens agree exactly. 803 source rows moved from run 47223 to 47219. |
| `47562` | 2026–27 Preliminary | 1,229 rows, 23 observed zero. One row carries run 47363. LPE and DPE agree on every Line 1 token in this revision. |

The workbooks each include non-district recipients. Their rosters differ and
the 2026–27 estimates are preliminary. A sum of the worksheets has that
publisher roster and estimate basis. TEA's statewide viewer publishes a
separate total. On December 3, 2026 the workbook sums matched the
independently opened statewide reports for their respective runs to three
decimal places. The same viewer offered newer statewide runs.

| School year | Statewide report | LPE | Near Final or DPE |
| --- | --- | ---: | ---: |
| 2025–26 | [47422 Near Final](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47422&charters=N&format=html) | 4,975,024.377 | 4,970,459.775 |
| 2025–26 | [47639 Near Final](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47639&charters=N&format=html) | 4,974,721.635 | 4,973,033.432 |
| 2026–27 | [47562 Preliminary](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47562&charters=N&format=html) | 4,902,475.781 | 4,902,475.781 |
| 2026–27 | [47605 Preliminary](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47605&charters=N&format=html) | 4,902,349.344 | 4,902,349.344 |

Release 0.0.201 provides the directly reported statewide values in
`summary_of_finances_statewide_workbook_run_lpe`,
`summary_of_finances_statewide_workbook_run_dpe` and
`summary_of_finances_statewide_workbook_run_nf`. Select `refined_ada` with
`scope="state"`. The three corresponding `later_run` datasets preserve
the newer runs as distinct series. LPE is available in both school years.
The 2025–26 statewide viewer labels its second column NF. The 2026–27
viewer labels its second column DPE.

The run-matched LPE and DPE series retain the hash of the exact reporting
entity workbook used for the control. For 2025–26 LPE that is the retained
November workbook from the released district input series. Replay validates
the rendered report's exact run, status, Line 1 text and decimal values.
The observation date describes when the rendered table was captured. A
later statewide run has its own report and has no matching reporting entity
workbook in this release.

The [regional and county ADA workbooks](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/average-daily-attendance-and-wealth-average-daily-attendance)
directly publish area figures through 2025–26. The county workbook uses TEA
county identifiers and contains 253 reported counties.

The newer candidate contracts do not project unrelated allotments. The
2025–26 December I&S DPE discrepancy remains tracked independently in
[financial sources](financial-sources.md). Consult the selected release catalog
to see whether it admits either input projection. The prior November release
and receipts retain their original identities.

## Published county and ESC ADA

`tea_county_published_ada` and `tea_region_published_ada` each expose
`refined_ada` for the 2025–26 school year. The source totals describe
funding recipients as grouped in their published areas. The library preserves
the original workbook tokens and decimal values. Comparison checks at three
decimals reproduce every published area total. All 1,232 jointly disclosed
district and charter detail cells agree with the November district workbook.
Four district workbook zeros have absent area detail cells.

The 253 reporting counties and 20 ESCs each sum at three decimals to the
direct Texas Near Final figure, 4,970,459.775. Loving County is absent.
The district and county workbook and district and region workbook assign
different year labels to the same pair of values for 1,260 districts in
2005–06 and 2006–07. This release admits the qualified 2025–26 observations.
The older assignments need an authoritative historical control.

[TEA county and region workbooks](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/average-daily-attendance-and-wealth-average-daily-attendance) ·
[Texas Near Final run 47422](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47422&charters=N&format=html)

## Preparation, access and export

Use the existing explicit preparation entry point with a retained provenance
store and a new output directory. It never acquires TEA data or publishes:

```sh
uv run --extra scripts python -m teadata.scripts.refresh_attendance sof \
  --store /path/to/provenance --dictionary /path/to/dictionary.xlsx \
  --dictionary-origin /path/to/origin-observation.json --output /path/to/new-sof-child
uv run --extra scripts python -m teadata.scripts.refresh_attendance chronic \
  --store /path/to/provenance --intake /path/to/intake.json \
  --intake-sha256 '<exact intake SHA-256>' --output /path/to/new-attendance-child
```

Add `--sof-latest-year 2026` or `--sof-latest-year 2027` to the SOF command
to inspect the newest retained recipient workbook by school year ending.
Supply the matching workbook, index and original dictionary download receipts
in the store, plus the exact dictionary and origin file. This is offline
selection. An unavailable or held edition never falls back to an older one.
For these new editions, `MATERIALIZATION.json` records the same-run comparison
after rounding the exact sum once to three decimals. A discrepancy preserves
the private output, returns `HOLD_SOF_RECONCILIATION` and exits with code 1.
Agreement alone does not authorize publication.

For fixed replay use `--sof-revision` with `47422`, `47422-december-2026`,
`47562`, `47660` or `47665` instead. Omitting both selectors preserves
the original November workbook default.

The normal enrichment build attaches exact, independently qualified child pins
through `options.native_sources`. These two sources first appeared in the
v0.0.154 parent and remain in v0.0.157; they are absent from v0.0.153. With the
current pinned release selected, use the same lazy `entity.dataset(name)`, dataset
dot path, `observations()` and `series()` planner as other sources. Explicit
unavailable years fail. In 0.0.199 the latest refined ADA year is 2026–27,
chronic absence is 2024–25, and attendance population is 2025–26.
Region sources use their published region
keys; a district entity does not become a region observation.

DataFrames retain Arrow-backed decimals. CSV keeps exact text and uses the
common provenance sidecar; Excel writes Decimal values as text and includes the
Provenance worksheet. SQL callers use a sufficient text destination for portable
exact decimals or a verified native Decimal destination. SQLite NUMERIC/Float
must not silently round the source. Precision and provenance survive the export;
scientific comparability across years still requires source review.

### District rates for school year 2024–25

The named 2025–26 TPRS district reports publish a separately labeled 2024–25
attendance rate row. The native district edition exposes the eleven rates
common to the earlier statewide and regional report. Its measurements retain
one-decimal percentages, printed tokens, original acquisition receipts, and
cell locations. For the one district where TEA reports no data, the result
retains that notice and its row, with a null rate and no rate-column location.
District rates carry no reconstructed membership days or days present.

Admission replays the complete 20-ESC district roster, the original district
HTML, exact prior Texas and ESC benchmarks, and six prior-edition district
controls. The district check compares 55 rate cells and one no-data report.
It is a sampled cross-edition check. The original attachment covers attendance. Its successor adds the same
2024–25 row’s district chronic absence rates. The newer measurement row,
additional G/T group and campus scope are outside both attachments. Use `tprs_attendance_chronic_absence` with district geography
and the measurement year ending in 2025.

The retained 2025–26 district HTML already contains chronic absence. A
December 8, 2026 replay inspected the exact acquisition receipts in the
released district intake. Of 1,202 roster entries, 1,201 contain readable
chronic absence rows for both 2024–25 and 2025–26. One report explicitly says
that no data is available. The published Austin ISD rates in those two rows
are 23.3% and 21.5%. The corresponding A+ Academy rates are 13.8% and 12.1%.
The census checked row and token shape. The 55 chronic absence cells in the
five existing prior-edition controls matched exactly for 2024–25, and the
sixth control reported no data in both editions. TEA's direct Texas report
shows 16.5% for 2025–26. Fresh direct Texas and all 20 ESC reports matched
all 9,608 attendance and chronic absence benchmark cells shown beside the
retained district values in the two years. The direct reports are archived
with acquisition receipts. The historical row passed native leaf replay in the
0.0.209 district attachment. The newer row still requires methodology
and release verification. Source-cited
campus reports also publish the rate, with their own local column and roster.
These observations can use the existing attendance source family.
[Austin ISD report](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_debug=0&_program=perfrept.perfmast.sas&_service=marykay&ccyy=2026&id=227901&lev=D&prgopt=reports%2Ftapr%2Fattendgrad.sas) ·
[Campus report](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_debug=0&_program=perfrept.perfmast.sas&_service=marykay&ccyy=2025&id=101911126&lev=C&prgopt=reports%2Ftapr%2Fattendgrad.sas)

`read_attendance_report(..., edition="2026")` reads the publisher's local
2025–26 and 2024–25 rows, including the additional gifted and talented column.
It checks the entity in the report heading, the local column and benchmark
roles, the exact printed legend, and the measurement year on each row. An
explicit publisher no-data message applies to that report edition. In
particular, a campus excluded from the 2025–26 report can have a 2024–25
observation in the 2024–25 report. Campus release qualification needs coverage
and source evidence for each actual measurement year.

`refresh_attendance current-tprs` prepares the 2025–26 measurement year from
the direct Texas and 20 ESC reports and the full district report roster. It
requires an intake file with `schema_version: 1`, a `direct` map keyed by
`S` and ESC number, a `districts` map keyed by six-digit district number, and
a `rosters` map keyed by ESC. All map values are original acquisition receipt
IDs. Supply `--store`, `--intake`, `--intake-sha256`, and `--output`.

The producer checks the district rows against their printed Texas and ESC
benchmarks in both report periods. Its three output tables contain only
2025–26 values. They carry local published tokens, precise percentages,
suppression statuses, acquisition receipts and source coordinates. The
candidate stage supports technical replay. Scientific admission still needs
the exact measurement year's publisher methodology and comparisons against
the eventual standalone publication.

### Campus attendance for 2024–25 and 2025–26

The 2026 TAPR download extends the campus series through 2024–25.
Select `--tapr-archive-year 2025` for attendance or `--tapr-chronic-year 2025`
for chronic absence with the existing TAPR refresh command. Both selections
are campus only. They preserve the named Texas, ESC and district series.
The 2025–26 campus year still requires named report coverage. Named 2026
TPRS campus reports publish both years. For example, Uplift
Mighty Prep Primary School reports 93.1% in 2024–25 and 93.3% in 2025–26.
`read_attendance_report` accepts the reviewed `dds_report=D3` URL for this
edition and scope. It raises `AttendanceReportUnavailable` for a verified 2026
campus exclusion. That exception describes the report, so the prior report
remains relevant to the earlier measurement year. [Named TEA campus report](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_debug=0&_program=perfrept.perfmast.sas&_service=marykay&ccyy=2026&dds_report=D3&id=057803008&lev=C&prgopt=reports%2Ftapr%2Fattendgrad.sas)

The reader also recognizes TEA's explicit no-data notice for both campus
editions. It checks the publisher heading, entity, period, navigation and
footer before reporting a missing table. Callers can retain the original
notice and source row from `AttendanceReportUnavailable`.

The December 8, 2026 audit found two useful cross-checks for 2024–25. The
2026 campus Distinction Designations download has 9,105 campus IDs and
publishes 7,828 all-students rates under `CA0AT25R`. The exact published
student-day operands reproduce every numeric rate to one decimal. Its
attendance indicator uses a 1,800 membership-day threshold and has
distinction-specific eligibility rules. The TXschools.gov profile export
contains a mix of measurement years. Its 2025–26 profile label alone cannot
date the attendance field. [Accountability data downloads](https://rptsvr1.tea.texas.gov/perfreport/account/acct_download.html?year=2026) ·
[2026 accountability manual, distinction rules](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/2026-accountability-manual-full-8.pdf#page=76) ·
[TXschools.gov profile export](https://txschools.gov/data/profile_tab.json)

Across the 9,084 campus IDs in the 2024–25 TAPR roster, both exports show
the same numeric rate for all 7,720 joint observations. The distinction
download contributes another 108 rates and the profile export another 816.
For the remaining 440 campuses, both rates are absent or blank. Named
TPRS reports can still have data in that group. For example, Coston
Elementary has a published 93.3% for 2024–25 and is absent from both exports.
Keep these downloads as corroboration. Campus intake needs the publisher's
attendance roster for each period, its original disclosure tokens and an
explicit accounting for unavailable reports, including campuses in only one
edition. [Coston Elementary report](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_service=marykay&_debug=0&ccyy=2025&_program=perfrept.perfmast.sas&lev=C&id=003903123&prgopt=reports%2Ftapr%2Fattendgrad.sas)

The offline attendance preparation command accepts a separate
`campus-distinction` family. Its intake names the retained `csv`,
`dictionary` and `methodology` acquisition receipts. Pass the intake SHA-256 using
`--intake-sha256` and use a new output directory. The native candidate keeps
all 9,105 original campus rows, three literal attendance fields, the original
physical row and column coordinates, and 1,277 publisher blank triples.
The 2026 edition identifies the distinction publication. Its attendance
measurement period is 2024–25. The candidate retains the original dictionary
and Chapter 6 of the accountability manual. The scientific check for the
reviewed manifest replays the full CSV and dictionary and verifies the
methodology and provenance chain. The normal library release 0.0.213
includes this edition as `campus_distinction_designations_attendance`.
General campus attendance continues to use TAPR or TPRS. [Distinction designation methodology](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/chapter-6-2026-distinction-designations-1.pdf)

The historical district chronic absence qualification uses the 2024–25
measurement row in the named 2025–26 TPRS edition. It checks the exact
20-ESC district roster of 1,202 IDs and the contemporary Texas and ESC
benchmarks. The five retained prior-edition numeric witnesses agree across
all 55 historical chronic absence cells. One district, 111801, has an
explicit “There is no data for this district” notice in both editions.
Rate tokens, disclosure status and publisher report coordinates remain
attached to the observed measurement. The newer measurement row and the
G/T column are outside this qualification.

### 2026 TAPR bulk download and 2025–26 named reports

The [TEA advanced download](https://rptsvr1.tea.texas.gov/perfreport/tapr/tapr_dd_download.html)
retrieved December 19, 2026 reports **2024–25** attendance and chronic absence
in the 2026 edition. Use the edition to select the source and the year in the
field code to identify the observation. For example, `CA0AT25R` is the
campus attendance rate for all students in 2024–25.

```python
from teadata.teadata_config import load_config

config = load_config()
columns = config.header_records(
    "campus_tapr_dropout_attendance", edition="2026", reader_profile="source"
)
print(next(field for field in columns if field["code"] == "CA0AT25R"))
```

Replace `campus` with `district`, `region` or `state` for the other scopes.
This metadata lookup reads no student observations. The four downloads
cover 9,105 campuses, 1,202 districts, 20 ESCs and Texas. Each contains
174 fact fields, including 12 Gifted & Talented fields across attendance,
chronic absence and the two dropout grade bands. TEA documents 116 fields
in each dictionary. The other 58 retain their exact denominator headers
and a `not_documented` status. The source reader preserves the original
tokens. Source registration alone makes no rates eligible for publication.

Of the 9,105 campus attendance rates for all students, 8,464 are numeric,
234 are suppressed and 407 are blank. The chronic absence counts by
disclosure status are 8,566 numeric, 119 suppressed and 420 blank.
Do not fill suppressed TAPR observations from another report.

The [Texas TPRS report](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_service=marykay&_program=perfrept.perfmast.sas&_debug=0&ccyy=2026&id=S&lev=S&prgopt=reports%2Ftapr%2Fattendgrad.sas)
separately reports 94.1% attendance and 17.1% chronic absence for **2025–26**.
The [TEA glossary](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/2025-26-comprehensive-tapr-glossary.pdf)
defines attendance for grades 1–12 and chronic absence for K–12 students
enrolled at least ten days. Neither percentage represents funding ADA.

The [2026 School Report Card for 057803008](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_service=marykay&_program=perfrept.perfmast.sas&_debug=0&ccyy=2026&lev=C&namenum=057803008&id=057803008&prgopt=reports%2Fsrc%2Fsrc.sas)
reports **2024–25** attendance of 93.1% for the campus, 93.5% for the
district and 93.9% for Texas. The [definitions](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/school-report-card-definitions-2026.pdf#page=2)
specify grades 1–12. This is a check on one report and provides no
2025–26 attendance measurement.

An HTTP 403 during campus acquisition indicates a refused request. Keep
that attempt distinct from a publisher report explicitly stating that no
data are available. The broker stops new requests, drains outstanding
requests and saves a deadline shared across regions in the same store.
A refusal waits at least the configured fallback and honors any longer
valid Retry-After. If deadline persistence fails, stop and check the
store before resuming. Only the prelaunch reservation may have survived.

### Historical Final statewide funding attendance

The Final Statewide Summary of Finances archives provide direct Texas Line 1
refined ADA for each school year from 2012–13 through 2024–25. The source key
`summary_of_finances_statewide_later_run_final` retains TEA's Final heading,
school year, publication run, last update, Excel cell and original download
receipt alongside the run selector. Values use the report's three-decimal
precision. The original binary64 payload stays in the observation context.

Prepare the archived series offline with
`uv run --extra scripts python -m teadata.scripts.refresh_attendance statewide-sof-final --store <retained-provenance> --output <candidate>`.
The edition retains the exact report and selector bytes and links to their
original receipts. The Final statewide publication run can differ from the
district workbook run for the same school year. Use a same-run comparison
when comparing Texas with a district or charter, or show both run labels
explicitly. [TEA Statewide Summary of Finances](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/dashboard?rpt=StatewideSummaryOfFinances&cat=SummaryOfFinance)

### December revision of the 2025–26 named reports

The December 19 private intake has SHA-256
`b53eee6ead85731cd607800a54b114733131ce9d88467e52d21849bf77bd068e`.
The [named TPRS reports](https://rptsvr1.tea.texas.gov/perfreport/tprs/tprs_srch.html)
changed under the same reporting year. The Texas chronic absence rate moved
from 16.5% to 17.1% between downloads. This is a source revision within
one measurement year. The private producer checks the complete control set
for the verified intake and retains the earlier checks for historical replay.
The extra 2026–27 navigation cell on the district no-data page does not
supply an additional observation. District 111801 retains its explicit
no-data status. The intake covers Texas, 20 regions and 1,202 district
records. It confers neither campus coverage nor normal release approval.

Use `teadata.attendance_chronic.definition("2026")` for the current report
layout, including the G/T column. The default remains the 2025 contract
for historical replays. A report can contain two measurement years.
The private 2026 producer selects only the 2025–26 observations and binds
the [2025–26 TAPR glossary, page 6](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/2025-26-comprehensive-tapr-glossary.pdf#page=6)
to each table and its processing record.

Attendance uses days present divided by days in membership for grades 1–12.
Chronic absence uses unduplicated K–12 students enrolled at least ten days
and counts those absent at least 10% of their enrolled days. Both rates
come directly from the reports. Neither uses fall enrollment or funding ADA.

The reviewed December native manifest is
`0e6087f2c8387b3fa336fee9221df069c0fdd47894d018566d7ec65d855f1366`.
The shared verifier replays both measures across 12 populations from the
retained reports. It checks source coordinates and raw tokens alongside
values, including reported zeroes, suppression and not applicable markers.
This scope excludes campuses. Checking this native manifest alone does
not establish inclusion in a normal release or activation in the Explorer.

### Compare the same annual rate across editions

For a new comparison, prefer the latest **annual** observation for the
same entity, measure, population and school year. Preserve each edition
when reproducing a citation. A later report can repeat an earlier year
with a different value. This comparison flags that difference without
changing a release or treating either value as a proven error.

On December 29, the [2026–27 chronic absence report](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_service=marykay&_program=perfrept.perfmast.sas&_debug=0&ccyy=2027&id=S&lev=S&prgopt=reports%2Ftapr%2Fchron_abs.sas)
showed **16.6%** for Texas in 2025–26. The [2025–26 combined report](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_service=marykay&_program=perfrept.perfmast.sas&_debug=0&ccyy=2026&id=S&lev=S&prgopt=reports%2Ftapr%2Fattendgrad.sas)
showed **17.1%** for that same year. [Annual attendance](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_service=marykay&_program=perfrept.perfmast.sas&_debug=0&ccyy=2027&id=S&lev=S&prgopt=reports%2Ftapr%2Fattendgrad.sas)
remained 94.1%. Both standalone reports mark the **2026–27 annual** row
unavailable (`***`). The 12.8% chronic absence and 95.7% attendance figures
cover only the first six weeks of 2026–27.

Use retained HTML bytes and the corresponding original TEA request URLs.
The audit supports Texas (`state`, `S`) and six-digit districts. Supply the
standalone attendance report for `measure="attendance"`.

```python
from teadata.attendance_chronic import compare_annual_reports

cells = compare_annual_reports(
    combined_html, standalone_html, scope="district", identifier="015910",
    measure="chronic_absence", earlier_url=combined_url, latest_url=standalone_url,
)
for cell in cells:
    if cell.changed:
        print(cell.field, cell.measurement_year, cell.latest.raw, cell.earlier.raw)
```

Each reading preserves the edition, URL, content hash, cell coordinates,
raw token, decimal percentage and disclosure status. A later masked or
unavailable observation stays empty. The field names identify library
populations. The [TAPR dictionaries](https://rptsvr1.tea.texas.gov/perfreport/tapr/tapr_dd_download.html?year=2026)
document a different measurement year. The TPRS glossary specifies a
[10-day enrollment minimum for 2025–26](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/comprehensive-tprs-glossary.pdf#page=9)
and a [30-day minimum for 2026–27](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/comprehensive-tprs-glossary.pdf#page=18)
for chronic absence. Both use K–12 and a 10% absence threshold.
The glossary does not say whether the standalone report recalculated
its **prior-year** row. Keep 16.6% as the newer published observation,
preserve 17.1% for the earlier citation and confirm the repeated row’s
denominator and coverage before treating the two as comparable.

### Attendance revisions and funding settle-up

TEA's [six-week submission schedule](https://tea.texas.gov/taa-letters/house-bill-2-implementation-six-week-attendance-reporting)
allows attendance revisions in the summer collection. For 2025–26 it lists
June 18 and July 16, 2026 for submission and resubmission, with incorporation
by September 10 at near-final settle-up. These are scheduled milestones.
The [Office of School Finance guide](https://tea.texas.gov/about-tea/state-funding/state-funding-manuals/settle-up-one-pager.pdf)
explains how TEA reconciles estimated payments with earned aid. Near-final
calculations use updated attendance, property values and tax estimates.
Final calculations incorporate audited tax collections and other changes.
TEA’s [SOF data element timeline, page 1](https://tea.texas.gov/about-tea/state-funding/foundation-school-program/fsp-hot-topics/state-funding-data-elements-sources-and-timelines-feb2026.pdf#page=1)
distinguishes September summer attendance from October and November
Additional Days School Year updates. Final ADA can also reflect extended
year services and flexible school day credit recovery. A scheduled update
cannot identify the cause of a specific revision. Keep the funding year,
run and settlement stage with each SOF amount.
This process alone cannot establish a correction to a TPRS rate.

**Which payment is being reconciled?**

- **State aid.** The [settle-up guide, page 2](https://tea.texas.gov/about-tea/state-funding/state-funding-manuals/settle-up-one-pager.pdf#page=2)
  describes additional aid and recoveries for both districts and charter
  schools. TEA can recover an overpayment from the following fiscal year's
  payments. Keep that cash date separate from the school year that earned
  the aid. For charter funding, see the [October 2026 overview, page 2](https://tea.texas.gov/about-tea/state-funding/state-funding-manuals/charter-fsp-funding-one-pager.pdf#page=2)
  for the statewide tax rate assumption used in Tier Two.
- **Recapture.** The [2025–26 procedures, pages 19–20](https://tea.texas.gov/data-reports/financial-reports/school-finance-reports-and-data/2025-2026-options-and-procedures-for-local-revenue-in-excess-of-entitlement-pass-0.pdf#page=19)
  describe a separate Cost of Recapture Report. For that school year, TEA
  describes the usual near-final report in September 2026 and a final
  report in April 2027 incorporating audited collections. How a district
  settles depends on its option. Neither date identifies a new attendance
  measurement year. The [September 25, 2026 notice](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/2025-2026-near-final-elr-letter.pdf)
  confirms the 2025–26 near-final publication. It uses tax year 2025
  property values and directs districts to the **2025–26 Recapture**
  payment ledger for their balance. The October 15, 2026 payment deadline
  does not move that obligation into the 2026–27 measurement period.
