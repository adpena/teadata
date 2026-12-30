# Entity enrichment sources and years

Start with the [current source integration inventory](source-integration-status.md)
for the packaged release pin, qualified datasets, measurement years, report
editions, scopes and remaining gaps. That page and its immutable machine-readable
inventory are the authority for current coverage; this page explains source
definitions, methodological limits and historical releases.

## Grade membership in the 2025–26 TAPR bulk files

Data release 0.0.223 exposes 55 fields at each of three levels through
the existing series API. Select only the fields you need. For example,

```python
from teadata.release import current_release

grades = current_release().series(
    "district_tapr_student_membership",
    "grade_1_membership_count",
    "grade_1_membership_percent",
    scope="district",
    years=(2026,),
)
districts = grades.to_arrow()
sources = grades.provenance()
```

For Texas or campuses, replace the dataset prefix and scope with
`state` or `campus`. To reproduce the underlying attachment offline,
use `prepare_stud_membership_2026(store, output, include_grades=True)`
in `teadata.native_membership_groups` with the reviewed source store.
The
[TEA Student Information download](https://rptsvr1.tea.texas.gov/perfreport/tapr/tapr_dd_download.html?year=2026)
reports counts and percentages for Texas, districts and campuses. Each
`PET` field refers to membership. A printed zero is an observation. A
missing report row alone cannot establish zero.

Use `grade_1_membership_count` and `grade_1_membership_percent` together.
The prekindergarten breakdown uses ages **3 and under** and **4 and over**.
Those two groups sum to prekindergarten and must be excluded from a sum of
all grades. The builder checks every campus rollup against its operator,
then checks statewide totals against the full campus, district and region
files. It keeps the source percentages, including trailing decimal places,
in the original header export.

Only the [exact reviewed grade child](../teadata/native_membership_groups.py)
has a scientific replay. It checks 566,940 facts against the original files
and 358 cells against independent Student Information reports. The
prekindergarten age bands are checked against the dictionaries and the
printed totals. The single-age reports cannot verify those bands separately.
Rebuilding the files does not confer approval on a different manifest.

## Historical chronic absence

The original TAPR tables cover 2018–19 through 2023–24 for districts
and campuses, 2018–19 through 2022–23 for Texas, and 2018–19 through
2021–22 for ESCs. Select
`chronic_absence_all_students_percent` or a published subgroup to query the
rate. Counts and their individual statuses are available in the same
table. The 2022–23 ESC supplement uses two clean replacement downloads
under separate review. The report edition can lag the measurement period.
[Scope, year, sources and masking rules](attendance-sources.md#historical-tapr-chronic-absence)

## PEIMS October enrollment snapshots

Starting in 2026–27, TEA collects two snapshots. The new PEIMS Fall Enrollment
Submission includes the first Friday in October (October 2, 2026) and separate
grades 7–12 school start window records. The existing PEIMS Fall Submission
retains the last-Friday snapshot (October 30, 2026). Its first submission and
resubmission deadlines are December 10, 2026 and January 21, 2027.
[TEA submission timeline](https://tea2.tea.texas.gov/taa-letters/early-notice-tsds-peims-submission-timeline-changes)

Record the collection and snapshot date alongside the school year. Use the
late-October series when the comparable PEIMS Standard Reports are published.
Keep early-October counts and district snapshots identified by their own
collection, publisher and date.
[PEIMS Student Program Reports](https://rptsvr1.tea.texas.gov/adhocrpt/adspr.html)

## Historical district and Texas special education membership

The reviewed TAPR attachment adds published special education membership
counts and percentages for 2014–15 through 2024–25 at district and direct
Texas scope. All 22 scope and year editions agree with independent TEA
percentages from Snapshot or a named TAPR report. Exact original counts
sum from the district rosters to the separately published Texas count in
all 11 years. The registered projection keeps the publisher column codes,
raw values and receipt lineage. Percentages come from the publisher's
membership field. Explorer delivery depends on the selected release and
index.
[2014–15 TAPR](https://rptsvr1.tea.texas.gov/perfreport/tapr/2015/index.html) ·
[2024–25 TAPR](https://rptsvr1.tea.texas.gov/perfreport/tapr/2025/index.html)

## Historical campus October enrollment

`peims_campus_october_enrollment` provides `total_enrollment_count` for Texas
public school campuses in 2012–13 and 2013–14. The 2013–14 and 2014–15 Texas
School Directories report enrollment from the previous fall, including
students outside membership. The observation year is the fall count year.
Each citation names the later directory edition and the count period.
[2013–14 directory key](https://tealprod.tea.state.tx.us/TEA.AskTED.TSD/TSDfiles/tsd2014/not_tagged/school_list_symbols_and_district_adds.pdf)
[2014–15 directory key](https://tealprod.tea.state.tx.us/TEA.AskTED.TSD/TSDfiles/tsd2015/not_tagged/school_list_symbols_and_district_adds.pdf)

| School year | Historical PEIMS campus rows | Exact matches to an unmasked PEIMS breakdown | Published counts with both controls masked | Directory masks | Absent from directory | Conflicting count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2012–13 | 8,572 | 8,096 | 99 | 307 | 70 | 0 |
| 2013–14 | 8,590 | 8,143 | 90 | 286 | 70 | 1 |

Exact six-digit district and nine-digit campus identifiers keep the measurement
year's roster separate from the later directory. We retain a count only as
printed by TEA and preserve the original dash even when a separate breakdown
has visible counts. The following year's directories contain 818 and 825 IDs
absent from the measurement-year PEIMS reports, respectively. These are outside
the released roster. The 2014–15 directory table has 9,345 distinct campus
IDs, 11 more regular instructional schools and one more DAEP school than
the key's grade-based school-type summary of 9,333. The summary has no
campus IDs. The discrepancy remains unresolved. The released roster is
checked against the archived measurement-year PEIMS reports by campus ID.
For Alpha Academy (`015822002`), the 2014–15 directory
prints zero for fall 2013, while both archived PEIMS breakdowns total 282.
The value remains unavailable with status `invalid`. The source revision
retains the printed zero, PDF page and archived PEIMS controls for audit.
[TEA standard reports](https://rptsvr1.tea.texas.gov/adhocrpt/adste.html)

## District and statewide enrollment by grade (offline review)

Use the same reader for all three scopes. Each request checks one pinned
source for one school year, identified by its ending year.

```python
from teadata.native_campus_grades import screen_enrollment_grades

districts = screen_enrollment_grades(2026, scope="district", store=grade_store)
texas = screen_enrollment_grades(2018, scope="state", store=grade_store)
```

For districts in 2012–13 and 2013–14, pass the historical enrollment
inputs folder as `directory=` in place of `store=`. Those grade files
also inform the historical totals, so agreement checks internal consistency.
Across 14 years, 9,960 district totals matched their disclosed grade sums.
Another 6,964 district records contained masks and were excluded from
summation. Keep missing rows distinct from masked values and published zeros.

For Texas in 2012–13 through 2017–18, the PEIMS CSV repeats the Grade 12
label. Leave those files on hold. Read the current year column of Table 10
on page 27 of each [TEA enrollment report](https://tea.texas.gov/data-reports/school-performance/accountability-research/enrollment-trends),
which labels Grade 12 and All grades separately. Reading these six PDFs
requires Poppler’s `pdftotext`. Later statewide editions
use PEIMS CSVs. All 14 state grade sums agreed with annual totals.
These checks do not admit grade data to a release or the Explorer.

## Campus enrollment by grade (offline review)

[PEIMS Student Enrollment](https://rptsvr1.tea.texas.gov/adhocrpt/adste.html)
offers statewide campus totals grouped by grade. The 2012–13 through 2025–26
CSV files contain 612,420 disclosed counts and 83,483 masked cells.
The original grade labels, tokens and CSV line numbers are retained. An
omitted grade has no row. Never infer its value or reconstruct a masked
count from another report. A school total requires its own source.

```python
from teadata.native_campus_grades import screen_campus_grades

report = screen_campus_grades(2026, store=grade_store)
for cell in report.cells:
    if cell.campus == "211901101":
        print(cell.grade, cell.raw, cell.status, cell.line)
```

Use the retained grade acquisition store from 2014–15 onward. For the
first two school years, supply the October enrollment inputs folder with
`directory=` instead. The reader verifies the selected source revision.
This is a private qualification tool. The release catalog and Explorer
do not yet include this series.

For 2019–20 through 2025–26, 302,546 disclosed campus grade counts agreed
with the corresponding TAPR enrollment counts. The 2025–26 STUD file
confirmed 43,551 counts, including 20 across 17 campuses without a matching
TPRS observation. Another 8,706 PEIMS counts were suppressed. All ten disclosed
differences were in grades 5–12 at Texhoma Elementary (211901101).
The [legislative history](https://capitol.texas.gov/tlodocs/84R/analysis/pdf/HB02593E.pdf)
describes a cross-state schooling arrangement. It does not establish the
reporting rule. Keep the series separate pending publisher clarification.

## Campus TAPR enrollment audit (on hold)

The [TAPR student downloads](https://rptsvr1.tea.texas.gov/perfreport/tapr/tapr_dd_download.html)
for 2019–20 through 2025–26 contain 62,987 campus rows. The offline audit
checked 5,140,879 numeric cells across seven editions. It reads the complete
CPNT inventory one row at a time, including economic disadvantage and special
education. Use the retained CSV and dictionary provenance stores.

```python
from teadata.native_tapr_campus_enrollment import audit_campus_enrollment

audit = audit_campus_enrollment(2026, data=csv_store, dictionaries=dictionary_store)
print(audit.source, audit.numeric_cells, audit.vhs_missing_dots)
print([(field.code, field.description) for field in audit.fields])
```

The December 2026 STUD download contains 9,105 campus records. All 83
enrollment fields matched the dictionary and passed the numeric checks
(755,715 cells). The roster, total enrollment, total membership and eight
program count and percentage pairs matched the 2025–26 TPRS Student
Information reports in [teadata 0.0.219](https://github.com/adpena/teadata/releases/tag/v0.0.219).
This comparison covers at risk, dyslexia, foster care, gifted and talented,
homelessness, military connected, Section 504 and Title I. Preserve the
publisher and source row of each observation. CPNTBILP combines bilingual
and ESL participation and cannot supply separate program percentages.

The 2019–20 career education rate (CPNTVHSP) agrees with the published
grades 9–12 count (CPNTG9XC) for 2,374 campuses. Another 6,492 have zero
students in those grades and a literal dot for the rate. The audit counts
these dots separately. Other pairs use CPNTALLC for the arithmetic check.

This screen cannot establish equivalence to PEIMS or membership. Five
disclosed economic disadvantage counts differed from PEIMS at Texhoma
Elementary (211901101). Keep the findings separate from released observations
pending definition, roster and independent report review. The existing
`screen_campus_enrollment` still returns its original 17 fields.

### Private campus enrollment replay

Use `teadata.native_campus_program_shares.prepare_campus_program_shares`
with retained provenance stores and a new output directory to check the
six STUD editions from 2019–20 through 2024–25. The check runs offline
and requires `pdftotext` for the original campus reports. A missing
receipt, conflicting column, changed campus, invalid token or failed CSV
round trip stops the build before the output is installed.

The candidate keeps the campus enrollment total (CPNTALLC) with nine
count and published percentage pairs. These cover economic disadvantage,
at risk, dyslexia, foster care, gifted and talented, homelessness,
military connection, Section 504 and Title I. In 2020–21 and 2022–23,
the dictionaries alone do not distinguish all membership and enrollment
labels. Check both column groups in the printed reports. For example,
[TEA’s 2019–20 report for Graduation Prep Academy Travis, page 17](https://www.austinisd.org/sites/default/files/dept/cda/docs/campus-tapr/2019-2020/227901025.pdf#page=17)
shows five students with dyslexia under each measure. The published
percentage is 7.9% of 63 students in membership and 7.6% of 66 enrolled.

The original nine pairs cover 53,882 campus years and 484,938 published
percentages in checks against Explorer revision 10. Both counts agreed with PEIMS in 345,254
comparisons. Another 138,475 had no visible disagreement but lacked a
comparable count, including 17,705 Section 504 observations before the
corresponding PEIMS field was available. At least one disclosed count
differed in 1,209 cases. Another 38 PEIMS campus years have no STUD row.
These are comparisons of counts across reports, not errors in published
percentages. Do not infer suppressed cells or combine denominators.
To check all 18 groups in the same pass, set `include_demographic_shares=True`.
This adds seven race and ethnicity groups, emergent bilingual students and
special education. The 37 measures use the same enrollment row and total.
The retained acquisition distinguishes this selection from the original
19 measures even though both use the same source files. The 13 printed
controls use the label “English Learners (EL)” in 2019–20 and “EB Students/EL”
in subsequent years. Graduation Prep Academy Travis reports 17 students,
25.8% of enrollment and 27.0% of membership.

Of the additional 484,938 pairs, 254,268 matched both PEIMS counts and
230,625 lacked a complete comparison. The remaining 45 share five annual
total differences at Texhoma Elementary from 2020–21 through 2024–25.
Four of the nine group counts also differ in each of these five years.
Keep the candidate out of the normal release until the differences are
resolved and scientific review admits the exact revision.

## 2025–26 membership and enrollment reconciliation

Run the membership check on retained [TAPR Student Profile downloads](https://rptsvr1.tea.texas.gov/perfreport/tapr/tapr_dd_download.html?year=2026)
and dictionaries. It reads the December 21 STUD revision without a network
request. The result contains direct Texas counts keyed by TEA suffix.

```python
from teadata.native_membership_groups import audit_stud_membership_2026

counts = audit_stud_membership_2026(store)
assert counts["PETALLC"] == 5_454_059
```

All 11 counts reconcile across Texas, 20 regions, 1,202 districts and
9,105 campuses. For each district, the check also compares its published
counts with those of its own campuses. Percentages are never summed.
This offline check does not admit new editions or qualify individual rates.

To prepare an unpublished candidate, use the same offline store and
a new output path. The store must include the retained November Student
Information reports and the December STUD downloads and dictionaries.

```python
from pathlib import Path
from teadata.native_membership_groups import prepare_stud_membership_2026

manifest = prepare_stud_membership_2026(store, Path("stud-candidate"))
```

The candidate covers 21 membership fields for Texas, 1,202 districts and
9,105 campuses. Eight named controls check local membership values against
individual reports. The 20 regions are reconciliation evidence only.
Original CSV export checks preserve the published codes and tokens.
To verify the reviewed December child, set `STUD` to its directory. A new
build with a different digest needs its own review.

```sh
scripts/check --native-release "$STUD/release.json" \
  --native-pin 2f98f48afc649fad4779a360de701ec2f04cce463892aa491d09e9c717bcb4f9 \
  --source-store "$STUD/provenance"
```

This check replays all 216,468 membership values from the retained sources.
It checks the published percentages, exact tokens, row positions, definitions
and receipt chains, including 168 individual report comparisons. The regional
control compares statewide sums only. Qualification covers membership alone.
Normal release inclusion and Explorer activation are separate steps.

**October enrollment uses a different population.** The statewide STUD
row and [PEIMS Student Program reports](https://rptsvr1.tea.texas.gov/adhocrpt/adspr.html)
both report 5,467,642. A comparison with the 0.0.219 PEIMS counts found
two separate differences.

- The STUD district sum is 41 lower. Texhoma ISD (211901) accounts for
  the entire difference. PEIMS reports 138 and STUD reports 97. The same
  difference appears at Texhoma Elementary (211901101). Count it once.
- STUD campus totals are a further 186 lower. PEIMS includes eight
  additional campuses, one in each affected district. Five of the eight
  totals are suppressed. Roster overlap cannot prove the missing values.

Among shared entities with disclosed counts, foster care differs in 139
districts and 175 campuses. Title I differs in five districts and 11
campuses. Both measures also differ statewide. Keep the published count
and percentage with their own report, year and denominator. Never fill
a masked count or infer a reporting rule from the differences.

## Historical campus October ethnicity

Release 0.0.216 preserves 195,967 observed counts and 80,149 masked cells
from six TEA PEIMS October campus ethnicity reports. Another 88,164 categories
have no printed row. A missing row carries no token or locator. Each reported
category retains the original CSV line and token. Field positions describe
the pivot. In the original CSV, Ethnicity Name and Enrollment by Ethnicity
are columns 8 and 9 through 2015–16 and columns 9 and 10 thereafter.
Grade Group is a campus attribute in the last two reports.

The [input register](../teadata/reference_cases/campus_ethnicity.json)
links the annual reports and methodology. Independent controls use the
0.0.215 campus roster and October totals and the matching district reports.
The checks compare sorted identifiers, 888 fully disclosed campus totals
and 16,419 district categories with fully disclosed campus counts against
frozen fingerprints. They do not estimate suppressed values or publish shares.

Run `uv run python scripts/check_campus_ethnicity.py CACHE CHILD/provenance`
with the retained 0.0.215 control release cache and new attachment evidence
to reconstruct the fingerprints independently. The processing recipe binds
the control release, per-year district report hash, checks and CSV layout.

## County and ESC October enrollment

| Source dataset | Geography | Measurement years | Publisher and method |
| --- | --- | --- | --- |
| `peims_county_october_enrollment` | 253 reporting counties | 2012–13 through 2025–26 | TEA PEIMS Statewide County Totals. Earlier years use the publisher's countywide gender rows. Later years reconcile complete gender and ethnicity tabulations at county and ESC level. |
| `peims_district_october_enrollment` | 1,228 reporting entities in 2012–13 and 1,227 in 2013–14, including 202 open enrollment charters each year | 2012–13 and 2013–14 | TEA PEIMS Statewide District Totals. The published female and male rows supply the total. Complete grade tabulations independently check 862 and 851 reporting entities, respectively. |
| `tea_esc_october_enrollment` | All 20 ESC regions | 2002–03 through 2025–26 | TEA Enrollment in Texas Public Schools, Table 18 in the 2012–13 and 2015–16 editions and Table 22 in the 2025–26 edition. |

Use `DataRelease.series()` with `public_school_enrollment_count` for counties
and ESCs or `total_enrollment_count` for the two district editions. County
codes use Census FIPS. The publisher leaves Loving County unreported. In
2012–13 through 2017–18, the publisher's `/ALL` rows supply the countywide
figures for counties reported in several ESCs. Where every component is published, the grade and ethnicity
tabulations independently match the gender totals. The earlier PEIMS leaves retain
the literal gender values and record numbers, and the district editions also
retain each year's publisher name and charter status. A masked gender cell
leaves the total suppressed for district 133905 in both editions. Counts from
the ESC tables retain the original token, report edition, table, PDF page
and region.

County and ESC series reconcile to TEA's independent statewide enrollment table for
every admitted year. County enrollment and ACS enrollment among county
residents measure separate populations.

To reproduce the earlier county and district editions and direct Texas SOF
values, extract `source-replay-0.0.201.tar.gz` into a new directory and use
the source checkout for the exact release tag.

```sh
uv run --offline python -m teadata.native_geography_enrollment --historical \
  --inputs replay/inputs --output /absolute/path/to/new-child
```

The producer verifies each input against the packaged registry, checks
the original counts, including suppression, and writes a local child.
Building a new child records the current processor and toolchain. The
published child remains the pinned evidence for analyses citing 0.0.201.

[PEIMS Student Enrollment reports](https://rptsvr1.tea.texas.gov/adhocrpt/adste.html) ·
[TEA Enrollment Trends](https://tea.texas.gov/data-reports/school-performance/accountability-research/enrollment-trends)

## Historical economic status

Use the `district_peims_economic_status` and `state_peims_economic_status`
datasets with `DataRelease.series()`. The report covers fall enrollment in
2012–13 and 2013–14. The economically disadvantaged count sums published
counts for free meal eligibility, reduced price meal eligibility and other
economic disadvantage. A component mask suppresses the derived count.
Shares use the same report's disclosed enrollment total. An observed zero
remains an observation. Historical district names, charter status, component
tokens, report rows and the literal masked denominator are retained.

The 2014–15 Economic Status report and PEIMS programs report agree for all
1,123 jointly disclosed district subgroup counts and 1,115 jointly disclosed
district totals. Both statewide observations agree, and TEA's annual enrollment
report independently publishes the early statewide numerators. This comparison
establishes continuity at the source transition. The two reports apply their
own masking, so a distinct report may disclose a different set of cells.

[TEA Economic Status reports](https://rptsvr1.tea.texas.gov/adhocrpt/adstc.html) ·
[TEA annual enrollment report, Table 7](https://tea.texas.gov/data-reports/school-performance/accountability-research/enroll-2014-15.pdf#page=22)

The same [replay archive](https://github.com/adpena/teadata/releases/download/v0.0.202/source-replay-0.0.202.tar.gz)
contains the independent district control, both 2014–15 reports and the
published [county and ESC ADA workbooks](attendance-sources.md#published-county-and-esc-ada).
Extract it into a separate directory and run from the tagged source tree
with Poppler installed.

```sh
uv run --offline python -m teadata.native_enrollment_comparison \
  --inputs /absolute/path/to/replay/inputs --output /absolute/path/to/new-child
```

Registration, acquisition, parsing, semantic qualification, release publication,
query access and application adoption are separate stages. Neither a configured
year nor a successful download establishes qualified coverage. Installing a newer
reader does not change an explicitly pinned historical release. The historical
tracked `.cache` files remain unchanged.

College Credit adds school years **2021–22 through 2025–26** for district,
20 ESC region and direct Texas scopes; there is no campus product. These summer
PEIMS course-credit counts retain service/course and student-group dimensions.
A student can contribute to several course counts, so reported Total rows are
not unique-student participation or annual-graduate readiness. Use the
[College Credit definitions and comparison limits](peims-sources.md#peims-college-credit)
and [release selection](data-releases.md#runtime-and-rollout).

The three educator hiring products add district and reported EPP assignment
rows for **2009–10 through 2025–26**, plus direct Texas counts and ratios for
**2015–16 through 2025–26**. This is the retrospective version 5 district series;
it does not establish each original historical name or definition. Category and
EPP rows stay explicit, with no campus product or inferred institution linkage.
Use the [workforce definitions](educator-workforce-sources.md) and the same lazy
entity dataset namespaces and multi-year observation API. Direct Texas retention
and certification totals are also attached where qualified; the
[current inventory's limits](source-integration-status.md#limits-and-remaining-integration-work)
identify the held retention cohort and certification detail. These workforce
products describe different populations and periods.

PEIMS ethnicity preserves one row per reported group. Use the matching programs
report's direct total rather than reconstructing it from masked categories.
Program counts overlap. District transfer rows preserve direction, reporting
geography, published totals and pair details; they are not campus transfer edges
or TEFA participation. The normal namespace now has the explicit reporting-
district role binding. Preserve direction, partner and total/detail dimensions;
scalar access refuses multiple rows rather than guessing an aggregate.
Inspect each source's roster and limitations before pooling.

## Reading early TAPR student profiles

In the 2012–13 and 2013–14 TAPR student profiles, **Total Students** is
membership from early education through grade 12 on the fall snapshot date.
TEA excluded students served fewer than two hours per day. The same profiles
report counts of members served in special education and members classified as
economically disadvantaged. The latter includes students eligible for free or
reduced-price lunch or other public assistance. The two groups can overlap.
[2012–13 TAPR glossary](https://rptsvr1.tea.texas.gov/perfreport/tapr/2013/glossary.pdf) ·
[2013–14 TAPR glossary](https://rptsvr1.tea.texas.gov/perfreport/tapr/2014/glossary.pdf)

| Texas snapshot | TAPR total membership | Members in special education | Economically disadvantaged members | Statewide public school enrollment in TEA’s historical series |
| --- | ---: | ---: | ---: | ---: |
| October 26, 2012 | 5,058,939 | 431,041 | 3,054,741 | 5,075,840 |
| October 25, 2013 | 5,135,880 | 434,825 | 3,092,125 | 5,151,925 |

For a subgroup’s share of TAPR membership, use the TAPR total in the same row.
For a statewide enrollment trend, use TEA’s published enrollment series.
The membership fields were checked in the statewide district, campus, ESC,
and Texas bulk files against named reports for both years. Release 0.0.195
includes those early TAPR membership counts and retains the statewide
enrollment series introduced in 0.0.194.
[2012–13 TAPR downloads](https://rptsvr1.tea.texas.gov/perfreport/tapr/2013/download/DownloadData.html) ·
[2013–14 TAPR downloads](https://rptsvr1.tea.texas.gov/perfreport/tapr/2014/download/DownloadData.html) ·
[TEA statewide enrollment, Table 2](https://tea.texas.gov/data-reports/school-performance/accountability-research/enroll-2025-26.pdf#page=18)

Release 0.0.215 uses the original special education percentage columns
`SPETSPEP`, `RPETSPEP`, `DPETSPEP` and `CPETSPEP` for 2012–13 and 2013–14.
The source labels the relevant grid Student Enrollment by Program. The
control for each edition checks the local student count and percentage
before the separate teacher rows. These are published TAPR percentages.
For example, Austin ISD in 2012–13 has 8,597 students in special education.
The district file records `10` and the report displays 10.0%. The export
retains the exact CSV token. Earlier releases retain their original columns.

Release 0.0.214 extends campus TAPR published special education
counts to 2014–15 and 2015–16 and published percentages from 2014–15
through 2018–19. Its bulk inputs are the original campus Student
Information files. The named campus report checks use the student
program rows and their published counts and percentages. These percentages
are published TAPR membership fields, distinct from PEIMS October enrollment.
The previously released campus child retains its original fields and receipts.
[2014–15 TAPR](https://rptsvr1.tea.texas.gov/perfreport/tapr/2015/index.html) ·
[2018–19 TAPR](https://rptsvr1.tea.texas.gov/perfreport/tapr/2019/index.html)

## Checking whether a publisher file changed

Use a retained HTTP acquisition receipt to recheck the exact public request
and keep a new receipt. The archive must contain the original receipt and
its provenance closure. List only already reviewed public requests.

```sh
uv run --locked python -m teadata.scripts.refresh_tapr check-revision \
  --store /path/to/provenance --record ORIGINAL_SHA256 \
  --record ANOTHER_ORIGINAL_SHA256 > revision-check.json
```

The report lists the prior and fresh acquisition IDs, download dates, hashes
and sizes in request order. Redirects and unsuccessful responses are reported
without a new acquisition. Exit status 0 means every selection returned the
same bytes. A report with changed bytes or an unavailable response returns 2.
An invalid receipt or unverified original stops the check before requests
are sent. The check never changes the active release.

Treat different bytes as a request to compare source contents. Publisher
pages can change markup without changing the tables. For a TAPR data file,
use the existing `refresh_tapr compare` command with the two reviewed
schemas and receipts before deciding whether affected fields need a new
qualified release.

## Attendance and evaluation additions in the selected release

The following attendance additions entered v0.0.154; the SPP evaluation family
entered v0.0.155. Their current attachment and scope are recorded in the
[selected inventory](source-integration-status.md#qualified-native-coverage).
Standalone qualification, normal-parent composition, publication and application
activation are distinct.
The current work does not imply complete TAPR/TPRS domain coverage.

| Dataset | Actual measurement years | Publisher edition | Attached coverage | Remaining scope |
| --- | --- | --- | --- | --- |
| `summary_of_finances_attendance` | 2025–26 | Run 47422, Near Final | 1,243 LEAs in each of input/output LPE and DPE tables; six exact-decimal attendance fields | Direct state/sector figures remain separate retained reports; no synthesized state total. Other finance fields remain unqualified. |
| `tprs_attendance_chronic_absence` | 2023–24 and 2024–25 | Named report edition 2025 | Direct Texas and all 20 ESC regions; attendance and chronic-absence percentages for 11 published populations | Edition 2026 has a separate district rate attachment for the 2024–25 overlap. |
| `tprs_attendance_chronic_absence` | 2024–25 | Named report edition 2026 | District attendance and chronic absence rates for eleven shared populations and the exact 20-ESC roster | Campus rates and the 2025–26 rate row are separate qualification work. |
| `spp_timely_initial_evaluation` | 2023–24 and 2024–25 | 2025 and 2026, respectively | 1,212 reported districts per edition; consent count, timely count, reported percentage and target flag | No campus or direct Texas product is attached. Rounded percentage and the reported target flag remain separate. |

See the [attendance source contract](attendance-sources.md) for definitions,
precision, missingness and exact acquisition versus observation dates. Enrollment,
Membership and funding attendance equivalents are separate populations and units.

Use `entity.peims_special_education_by_primary_disability` or
`entity.dataset("peims_special_education_by_primary_disability")` for lazy field
discovery and exact-year selection. Historical IDs absent from the current entity
snapshot remain accessible through `release.series(..., ids=[...], years=[...])`;
current names and geometry do not become historical facts. These are October
primary-disability enrollment snapshots, distinct from program enrollment and
TAPR Membership. Older Developmental Delay interpretation remains held; preserved
counts do not establish comparability, diagnoses, service intensity or cost.
The product has district, county, region and state reports; this release attaches
district and direct Texas only, and no campus product is implied.

Staff data retain category and role rows, decimals, observed zeros and missing
values. Select those dimensions explicitly; overlapping categories cannot be
summed as unique staff. See [series exports](enrichment.md#observations-across-school-years)
for CSV, DataFrame and Excel provenance and original-header behavior.

For the current registration-to-release gap, use the dated
[source integration inventory](source-integration-status.md) and its linked
machine-readable edition/scope comparison. An unattached registered ID is not
proof of publisher availability, acquisition or semantic qualification. The
selected catalog's explicit per-field periods control actual observation years.
Metadata-only catalog inspection and comparison do not acquire, qualify or
attach a source.
The table below records the 13 build inputs of the historical
[v0.0.128 entity release](https://github.com/adpena/teadata/releases/tag/v0.0.128),
build `17061ef34da36b4c968e0d162cfeb2ba0dfddd64fe4fd8067a785b3dd2bca685`.
Each selected release's catalog records its own editions, source periods, and provenance.

| Source ID | Use in the entity build | Period in v0.0.128 | Editions in the tracked source configuration |
| --- | --- | --- | --- |
| `accountability` | District and campus population and accountability ratings | Calendar 2025 | 2025 |
| `district_tapr_student_staff_profile` | District student and staff fields | School year 2024–25 | 2024, 2025 |
| `campus_tapr_student_staff_profile` | Campus student and staff fields | School year 2024–25 | 2024, 2025 |
| `campus_tapr_historical_enrollment` | Campus historical enrollment | School year 2014–15 | 2015 |
| `campus_transfer_reports` | Campus transfer edges | School year 2024–25 | 2025 |
| `campus_peims_financials` | Campus financial actuals | Fiscal year 2023–24 | 2024 |
| `campus_planned_closures` | Campus closure overlay | October 3, 2025 snapshot | 2025 |
| `charter_reference` | Charter identity and network reference | September 30, 2025 snapshot | 2025 |
| `all_districts_reference` | District reference | Reference period unknown | 2025 |
| `all_districts_reference2` | Additional district reference | Reference period unknown | 2025 |
| `districts` | District geometry | School year 2025–26 | 2025, 2026 |
| `campuses` | Campus geometry | School year 2024–25 | 2025 |
| `tefa` | Private school finder listings | School year 2026–27 | 2025, 2027 |

A configured edition means the [source configuration](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/teadata/teadata_sources.yaml) defines a reader for that version. Loading this entity release supplies the periods in the third column. The TAPR profile editions `2024` and `2025` refer to school years 2023–24 and 2024–25. Some individual fields measure a different period than the report. Use field metadata when the measurement year matters. Fiscal years, calendar years, and dated reference snapshots keep their own period types.

## Statewide district and campus sources

When TEA publishes statewide district and campus products, each is authoritative
at its own grain. Verify coverage separately against each product's reporting
roster and exact edition, and report any gaps by scope. Use a direct Texas
report for [statewide comparisons](querying.md#compare-a-published-measure-with-texas) when the
measure, population definition, and measurement period match.

### Facility usage: retained normal159 composition

The [2025–26 facility source contract](facility-usage.md) is independently
qualified and attached to the retained normal159 parent. `facility_usage`
preserves 17,763 facility records from 946 submitting districts and 71 status-only
district rows. `facility_usage_submission` retains one proven-consistent
publisher status for each of 1,017 districts. The publisher edition is `2026`;
collection facts use school year 2025–26. The source's construction years and
AskTED reference date remain separate. Area units are `square_feet` and `acres`.

TEA says charter schools are not currently required to report. Missing facility
facts on status-only rows remain null, and a district outside the collection has
no published rows; neither is zero. Exact decimals, raw tokens, row locators and
source category exceptions survive the ordinary namespace and export contracts.
Contact email is excluded from public products. The records do not establish
campus enrollment or additive capacity: correction coverage is unknown,
enrollment mixes source populations, and shared facilities cannot be allocated
to campuses. No corrected series, capacity/utilization aggregate or campus join
is admitted. This family was first published in v0.0.159; its current attachment
is recorded in the [selected inventory](source-integration-status.md#qualified-native-coverage).
Library publication and downstream application adoption remain separate gates.

### Accountability, assessment, readiness and special education

The following gaps are relative to the packaged normal data release 0.0.188.
Publisher routes and availability were checked November 23, 2026. Accountability
editions refer to rating years. STAAR, annual graduate, and PEIMS snapshots use
the measurement period of the selected report and field.

| Family | Queryable coverage in the packaged release | Publisher coverage and backfill |
| --- | --- | --- |
| Academic accountability | Preliminary 2026 entity ratings, reporting roster, and district and campus Student Achievement STAAR, Academic Growth, and Closing the Gaps data tables | The [2013 archive](https://rptsvr1.tea.texas.gov/perfreport/account/2013/) and [2014–17 download forms](https://rptsvr1.tea.texas.gov/perfreport/account/2017/download.html) use the performance indexes. [2018–19](https://rptsvr1.tea.texas.gov/perfreport/account/2018/download.html), [2021](https://rptsvr1.tea.texas.gov/perfreport/account/2021/download.html), [2022](https://rptsvr1.tea.texas.gov/perfreport/account/2022/download.html), and [2023–26](https://rptsvr1.tea.texas.gov/perfreport/account/acct_download.html?year=2026) have edition-specific district and campus products. The 2020 ratings were not issued. 2021 used limited designations, and 2022 applied Senate Bill 1365. Qualify domain data and original rating labels by edition before exposing comparisons. |
| STAAR | 2012–13 through 2025–26 TAPR All Grades for the 13 years with spring testing. Dedicated End-of-Course from 2012–13 through 2016–17 and from 2023–24. Each covers campuses, districts, ESCs and Texas. | [Student Assessment Results](https://tea.texas.gov/assessment-and-accountability/student-assessment-results) and the [TAPR archives](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/texas-academic-performance-reports) distinguish assessment administrations and accountability subsets. Backfill All Grades and End-of-Course separately, then grades, subjects, participation, alternate assessments and student groups. The usual spring 2020 STAAR administrations were canceled. Retain the redesigned assessment boundary and performance standard changes in trend interpretation. |
| CCMR | District and campus accountability annual-graduate tables and direct Texas report totals for the 2018, 2019 and 2021–26 rating editions. The graduate measurement year ends one year before the rating edition. | The [accountability forms starting in 2018](https://rptsvr1.tea.texas.gov/perfreport/account/2018/download.html) offer district and campus CCMR products. Preserve each accountability cohort and the lag of the underlying evidence. The annual graduate TAPR/TPRS criteria, accountability indicator, and Outcomes Bonus each have distinct populations. Earlier component measures remain useful on their own terms. |
| CTE | CTE Status and Programs of Study workbooks from 2020–21 through interim 2024–25. Separate graduate certifications, classes 2017–24, and annual certifications through 2024–25. These workbooks cover Texas, ESCs and districts where qualified. Previous TPRS Membership and PEIMS course tables remain available. | The [TEA CTE Reports](https://tea2.tea.texas.gov/ar/node/11651) publish status and programs of study from 2020–21 through 2024–25, with 2024–25 labeled interim. Their workbooks contain district, ESC region and direct Texas sheets. The same index lists separate industry certification workbooks for graduating classes 2017–24. Course enrollment, program status, CTE membership and certifications have different grains and denominators. |
| Special education programs and services | PEIMS program enrollment from 2014–15 through 2025–26 at campus, district and direct Texas scope. SPP timely initial evaluation at district scope for 2023–24 and 2024–25. | The [PEIMS program report archive](https://rptsvr1.tea.texas.gov/adhocrpt/adspr.html) begins in 2014–15. Its fields can vary by edition. Keep service settings, evaluations, membership and funding in their source populations. |
| Primary disability | PEIMS district, Texas, ESC and county-by-ESC observations for every school year from 2012–13 through 2025–26 | Publishers report October enrollment by primary disability, with county names paired to ESC numbers. Classification changes and masked counts constrain comparisons over time. [TEA Special Education Reports](https://rptsvr1.tea.texas.gov/adhocrpt/adser.html) |

County observations are published county and ESC pairs. The same county
can have several rows in one year. Use the published pair as the key.
Folding pairs into a county total would require separately establishing
the population and disclosure policy. In 2012–13 TEA's CSV includes a
literal zero for developmental delay in each geography row. The HTML
display omits that column. The source preserves those zeros and carries
no claim that the category is comparable to later developmental delay.
Historical Programs retain their distinct field sets, including the CTE
course-based counts published through 2019–20 and Section 504 from 2021–22.

For the 2025–26 CTE Membership source, the exact report
replay covers 1,202 districts and the direct Texas report. The statewide
all-grade rate is 28.8% (1,573,297 of 5,454,059); the grades 9–12 rate is 76.0%
(1,269,697 of 1,671,134). For 97 district grades 9–12 observations with a zero
denominator, the analytical rate is not applicable and the original `0.0%` is
retained. The release supplies all six fields through the existing native
catalog, with district access such as
`district.tprs.at("2025–26").membership_cte_percent` on the selected normal release.
It covers membership at district and direct Texas scopes. Campus results,
programs of study and course participation are separate sources.

#### Source editions, periods and exceptions

- **STAAR.** The historical STAAR2 files retain every original field and
  publisher token. Selected rates matched 16 named HTML reports and 24
  archival PDFs. The registered End-of-Course replay covers 3,960 rates
  across 2017–18, 2018–19, and 2020–21 through 2022–23. It uses one named
  Texas, Region 13, Austin ISD, and Austin High School report per edition.
  The four later editions cover five courses, three standards and 14
  student groups per report. The 2017–18 checks cover 10 groups per report.
  These rates are queryable in the existing STAAR2 leaf under their
  original field codes. The dedicated End-of-Course view with the reviewed
  statewide comparison contract starts in 2023–24. For 2012–13 through 2016–17,
  acquisition added 20 separate STAAR1 files covering Texas, ESCs, districts,
  and campuses. Across 11 student groups, 1,012 selected cells matched the
  named Texas, Region 13, Austin ISD, and Austin High School reports. The
  matched cells include 929 percentages, 45 masking asterisks and 38 dashes.
  The check uses one named PDF report for each scope and year. It covers Algebra I,
  Biology, and U.S. History in 2012–13 and adds English I and II from 2013–14
  through 2016–17. The 2013–14 report uses the labels English I/Reading I and
  English II/Reading II. The 2012–13 English reading and writing tests require
  separate bindings. The checked thresholds were Phase-in 1
  Level II in 2012–13, Phase-in Satisfactory in 2013–14 and 2014–15,
  Level II Satisfactory in 2015–16, and Approaches Grade Level in 2016–17.
  Each year has separate campus and district references that identify the
  selected rate fields. TEA's master references show how to read region and
  Texas field identifiers by replacing the initial district `D`
  with `R` or `S`. The checks use each geography's own published values.
  Version 0.0.187 includes these 20 qualified edition and scope combinations.
  Use the edition-specific thresholds and masking rules for comparisons.
  [2012–13 master reference](https://rptsvr1.tea.texas.gov/perfreport/tapr/2013/download/taprref.html) ·
  [2013–14 master reference](https://rptsvr1.tea.texas.gov/perfreport/tapr/2014/download/taprref.html) ·
  [2014–15 master reference](https://rptsvr1.tea.texas.gov/perfreport/tapr/2015/download/taprref.html) ·
  [2015–16 master reference](https://rptsvr1.tea.texas.gov/perfreport/tapr/2016/download/taprref.html) ·
  [2016–17 master reference](https://rptsvr1.tea.texas.gov/perfreport/tapr/2017/download/taprref.html)

  The 2017–18 PDF replay matched 600
  additional rates across the same four scopes. The 60 Current and Monitored
  English learner cells need a matching source field. TEA assigns that group
  code `D0`. The additional-group STAAR5 downloads at all four scopes have
  `D0` All Grades fields. The checked End-of-Course columns omit `D0`.
  The separate Texas rates-only End-of-Course export contains `DL` for
  English learners, which is a different population.
  [2017–18 TAPR group definitions](https://rptsvr1.tea.texas.gov/perfreport/tapr/2018/download/taprhelp.html) ·
  [Advanced download](https://rptsvr1.tea.texas.gov/perfreport/tapr/2018/download/DownloadData.html) ·
  [Rates-only download](https://rptsvr1.tea.texas.gov/perfreport/tapr/2018/xplore/DownloadSelData.html)

  To retrieve the 2022–23 district Algebra I Approaches rate with the
  original header, select the released STAAR2 leaf and the exact field.
  The archived leaf retains publisher tokens as strings. The named report
  replay binds `-1` to a suppressed display and empty or dot values to
  a dash. This projection leaves those source tokens intact.

  ```python
  from teadata.release import DataRelease

  release = DataRelease(
      "https://github.com/adpena/teadata/releases/download/v0.0.204/release.json",
      expected_sha256="b8bb9dd3db28d9cdecdc8e07c90b46292244b524312ef3069968990831cde376",
  )
  (edition,) = (
      key for child in release.native_sources for key in child.editions
      if key.dataset == "district_tapr_staar_all_grades" and key.edition == "2023"
  )
  rates = release.table(edition).select("dda00aa11s23r")
  austin = rates.query("district_number in @ids", params={"ids": ["227901", "'227901"]}, record=True)
  austin.to_csv_bundle("austin-algebra-i-2023.zip", restore_original_headers=True)
  ```

  The historical middle standard for 2013–14 through
  2016–17 uses students tested in two or more subjects. The 2014–15 Texas
  TAPR PDF and bulk file match at 77% on the first All Subjects threshold.
  The alternate TPRS report gives 74% under its own report identity.
  [TAPR archive](https://rptsvr1.tea.texas.gov/perfreport/tapr/index.html)
- **Accountability.** The 2026 STAAR Performance attachment is the All
  Subjects and RLA source. Academic Growth preserves fractional points and
  Closing the Gaps retains its adjusted test denominators. The 2026 release
  was preliminary at acquisition. The 2019 CCMR files retain fractional
  earned credit, including 3,496.5 for Austin ISD and 401.5 for Austin High
  School. The named reports display 3,497 and 402. Texas has a separate
  report and is not computed by adding district rows. Other acquired
  domain, graduation, distinction and participation files still require
  their own field mappings and named-report checks.
  [2026 data downloads](https://rptsvr1.tea.texas.gov/perfreport/account/acct_download.html?year=2026) ·
  [2019 accountability manual](https://legacycms.tea.texas.gov/system/files/Adopted%202019%20Accountability%20Manual_final.pdf) ·
  [2018 State report](https://rptsvr1.tea.texas.gov/perfreport/account/2018/state.pdf#page=3)
- **Direct Texas CCMR.** The `state_accountability_ccmr` attachment
  covers rating editions 2018, 2019 and 2021–26 at `scope="state"`. Select
  the year the annual graduates finished school, one year before the
  rating edition. The 2020 rating edition is absent. The fields are
  `annual_graduates`, `ccmr_credit_displayed` and `ccmr_percent_reported`.
  Credit keeps the publisher's displayed precision, including 181,168.5
  in the 2018 edition. Percent is the published value. These fields carry
  no guarantee of comparability across accountability rules. The normal
  catalog, Arrow, CSV with provenance, and Excel were checked for this release.
  [2018 Accountability Manual, Chapter 2](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/chapter-2-student-achievement-domain.pdf)
- **CTE.** The workbook attachments retain the source text, raw numeric
  tokens and physical worksheet row. Some Status and Programs of Study
  sheets contain several literal school years. Those editions remain
  accessible by exact edition, with no single measurement year assigned
  to the mixed sheet. Select by the actual `school_year` column. Program
  code meanings can change by edition. The 2024–25 interim sheets omit
  graduate columns. Counts and rate glyphs retain their published tokens
  without inferred masking semantics.
- **Certification.** Annual grade 9–12 and graduate certifications are
  separate datasets. The 2016–17 and 2017–18 annual workbooks cover graduates
  only. The combined retrospective publication has its own first-earned
  category dimension and an open-ended prior-year category. The 2023–24
  annual Region sheet is held because row 2 lacks an ESC. Texas and district
  sheets are available for that edition. The 2025–26 annual workbook has
  5 Texas, 55 ESC and 34 district keys with repeated certification and tier
  rows. Its original values are preserved for reconciliation. The edition
  remains outside the analytical catalog.
  [TEA CTE Reports](https://tea.texas.gov/student-readiness-and-high-school/college-career-and-military-prep/career-and-technical-education/cte-reports) ·
  [2025–26 certification workbook](https://tea.texas.gov/student-readiness-and-high-school/college-career-and-military-prep/career-and-technical-education/sy2025-26-industry-based-certifications-earned.xlsx)

To open a mixed-period workbook, select its exact key from
`release.catalog_inventory()["editions"]`. The worksheet key and the
original year remain separate.

```python
from pyarrow.dataset import field
from teadata.dataset_metadata import EditionKey
from teadata.release import current_release

release = current_release()
entry, = (
    row for row in release.catalog_inventory()["editions"]
    if (row["dataset"], row["edition"], row["scope"])
    == ("cte_programs_of_study", "2025", "district")
)
edition = EditionKey.from_dict({key: entry[key] for key in EditionKey.__dataclass_fields__})
records = release.table(edition).where(
    (field("school_year") == "2024-2025") & (field("district_number") == "'227901")
)
records.to_csv("austin-programs-of-study.csv", restore_original_headers=True)
```

The retained acquisition records bind the download URLs or form controls,
retrieval time and payload hash. Each catalog attachment is bound to the original acquisition and the exact evidence applied in its verification. The coverage table describes the fields and editions available in the packaged release.

### Historical archive routes

The historical backfill targets all 14 school years from 2012–13 through
2025–26. Track each source family and geography separately for every year.
An archive listing establishes publisher availability. Retained files,
field qualification, and query availability are separate stages.
Consult the selected release's catalog for queryable editions and fields.

| Source | Publisher archive and example editions | Published scopes and limits |
| --- | --- | --- |
| TAPR | [TEA's TAPR archive](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/texas-academic-performance-reports) lists every edition from 2012–13 through 2024–25 and schedules the formal 2025–26 edition for December 2026. | Prefer statewide district and campus files, ESC regions, and direct Texas tables where offered. Use each edition's data element reference and masking instructions. Keep rolling TPRS observations separate from the formal TAPR edition. |
| Historical TPRS | [TPRS archive](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/texas-performance-reporting-system-archives) lists editions starting in 2012–13 | District, campus, region, and Texas reports. Check domain and bulk availability for each edition independently of TAPR. |
| PEIMS standard reports | [TEA product index](https://tea.texas.gov/data-reports/student-data/standard-reports/peims-standard-reports) lists years separately for each product. See the [primary-disability series](data-releases.md#peims-primary-disability-counts) for one historical example. | Enrollment and programs have campus, district, and Texas products. The primary-disability series has district, county, region, and Texas scope. |
| Accountability | [2013](https://rptsvr1.tea.texas.gov/perfreport/account/2013/) and [2014](https://rptsvr1.tea.texas.gov/perfreport/account/2014/) final ratings, manuals, and data download links | District and campus ratings, with separate region and Texas summaries. Calendar-year systems and rating scales can change. |
| Longitudinal graduation and annual leavers | [TEA's completion, graduation and dropout data index](https://tea.texas.gov/data-reports/school-performance/accountability-research/completion-graduation-and-dropout/completion-graduation-and-dropout-data) | Four-, five-, and six-year graduation are separate longitudinal cohorts and follow-up windows. Annual leavers and annual graduates describe separate reporting populations. Check the annual archive for campus, district, county, ESC, and direct Texas routes. |
| Student grade-level retention | [TEA's grade-level retention data index](https://tea.texas.gov/data-reports/school-performance/accountability-research/grade-level-retention/grade-level-retention-data-search) | Compare spring grade with the following fall. The denominator includes students who return or graduate. Bulk campus, district and, where offered, county files are separate from printed Texas and ESC reports. |
| PEIMS financial actuals and budgets | District and charter [single-file archives](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/peims-single-file-financial-data-downloads) include both years. The [financial reports index](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/peims-financial-standard-reports) also lists both years of campus actuals. | District and charter account files are separate populations. The historical reports organized by campus require a district selection. Retain direct Texas figures from their own published reports. See [financial sources](financial-sources.md). |
| Summary of Finances | Verified [School District State Aid Reports](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/) district and charter downloads for 2012–13 and 2013–14 | These summaries are direct statewide totals for separate sectors. TEA also offers individual district and charter reports. Keep the run-list date, workbook update date, run, status, and any row-level run IDs separately. |
| Geography | [TEA's ArcGIS archive](https://schoolsdata2-db440-tea-texas.opendata.arcgis.com/) and historical locator layers for [2012–13](https://schoolsdata2-tea-texas.opendata.arcgis.com/datasets/school2012) and [2013–14](https://schoolsdata2-tea-texas.opendata.arcgis.com/datasets/school2013) | Campus points and district polygons have separate vintages. Preserve records with absent coordinates and investigate duplicate campus identifiers before using points for joins. Establish historical polygon coverage independently. |
| Discipline and transfers | [Discipline summary archive](https://tea.texas.gov/data-reports/student-data/discipline-data-products/discipline-reports) and [district transfer reports](https://rptsvr1.tea.texas.gov/adhocrpt/Standard_Reports/Transfer_Reports/district_transfer_report.html) reach the starting years | Discipline offers statewide district, campus, and Texas downloads. TEA documents [statewide campus transfer CSVs](https://rptsvr1.tea.texas.gov/adhocrpt/Standard_Reports/About/about_transfer_reports.html) beginning in 2020–21. |
| Educator workforce | [TEA educator reports](https://tea.texas.gov/data-reports/educator-data/educator-reports-and-data) and [version 5 hiring workbooks](https://tea4avcastro.tea.state.tx.us/oess/edrs/regional-dashboards/) | The local hiring producer supports district totals and reported EPP detail from 2009–10 through 2025–26, and direct Texas observations from 2015–16 through 2025–26. The local statewide continuous retention candidate covers first-teaching cohorts 2013–14 through 2024–25 by demographics and gender, and by preparation route except 2017–18. Pathway-at-entry retention, employed certification and newly certified supply have separate qualification gaps. [Educator workforce coverage](educator-workforce-sources.md) |

For TAPR, use the master reference for file codes, the report dictionary to
locate printed cells, the glossary for the measure and population, and the
masking guide for the table's published tokens. The old Profile masking
guides use `-2` for values outside a reasonable range. Performance and
advanced count downloads have separate rules.

| Edition | Field and report references | Definitions and disclosure |
| --- | --- | --- |
| 2012–13 TAPR | [Master reference](https://rptsvr1.tea.texas.gov/perfreport/tapr/2013/xplore/taprref.html) · [Report dictionary](https://rptsvr1.tea.texas.gov/perfreport/tapr/2013/datadict.pdf) | [Glossary](https://rptsvr1.tea.texas.gov/perfreport/tapr/2013/glossary.pdf) · [Masking guide](https://rptsvr1.tea.texas.gov/perfreport/tapr/2013/masking.html) |
| 2013–14 TAPR | [Master reference](https://rptsvr1.tea.texas.gov/perfreport/tapr/2014/xplore/taprref.html) · [Report dictionary](https://rptsvr1.tea.texas.gov/perfreport/tapr/2014/datadict.pdf) | [Glossary](https://rptsvr1.tea.texas.gov/perfreport/tapr/2014/glossary.pdf) · [Masking guide](https://rptsvr1.tea.texas.gov/perfreport/tapr/2014/masking.html) |
| 2024–25 TAPR | [Edition index](https://rptsvr1.tea.texas.gov/perfreport/tapr/2025/index.html) · [Bulk download selector](https://rptsvr1.tea.texas.gov/perfreport/tapr/tapr_dd_download.html?year=2025) | [Glossary](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/2024-25-comprehensive-tapr-glossary-0.pdf) · [Masking guide](https://rptsvr1.tea.texas.gov/perfreport/tapr/2025/masking.html) |
| 2025–26 TPRS observations | [2026–27 user guide and publication schedule](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/tprs-user-guide-2026.pdf) | [Comprehensive glossary](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/comprehensive-tprs-glossary.pdf) and the disclosure legend on the exact report. |

The 2025–26 TPRS Graduation Profile measures **2024–25 annual graduates**.
The named-report intake reader verifies the selected geography and keeps
the displayed benchmark cells separate from the local count and percent.
The campus display includes district and Texas benchmark counts. The
district display includes Texas counts and percents. The direct Texas
report provides the statewide observation. The report legend identifies
`-` as no students in the group and `?` as a value outside a reasonable
range. The reader preserves both raw tokens and keeps them distinct from
an observed zero. [Named Texas report](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_service=marykay&_program=perfrept.perfmast.sas&_debug=0&ccyy=2026&id=S&lev=S&prgopt=reports%2Ftapr%2Fgradprofile.sas)

The named layout has been checked against selected campus, district and
Texas reports. Statewide intake and release activation remain open. The
linked Excel reports in the checked sample declare a worksheet range
that omits the final CTE Completers row. TEA's separate Annual Leavers
report publishes 400,377 graduate records and warns that students can
appear more than once. TPRS prints 400,365 annual graduates. Keep the
two source totals separate. Neither is the four-year longitudinal
graduation count. [Annual Leavers state report](https://rptsvr1.tea.texas.gov/acctres/leavers/2425/state.html) · [Class of 2025 graduation definitions](research-graduation.md)

PEIMS [submission standards](https://tea.texas.gov/data-reports/data-submission/peims/peims-data-standards/peims-data-standards)
document input elements and codes. Public aggregate products have their own
definitions and disclosure rules, such as the [primary-disability report criteria](https://rptsvr1.tea.texas.gov/adhocrpt/Standard_Reports/About/abtspeced.html)
and the legend on each report. The [PEIMS financial file dictionary](financial-sources.md)
documents a separate layout for account data.

Keep school years, measurement periods, and publication editions distinct.
Check keys against each edition's own roster, including entities without
geometry. Verify units, masking, and comparability at the field level before
binding a historical series. Use publisher Texas observations where available.
The 2020–21 through 2022–23 regional TAPR Profile downloads spell ESC codes
with a leading apostrophe. The reader keeps that spelling in source tables
and CSV exports. It uses the two-digit code when validating keys and rejects
duplicate codes even when their source spellings differ.

In the 2024–25 Student Information report, mobility, student attrition, and
disciplinary placements describe 2023–24. Campus and district metadata record
that period for the reviewed count and percent fields. The
[annual attrition workbook](https://tea.texas.gov/data-reports/school-performance/accountability-research/completion-graduation-and-dropout/2023-24-annual-attrition-rates_0.xlsx)
independently corroborates the reviewed direct Texas count (765,408) and rate
(18.0%). It measures whether eligible students enrolled in fall 2023–24
returned to the same campus in fall 2024–25; a student can stay in the same
district and count as a nonreturner. The TAPR glossary prose names the prior
fall interval. The workbook and the exact report observations support the
2023–24 binding; their reporting rosters and disclosure tokens are separate.
The [2024–25 TAPR Staff Information glossary, page 37](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/2024-25-comprehensive-tapr-glossary-0.pdf#page=37)
defines teacher turnover against fall 2023–24 teacher FTE, with fall 2024–25
as the comparison. Teachers who stay employed by the district in a
non-teaching role can count toward turnover. The report does not show
this measure at campus level. The denominator is separate from the
fall 2024–25 total teacher FTE. Average actual salary covers regular
duties; supplemental pay is outside the measure. Retain the printed
rate alongside its published numerator and denominator, whose displayed
precision can differ.

The separate 2024–25 campus and district Staff Information source editions
carry explicit periods and units for teacher FTE, average teacher experience,
average regular-duty salary, and students per teacher FTE. The district
edition also binds the published turnover percentage. Independent TEA
reports for Hitchcock ISD and Crosby Middle verify the selected columns.
Other fields retain their raw publisher tokens and unknown measurement
periods. Read these editions explicitly for source analysis.
[Hitchcock ISD Staff Information](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_debug=0&_program=perfrept.perfmast.sas&_service=marykay&ccyy=2025&id=084908&lev=D&prgopt=reports%2Ftapr%2Fstaff.sas)
· [Crosby Middle Staff Information](https://rptsvr1.tea.texas.gov/cgi/sas/broker?_debug=0&_program=perfrept.perfmast.sas&_service=marykay&ccyy=2025&id=084908042&lev=C&prgopt=reports%2Ftapr%2Fstaff.sas)

The 2024–25 regional Student Information and regional and statewide Staff
Information source profiles retain the original two-header CSVs and exact
publisher dictionaries. Each regional file has all 20 ESC identifiers. The
regional Student profile binds 2024–25 Membership and Enrollment totals,
race counts and percentages, and special education counts and percentages.
Total mobility and attrition use 2023–24. All 38 selected fields match the
separate TEA Student Information reports for ESCs 06 and 16. The annual
attrition workbook also matches both attrition fields for all 20 ESCs.
A campus change within the same region can count as attrition. Regional
values use TEA's own regional reporting population.

Direct Texas Student Information also has a reviewed 2023–24 edition.
It retains all 240 source columns and binds 76 measures to their exact
periods. Mobility, disciplinary placements and attrition describe 2022–23.
The disciplinary placements display includes DAEP and JJAEP. Attrition
observes return to the same campus in fall 2023–24. The annual attrition
workbook corroborates the published count and rate. The linked masking
guide has a 2022–23 page title and 2023–24 body. The raw source has no
table-wide value policy. [TEA 2023–24 reports and references](https://rptsvr1.tea.texas.gov/perfreport/tapr/2024/index.html).

The statewide Staff file is one direct Texas observation. Regional and statewide
Staff bind the 2024–25 school year and published units for teacher FTE, average
professional experience, average regular-duty salary, students per teacher
FTE, and teacher turnover. The five values match separate TEA Staff reports
for direct Texas and ESCs 06 and 16. Each observation keeps its publisher
scope and raw CSV token. The turnover rate uses the fall 2023–24 baseline and
fall 2024–25 comparison. The remaining fields have unbound semantics, and
these source profiles carry no table-wide value policy. Campus and district
enrichment use their separately configured inputs.
[TEA TAPR data download](https://rptsvr1.tea.texas.gov/perfreport/tapr/tapr_dd_download.html?year=2025)

## Published 2026 entity snapshot

The historical [v0.0.136 entity snapshot](data-releases.md#2026-entity-snapshot-and-tprs-student-data)
updates `accountability` to calendar 2026 preliminary ratings and
`campus_transfer_reports` to school year 2025–26. The other 11 resolved inputs,
including both 2024–25 TAPR student and staff profiles, retain their source
artifacts. The scalar verifier checks four rating witnesses and selected
2025 TAPR witnesses. The separate [transfer edge readback](https://github.com/adpena/teadata/releases/download/v0.0.136/ENTITY_READBACK.json)
reports observed and suppressed edge counts. The manifest pins the preparation and
original CSV receipt. The entity build receipt records pending broader source review.
See [TEA's preliminary accountability release](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/2026-accountability-rating-system).

The v0.0.136 snapshot also pins a 2025–26 TPRS Membership and Enrollment
attachment with 168 reviewed fields per scope for 1,202 reporting districts
and one direct Texas report. It has no campus edition. Query its fields by
[school year](querying.md#school-years-and-source-editions). The attachment
leaves the entity snapshot's TAPR fields at their original periods.

## Results Driven Accountability

The explicit `teadata.rda` reader covers the 2024 and 2025 Results Driven
Accountability Indicator 1 STAAR passing-rate files for bilingual education,
other special populations, and special education. The reader requires the
matching original district CSV. It checks the publisher bytes before reading
and returns one Arrow row per district and subject.

```python
from teadata.rda import rda_indicator1_metadata, read_rda_indicator1

source = rda_indicator1_metadata(2025, "04")
district_rates = read_rda_indicator1("2025-D-04-original.csv", edition=2025, area="04")
texas_mathematics = source["fields"][0]["direct_texas"]
```

The metadata supplies the district download controls, data dictionary,
technical appendix, masking rules, and direct Texas report. Texas values
come from the matching state report. District single-year rates and pooled
multi-year rates occupy separate columns. Where TEA reports only a pooled
rate, the single-year value remains absent even when the current numerator
and denominator are visible. The raw publisher token, disclosure status,
and field code remain available. A null raw pooled value indicates an
omitted column, while a literal period indicates an available column with
no pooled rate on that row.

Build a local native candidate for the 2025 special-education area from the
retained provenance store and Poppler's `pdftotext`.

```sh
uv run --locked python -m teadata.scripts.refresh_rda_indicator1 \
  --store "$TEADATA_PROVENANCE_DIR" --output "$RDA_CANDIDATE_DIR"
```

The candidate has a district table with 1,208 publisher rows and a Texas
table with four subjects. Open its `release.json` using the manifest hash
in `MATERIALIZATION.json`. Select the exact district or state `EditionKey`
from `DataRelease.catalog.editions()`. The district leaf contains 18
selected source columns in the original CSV order, including literal
district and ESC codes. Its exports accept `restore_original_headers=True`
for the original CSV code row. The separate Texas leaf retains the printed
rates and comma-formatted counts from page 5 of the state PDF. The native
leaves carry raw values. Use `read_rda_indicator1()` for typed values and
disclosure statuses. Pooled rates have an unresolved measurement window.

[TEA district data and dictionaries](https://rptsvr1.tea.texas.gov/pbm/download.html) ·
[TEA state reports](https://tea.texas.gov/assessment-and-accountability/monitoring-and-interventions/rda/rda-state-reports/rda-state-reports)

## Educator hiring

The local native producer registers `educator_district_new_hires` from
dashboard version `5` and `educator_state_new_hires` from the separate
`2026-04` workbook. `educator_district_new_hires_by_epp` holds the separate
version 5 workbook's district detail. District measurement years run from 2009–10 through 2025–26;
direct Texas observations begin in 2015–16. The default producer selection
remains 2025–26. `--all-years` includes every available year for each scope,
and repeated `--school-year` selects ending years explicitly. An earlier
selection builds district tables and records Texas as unavailable for those
years; it does not fabricate or backfill a state observation.
The district table has one row per district, year and published category.
It includes charters in the publisher's reporting roster. The state table
holds one direct Texas observation with nine category counts, their
fractional ratios and the statewide total. The producer checks every
district category sum against that report where it is available.

```sh
uv run --locked python -m teadata.scripts.refresh_educator_hiring \
  --store "$TEADATA_PROVENANCE_DIR" --output "$EDUCATOR_HIRING_CANDIDATE_DIR"
# Or select all available history in a different, new directory:
uv run --locked python -m teadata.scripts.refresh_educator_hiring \
  --store "$TEADATA_PROVENANCE_DIR" --output "$EDUCATOR_HIRING_HISTORY_DIR" --all-years
```

Open the candidate's `release.json` as a `DataRelease` and select its
measurement year explicitly.

```python
district_hires = release.observations(
    "educator_district_new_hires", "new_hires_count",
    school_year=2026, scope="district",
).to_df()
texas_hires = release.observations(
    "educator_state_new_hires", "total_new_hires_count",
    school_year=2026, scope="state",
).to_df()
available = release.observation_years(
    "educator_district_new_hires", "new_hires_count", scope="district",
)
historical_hires = release.observations(
    "educator_district_new_hires", "new_hires_count",
    school_year=2013, scope="district",
).to_df()
```

Available years reflect the selected release, not every year in the original
workbook. Omitting `school_year` chooses the latest shared measurement year
for the requested fields and scope. An unavailable year raises an error with
the available years. Discovery and planning read metadata; materialization
reads the selected local Parquet leaf. Installation does not fetch this
history automatically, and this producer performs no network requests.

Every year, the separate EPP-disaggregated workbook must have exactly the same district/year/category
keys and grouped counts, including explicit zero keys. This establishes
cross-product consistency; both products may share upstream processing.
For 2015–16 onward, every primary district category sum is also compared with
its direct Texas count and published fraction.
Neither that check nor a sum of district counts establishes an independently
published Texas observation for an unavailable year. EPP detail is queryable
at its reported five-field grain. See [educator workforce source notes](educator-workforce-sources.md)
for its worksheet, dictionary gaps, query example, and interpretation limits.

The report edition is distinct from each table's measurement year. The whole
workbook has no single measurement period, so that source-level period is
unknown; each fact's reviewed table period is explicit. Historical tables
retain their publisher's reporting IDs, names and row coordinates, including
districts absent from the latest reporting roster. The 2026 table identities
remain unchanged. This is the retrospective version 5 history; it does not
reconstruct what the publisher originally reported in each historical year.
Some historical rows have a valid district ID and count but a literal blank
district name. Preserve that blank; do not substitute a present-day name.
CSV and DataFrame outputs retain the empty string; Excel displays an empty
text cell, which some spreadsheet readers return as `None`.

Counts preserve integer types, source values, disclosure status and Excel
row coordinates. State ratios retain the publisher's fractions with
unit `ratio`. For example, 0.10025823404158928 represents approximately
10.0258 percent. Source-table exports preserve the raw fraction text.
Excel also writes a fraction as text when its numeric cells would lose
precision. An absent district/category row remains absent.
CSV includes selected fields and their raw/status support; retain the separate
`view.provenance().to_dict()` descriptor with the CSV for its source bindings,
references, notes and release identity. Excel embeds a Provenance worksheet.
The original-header export option remains restricted to its explicitly
supported raw-source families; it is not yet enabled for these typed hiring
tables.

The categories describe certification or entry pathway at hire. They include
re-entering teachers and teachers previously working part-time. Preparation
route, EPP supply and statewide continuous teacher retention have separate
definitions. TEA's regional dashboard history attributes its changes to
certification date logic, the 0.5 FTE threshold and the part-time pathway
to version 4 (March 2025). Version 5 adds 2025–26. This history applies
to the regional dashboard; the state workbook was issued separately.
Historical products require their release and revision identities.

The linked regional documentation workbook is dated January 2023 and the
business-rules PDF April 2025. Their definitions are retained with those
dates and their documented gaps. A link from the current dashboard does
not establish that an older document describes every current field.
[TEA hiring methodology and version history](https://tea4avcastro.tea.state.tx.us/oess/edrs/regional-dashboards/)

## Separately published source tables

A native source release holds a verified table with its original row keys,
source revision and field definitions. You can query and export it directly
through `DataRelease`. Historical normal release v0.0.158 attached the families
listed in its [frozen inventory](source-integration-status-0.0.158.json).
See the [current selected inventory](source-integration-status.md#qualified-native-coverage)
for today's attached families and shared lazy entity namespaces; other standalone
source tables remain separate. Publishing a standalone table does not attach it
to the selected normal release. Installing the wheel supplies its pinned default
selector; it does not download the corpus or update an existing app deployment. See [published TAPR and TPRS supplements](data-releases.md#tapr-and-tprs-supplements)
and [annual dropout](research-annual-dropout.md) for source-specific access.

Annual dropout is available for school year 2024–25 across campus, district, county, region, and Texas. A campus or district can have several rows for the same school year, distinguished by grade span and calculation variant. Its published values are raw tokens.

The attached [PEIMS primary-disability sources](data-releases.md#peims-primary-disability-counts)
cover districts and Texas for 2012–13 through 2025–26 in the selected normal
release. Four historical editions include a separate same-year TEA district
classification where the PEIMS report predates its charter column.

The dated AskTED fall and spring download controls cover 2018–19 through 2025–26.
The same publisher site separately lists Texas School Directory editions
back to 1999–2000. The live directory provides a daily observation. Keep the
edition or acquisition date with each district or campus ID occurrence,
and use each performance report's own roster to establish its population.
[AskTED archive index](https://tealprod.tea.state.tx.us/Tea.AskTed.Web/Forms/ArchivedSchoolAndDistrictDataFiles.aspx) · [AskTED directory](https://tealprod.tea.state.tx.us/tea.askted.web/Forms/Home.aspx)

The retained statewide AskTED lifecycle exports are separate from the
term directories. `teadata.askted_lifecycle.read_lifecycle_report` reads
one verified public campus, charter campus, district closure, or district
reorganization CSV from its acquisition receipt and exact object hash.
The typed events preserve publisher order, logical CSV record numbers,
printed names and dates, and explicit annexation roles. A reused ID can
have multiple observations. Charter campus records overlap public campus
records. Keep both source identities when reconciling events. The raw
January 1, 1800 date remains unresolved. The report print date does not
establish the date of any event. [AskTED reports](https://tealprod.tea.state.tx.us/Tea.AskTed.Web/Forms/ReportSelection.aspx)

[School-year selection and source identity](querying.md#school-years-and-source-editions)

## Checking retained campus attendance against the December revision

The [TPRS reports](https://rptsvr1.tea.texas.gov/perfreport/tprs/tprs_srch.html?tab=campus)
show Texas and district comparison columns beside local rates. TEA revised
chronic absence within the same report edition. Check each measure and
measurement year against the retained December 19 state and district reports
before considering a campus release.

```sh
uv run --offline python -m teadata.scripts.refresh_attendance audit-campus-tprs \
  --store "$DIRECT/provenance" --intake "$DIRECT/intake.json" \
  --intake-sha256 b53eee6ead85731cd607800a54b114733131ce9d88467e52d21849bf77bd068e \
  --journal "$CAMPUS" --output "$RESULTS/campus-revision.json"
```

The original queue directory contains `rosters.json`, `outcomes/` and
`provenance/`. Run with a stable journal and a separate output. The audit
reads the selected 2026 receipts, verifies the exact publisher requests
and report identities, and reports both measurement years. It leaves the
journal untouched and never fetches or admits observations. Matching masks
and missing references cannot establish numerical agreement.

The audit also checks district references for the entire roster, including
unattempted campuses. `district_reference_issues` lists each affected district
once with its selected and unattempted campus counts. It distinguishes a
missing intake receipt from TEA's explicit no-data notice for 111801. For
each undisclosed control it records the original token and status by measure
and year. The planner skips campuses without numeric district references
for both measures in both years. These issues do not change the journal counts.

The initial December 27 audit found 2,644 readable tables in the 9,105 campus
roster. All showed 16.5% statewide chronic absence in 2025–26 against
17.1% in the revised direct report. Their statewide attendance comparisons
all matched. The 2024–25 state and district comparisons matched for both
measures. Another 305 campuses had explicit publisher notices, 739 had
transport failures and 5,417 had no attempt in the 2026 journal.

On December 27 the retained 2025–26 report for campus 084901010 added
2026–27 to its navigation. Offline replay of receipt
`48c74ceac8268ee1a2484a1af0e560b76aaba5f083e8447f946c5e9de05db986`
confirmed the complete “There is no data for this campus.” notice.
The audit classifies that response as `publisher_notice` even when the
original journal says `layout_hold`. It supplies no campus rates.

### Compare campus rates across TEA publications

Add `--tapr-input-root "$TAPR"` to the offline audit above and use a new
output outside all input directories. Supply the directory containing
`2026-C-DROP_ATT.csv`. Both reviewed readers must verify the entire file
and match the 9,105 campus IDs. The 2026 TAPR edition reports **2024–25**
rates. Its columns cannot fill the **2025–26** gap.

For each readable report, `campus_controls` compares the 12 shared
populations for each measure in 2024–25, grouped by benchmark result.
`prior` records the TPRS/TAPR rate status pairs and TAPR numerator/denominator
status pairs. A published rate can be compared when its operands are
suppressed. Never recover a suppressed count from a rate. Each campus's
`prior_campus_exceptions` identifies differing values or statuses by source
coordinates and tokens. `current_statuses` counts the separate 2025–26
disclosures. No local value is admitted by this audit.

The December 29 offline replay used journal `54b3afca3936…` and TAPR
`9a3aeb12572c…`. Of 9,105 campuses, 346 had publisher notices, 740 had
transport holds and 4,304 had no attempt. The other 3,715 had readable
reports. Each contributed 24 prior comparisons and 24 current statuses.

| Report benchmarks | Campuses | Equal published rates | Different published rates | Both suppressed | TPRS dash and TAPR blank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Match | 1,071 | 18,581 | 0 | 3,888 | 3,235 |
| Held | 2,644 | 45,582 | 0 | 9,061 | 8,813 |

All 24,997 nonnumeric pairs remain incomplete. A TPRS dash means not
applicable, while the TAPR blank remains missing. Agreement between two
TEA publications for the earlier year cannot resolve a current revision
conflict or establish that a campus is ready for publication.

### Verify the local campus cells

Add `--check-local-cells` to `audit-campus-tprs` with a fresh output path.
It works with or without `--tapr-input-root`. The audit reads the retained
publisher table a second way, using the table header and body instead of
the normal reader’s flattened rows. It checks the printed year, section,
geography, population, raw token, decimal value or disclosure state, and
one-based source coordinates. A disagreement on a readable report stops
the check. Notices, transport failures and unreadable layouts supply no
local cells. Inspect the report summary for these separately.

In `local_cell_checks`, the year is the **measurement year ending**.
For each measure, `both_match` requires identical numeric tokens in both
comparisons with the direct Texas and district reports. A token difference
between numeric observations takes precedence over an unavailable
comparison. Remaining cases without both
comparisons are `incomplete`. Each checked report contributes 12 local
cells per measure and year, including gifted and talented students.
The existing report-level holds, acquisition plan and published rates
stay unchanged.

The December 29 replay checked 178,320 bindings in 3,715 reports on
journal `54b3afca3936…`. Each row below accounts for 44,580 local cells.

| School year and measure | Reports with both matches | Different | Incomplete | Numeric local cells | Suppressed | Not applicable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024–25 attendance | 3,715 | 0 | 0 | 31,458 | 7,125 | 5,997 |
| 2024–25 chronic absence | 3,715 | 0 | 0 | 32,705 | 5,824 | 6,051 |
| 2025–26 attendance | 3,712 | 0 | 3 | 31,887 | 7,242 | 5,451 |
| 2025–26 chronic absence | 1,071 | 2,644 | 0 | 33,014 | 5,893 | 5,673 |

These are local cells across all readable reports, including those with
different benchmarks. Only 9,528 of the numeric 2025–26 chronic absence
cells came from reports matching both benchmarks. A successful binding
check establishes that the reader reproduced the source. It cannot tell
whether TEA revised a local rate or establish an independent second source
for the same measurement year.

### Resume a campus attendance batch

Start offline. Use the same original journal, direct sources and separate
results directory as the audit above. The default limit is one. Inspect
the planned campuses, retained reports, recovery choices and unavailable
references before any request.

```sh
campus_batch() {
  uv run --offline python -m teadata.scripts.refresh_attendance resume-campus-tprs \
    --store "$DIRECT/provenance" --intake "$DIRECT/intake.json" \
    --intake-sha256 b53eee6ead85731cd607800a54b114733131ce9d88467e52d21849bf77bd068e \
    --journal "$CAMPUS" --cohort unattempted --limit 1 "$@"
}
campus_batch --output "$RESULTS/plan.json"
```

After TEA restores access, use the reviewed plan digest and a fresh path.
The uv flag controls package resolution. Only this second command can
contact TEA or change the journal.

```sh
campus_batch --acquire --expected-plan-sha256 "$(jq -er .plan_sha256 "$RESULTS/plan.json")" \
  --output "$RESULTS/run.json"
```

Use the same cohort and limit for both commands. Select `transport_hold`
or `benchmark_hold` explicitly for retries. Keep one broker root at
`$CAMPUS/provenance`. All writers must use its lock and shared deadline.
Each pass handles up to 50 requests including retries and recovered reports,
one request at a time. A refusal stops the pass. Respect the stop and
publisher instructions before planning another batch.

A pass rechecks the selection and retained candidates before writing.
Only a unique matching report can replace a prior outcome. The previous
bytes remain in `superseded/` and acquisition receipts stay in the store.
A stop leaves completed selections in place. After interruption, plan
again to recover retained downloads. A first response recovered as a hold
needs an explicit retry cohort. A first request for an unattempted campus
can continue the batch after recording the exact no-data notice. An
accountability exclusion, a notice on retry or an unexpected layout stops
the batch for review. Selected notices are never retried automatically.
Conflicting matches require review. A benchmark match alone
cannot establish the revision of a campus value. Reaudit the journal
and independently verify local rates before release.

## 2025–26 TPRS class size

`teadata.tprs_class_size.read_class_size_report` reads one retained Student
Information report using its acquisition receipt and exact content SHA-256.
It preserves the local class-size token and its HTML cell coordinates.
A campus report can omit the table. The publisher's dash means no students
and the question mark flags an improbable or out-of-range result. Use the
direct Texas report for statewide values. The reader is the offline
preparation step for the queryable class-size attachment.
[TPRS glossary, p. 42](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/comprehensive-tprs-glossary.pdf#page=42).

`class_size_projection` converts reports read through that receipt-verified
reader into a typed Arrow table for one geography. It keeps a campus row
when the source report omits the table and distinguishes that case from a
missing grade or subject within a table. The Texas table contains one
direct statewide report. The Arrow projection is available offline.
Querying it through a TEA Data release requires catalog and source admission.

The offline producer can call
`teadata.tprs_statewide_intake.project_reviewed_class_sizes(release, store, scope=...)`
on the exact reviewed Student Information attachment. It reads only the
selected scope's reports from the pinned ledgers and checks the complete
publisher roster for campus scope. It requires the retained acquisition
objects. This step produces a candidate table and its column support for
the existing native source pipeline.

Build an unpublished district and Texas native candidate with the original
report acquisitions and the retained source references:

```sh
uv run --locked python -m teadata.scripts.refresh_tprs_class_sizes \
  --student-attachment /path/to/reviewed-student-release.json \
  --store /path/to/provenance --output /path/to/new-candidate
```

The candidate can be opened locally with `DataRelease`. The default build
provides district and Texas editions and uses the direct Texas report for
state values. Add `--include-campus` with the exact reviewed complete Student
Information attachment to also build the campus partitions. The producer
keeps the attachment's original partition boundaries and verifies each
native table against its Arrow projection. The 2025–26 campus roster has
9,105 reports, of which 612 omit the class-size table. Those reports still
have a row with missing measurements and the reason `table_not_published`.

Use [an exact campus edition key](querying.md#campus-class-size-observations)
with the stand-alone v0.0.147 manifest or a matching offline candidate.

To qualify the published v0.0.147 child offline, stage its manifest and
assets together with the reviewed `tprs-student-2026-campus-complete.release.json`
from v0.0.138 and its edition metadata and roster descriptors. The Student
descriptors supply the report census and partition boundaries. The retained
provenance store must contain the class-size processing closures, including
the original Student HTML and roster responses, and the three named Student
Information workbook acquisition closures from `teadata.tprs_students.definition()`.

```sh
uv run --locked --offline python -m teadata.verification --kind library \
  --native-release /path/to/stage/tprs-class-size-2026.release.json \
  --native-pin 1512f0ef1a8b1df41f969c683c3ec1dab0d607499dddb589127c6f5a41b9af4e \
  --source-store /path/to/stage/provenance
```

The gate compares all class-size leaves with the retained HTML and checks
local class-size cells from three independent workbook exports. For an
entity release that attaches this child, stage the same evidence beside the
local child manifest, with its store named `provenance`. The composed release
check uses the same qualification and rechecks the evidence when verifying
an existing receipt.

## 2026 academic accountability

The [final announcement](https://tea.texas.gov/taa-letters/final-2026-f-accountability-ratings-federal-school-report-cards-and-2027-28-final-peg-list-available-and-essa-plan-amendment-notice)
and [statewide workbook](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/2026-statewide-multi-year-ratings-spreadsheet.xlsx)
describe the final edition. TEA reused the preliminary download URL. The release
verifier selects by workbook digest and checks the matching edition, period and
acquisition records in `reference_cases/publisher_2026.json`. Preliminary
releases retain their original reference cases. An unknown 2026 revision fails.

For an offline producer check, call
`teadata.academic_ratings.qualify_final_ratings(store)` with the retained
`ProvenanceStore` for both editions, the publication notices and the
[enrollment type definitions](https://tea.texas.gov/school-and-district-leaders/accountability/academic-accountability/performance-reporting/campus-enrollment-type-faq).
The normal final release check also runs this reconciliation. It matches
1,202 districts and 9,105 campuses across the two summaries and checks the
19 changed annual cells at five entities. The multi-year sheet preserves
the minimum size reason. A dot in the score column is missing, never zero.
Checking scores and flags here does not make them released entity metrics.

To include campus enrollment type, select the exact `Campus Enrollment`
line break `Type` header (AS) in the 2026 State Summary population reader,
map it to `campus_enrollment_type` and declare the corresponding text metric
for school year 2025–26 with the dictionary receipt. The final publisher
cases require it. Read the original label via `campus.campus_enrollment_type`
or the catalog metric `accountability.campus_enrollment_type`. Districts
have no value. Enrollment practice and the publisher’s Charter column are
independent. Neither establishes a student's eligibility to attend.

## School FIRST financial accountability

The final **2025–26** FIRST rating edition was released November 5, 2026 and
measures **fiscal year 2024–25**. It is separate from academic accountability.
A worksheet's last-updated column records the publisher's row update, which
can predate the final release. See the [final release notice](https://tea.texas.gov/taa-letters/official-release-final-2025-2026-first-ratings)
and [TEA's explanation of the financial basis and indicators](https://tea.texas.gov/taa-letters/preliminary-2025-26-first-ratings).

| Source ID | Geographic scope and population | Offline qualification |
| --- | --- | --- |
| `first_financial_accountability_district` | District scope, 1,018 School FIRST districts | Final workbook and complete public roster. 840 A, 107 B, 60 C, 11 F. Scores are 0–100 points. TEA can assign F regardless of score. |
| `first_financial_accountability_university_charter` | District scope, five charters operated by public higher education institutions | Final workbook and complete public roster. All five received Pass. Numeric score is not applicable. |

Both populations are available as native district observations in
[TEA Data v0.0.146](https://github.com/adpena/teadata/releases/tag/v0.0.146).
Their workbook, public roster, and announcement controls were checked separately.
For the 165 graded charters outside public higher education institutions, the
retained final export, public roster, and Charter FIRST statistics report 36 B
and 17 C ratings. The [TEA newsroom table](https://tea.texas.gov/about-tea/newsroom/tea-releases-final-2025-2026-financial-accountability-ratings)
reports 37 B and 16 C ratings. The reason remains unresolved, and this population
remains on hold. No combined total or campus rating is admitted.

To replay the exact retained acquisitions into a new unpublished directory,
run `uv run --locked python -m teadata.scripts.refresh_first_ratings --store
<retained-store> --output <new-directory>`. The producer checks the archived
workbooks, roster pages and scoped newsroom counts offline, then verifies
both leaf artifacts and their Arrow readback.

The production verification command admits the exact reviewed candidate
through `--native-release` with its manifest SHA-256 and adjacent
`provenance` store. It uses the same checks when that candidate is attached
to an entity release. Verification replays the archived configuration,
crosswalk, workbooks, roster pages, and newsroom controls against the
physical and public Arrow tables. The child was published in v0.0.146 and is
attached to the [selected normal release](source-integration-status.md#qualified-native-coverage);
the held non-university charter population remains excluded.

### Texas public school participation

The statewide ACS source covers 2012–2019 and 2021–2025 in calendar years. It
retains Texas estimates and cell-specific 90% margins of error from Census
Table C14003 for ages 5–9, 10–14, and 15–17, separately for public school,
private school (including reported home schooling), and unenrolled residents.
The survey covers enrollment in the three months before interview. Public
school includes public charter schools. [Census Table C14003](https://data.census.gov/table/ACSDT1Y2025.C14003?g=040XX00US48)

Select an exact `acs_state_school_participation` state edition through the
release catalog, then use `release.table(key).select(...)`. This calendar-year
source uses the native table API; `series()` and `observations()` select
school-year measures. The share uses the sum of estimate codes 004–006 divided
by the sum of codes 004–006, 013–015 and 022–024. Each numerator and denominator
is derived from the same Census edition. A margin of error for the derived
share is unavailable. Use the separately cataloged TEA statewide enrollment
report for charter sectors as a share of public school enrollment.
[Census comparison guidance for 2020](https://www.census.gov/programs-surveys/acs/guidance/comparing-acs-data/2020.html)

The offline producer, `python -m teadata.scripts.build_acs_school_participation`,
takes a folder of retained publisher files and a new output directory. Their
URLs, recorded retrieval times and file hashes are pinned in the packaged
`acs_school_participation.json` review record. The scientific verification checks
all 234 literal cell values, source coordinates, and calendar periods. The
2024 and 2025 point estimates also agree with same-edition B14003 and B01001.

The [offline replay archive](https://github.com/adpena/teadata/releases/download/v0.0.197/acs-school-participation-replay-7c4a905df3e088977a2e5353a16fb538007c5bb1b3c23ae2d3c0e5990d4744b8.zip)
contains the native manifest, its data and catalog files, and the retained
Census objects and receipts. The archive SHA-256 is
`7c4a905df3e088977a2e5353a16fb538007c5bb1b3c23ae2d3c0e5990d4744b8`.
After checking the digest and extracting to `acs-replay/`, run the scientific
check from the TEA Data 0.0.197 repository checkout.

```sh
uv run --offline --locked --extra scripts python -m teadata.verification \
  --kind library --native-release acs-replay/release.json \
  --native-pin 8f432d50d9e2888eca135896d26fb187accd7c7ca794cd949af3e989ad144307 \
  --source-store acs-replay/provenance
```

#### Texas county participation

The offline county producer covers all 254 counties in the 2015–2019 and
2020–2024 ACS five-year releases. It uses Census county FIPS and an inclusive
calendar-year range,
reporting 18 original B14003 estimates and their 18 individual 90% margins
of error per county. The public- and private-school categories describe the
children who live in a county. Public includes charter schools. The estimate
does not identify the district or the charter school a child attends.
[Census table and definitions](https://data.census.gov/table/ACSDT5Y2024.B14003?g=040XX00US48.050XX)

Each offline build checks 9,144 original cells through the native query,
plus six age-by-sex population checks per county and for Texas against
Census B01001. The Texas control uses the separate published Texas row.
Per-cell raw text, status, publisher column and record number are retained.
A derived participation share uses six public school estimates over all
18 estimates from the same county and period. Individual margins of error
do not establish the interval for this share. Compare nonoverlapping
five-year windows. The statewide annual C14003 time series is separate.
[Census comparison guidance](https://www.census.gov/programs-surveys/acs/guidance/estimates.html)

The exact URLs, retrieval times, lengths and checksums for the five retained
inputs per edition are in `teadata/reference_cases/acs_county_participation.json`.
Save the five inputs using the filenames in that record. Build
with `uv run --offline --locked --extra scripts python -m
teadata.native_acs_county_participation INPUTS NEW_OUTPUT --year 2019` or
select `--year 2024`. Open the output
with an explicit manifest SHA-256 and `offline=True`. Use the catalog to
find `acs_county_school_participation` and its `county` edition, then query
`release.table(key)`. Release 0.0.198 attaches both exact county editions
to the packaged default. Its entity core matches release 0.0.197.

Texas Legislative Council RED635 describes under-18 residents from the
2020 decennial Census on the named school district boundary vintage.
It provides separate geography context. An ACS district residence rate
requires verified school district geography and cannot be divided into
attendance at individual charter LEAs.
[Texas Legislative Council school district data](https://data.capitol.texas.gov/dataset/school-districts)

### Historical ethnicity, English learners and district types

| Source | Scope | School years | Interpretation |
| --- | --- | --- | --- |
| PEIMS October ethnicity | District and Texas | 2012–13 through 2017–18 | Seven original categories. District disclosure tokens remain intact. |
| PEIMS students identified as English learners | District and Texas | 2012–13 and 2013–14 | Complete disclosed EE through grade 12 counts only. District availability is sparse. |
| TEA district types | District | 2012–13 through 2024–25 | Annual TEA classifications. NCES locale and a separate charter flag begin in 2017–18. |

The statewide PEIMS HTML reports label the total separately from White
enrollment. The contemporary CSV export labels its total as White in six
years. This release uses the actual HTML category cells, independently
matched against Table 4 of TEA's annual enrollment report. The district CSV
does not contain that statewide total row. A separate same-year district
gender report has the same district roster in each year. In chronological
order, 295, 313, 324, 322, 320 and 331 jointly complete district totals agree.
No masked district totals are reconstructed. Original HTML table row
ordinals and district CSV line numbers identify the source cells.
[PEIMS enrollment reports](https://rptsvr1.tea.texas.gov/adhocrpt/adste.html) ·
[Annual enrollment report, Table 4](https://tea.texas.gov/data-reports/school-performance/accountability-research/enroll-2018-19.pdf#page=20)

English learner totals use the published identification category only.
The original grade tokens remain available in the native table. The Texas
counts are 864,682 and 900,476 and agree with the annual report. The district
reports publish complete grade counts for 179 of 1,124 and 195 of 1,122
reporting agencies. The 2014–15 overlap independently matches 214 district
counts and the Texas count of 949,074. Bilingual program participation and
ESL participation measure different populations.
[PEIMS program report definitions](https://rptsvr1.tea.texas.gov/adhocrpt/Standard_Reports/About/About_StudentProgram.html)

The district type source uses same-year six-digit identifiers. The native
table retains separate TEA type, federal locale and publisher charter
columns. A workbook's N/A type remains explicit even when it gives a charter
flag. The older HTML editions only publish TEA type. Select the exact annual
table and retain its source context to retrieve those distinctions. Treat
a missing row or classification as unclassified when using the roster.
[TEA district type archive](https://tea.texas.gov/data-reports/school-data/campus-and-district-type-data-search)

Reproduce the child from the exact input registry with
`uv run --offline --locked --extra scripts python -m
teadata.native_longitudinal_enrollment --inputs INPUTS --output NEW_OUTPUT`.
The 0.0.203 release contains a source replay archive. Use one selected
publisher edition per geography and year. Source versions before 2018–19
remain independently pinned.
