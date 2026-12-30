# Summary of Finances District Planning Estimate (DPE)

This source family preserves selected TEA funding quantities as published. It
does not calculate entitlement, revenue, receipts, expenditures or funding
adequacy. The source is the **2025–26 Near Final publication run 47422**,
downloaded November 17, 2026. Publication run and each district row's run are
different provenance fields. A workbook can legitimately contain several row
runs; selecting the publication does not rewrite them.

The official [State Funding page](https://tea.texas.gov/about-tea/state-funding/state-funding)
links the [statewide SOF workbook](https://tea.texas.gov/about-tea/state-funding/fy2025-2026-sof-data.xlsx)
and its [run-specific dictionary](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/fy2025-2026-sof-data-dictionary-runid-47422.xlsx).
The retained captures freeze those bytes; a future publisher change is another
source revision, even if TEA keeps the same URL or Final label.

For more recent editions, see [Checking newer reports against the dictionary](#checking-newer-reports-against-the-dictionary).

## Coverage and admission

The complete raw DPE inventory has four tables, 593 fact occurrences and
729,857 cells. `inputs_dpe`, `outputs_dpe` and `mo_asahe_dpe` each have 1,243
LEA rows. `is_asahe_dpe` has 1,030; its 213 absent LEAs are not zero-valued rows.
The other four LPE worksheets remain in the original workbook and are not
relabeled as notes or silently substituted for DPE.

The six-digit source-key scope is `district`, but the publisher's roster is
broader than school districts: 21 input recipients outside the selected district
entity snapshot are named as 20 education service centers and Bowie County.
They remain source LEA rows, with their publisher names and keys; they are not
manufactured school district entities. The native table's grain is explicitly
one publisher LEA row. A school district cohort must use its selected district
IDs rather than treating all 1,243 recipients as school districts or summing
nonadditive funding-rate parameters.

The rosters overlap at 1,222 district IDs. Seven district entities have no row
in this DPE source edition. That absence is not a reported zero and must not be
filled from another release or year.

The reviewed interpretation selects **486 fields: 462 numeric quantities and
24 literal code/text fields**. It excludes 104 held fields and three attendance
fields already owned by `summary_of_finances_attendance`. Codes remain strings,
including numeric-looking codes. No undocumented boolean meaning is inferred.
The complete admission and hold ledger, dictionary descriptions, report-line
references and source coordinates are in
[`sof-dpe-47422-v1.json`](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/teadata/methodologies/sof-dpe-47422-v1.json).

Units distinguish dollars, funding rates, headcounts, FTE, weighted FTE, ADA
and weighted ADA. None is interchangeable with Membership or Enrollment.
Each field retains its own period: a school year, tax/calendar year or explicit
as-of date. Current funding-calculation observations do not establish the
vintage of every underlying input or the receipt of a state payment. Earlier
insurance, tax and prior-law inputs are not relabeled as current-year measures.

Original numeric lexemes are decoded directly into integers or exact Arrow
decimals, including source precision extending to 19 decimal places. Negative
amounts and observed zero stay observed. Absent cells and stored blank text
remain missing with their distinct original raw values. There is no Excel
display scaling, binary-float intermediate, rounding or masked reconstruction.
Native support includes raw/status, original worksheet, one-based source row
and column, estimate basis and row run. The standard export machinery carries
this lineage; high-precision workbook output must preserve the exact value
rather than imply Excel's numeric precision is unlimited.

## Unresolved source questions

On December 2, 2026, TEA replaced the statewide workbook under the same
publication run. A fresh December 4 retrieval reproduced that revision
(`5abc35fa9130b74f56a5a1b43176559160439d39bf290155e3aa0e4e29a6f99b`).
The run dictionary's bytes matched the November capture. The table below
compares the two official presentations for Austin ISD `227901`. Both
identify the district row as Near Final run 47422. The December LPE
worksheet agrees with the rendered report and the November DPE worksheet
on these six fields.

| I&S DPE field | December workbook | District report |
| --- | ---: | ---: |
| `TOTAL_AID_FOR_ASAHE_SB4_AMT_D` | $18,594,951 | $18,595,116 |
| `LOCAL_REV_LOSS_SB23_AMT_D` | $2,495,658 | $2,495,932 |
| `ASAHE_46_071_SB23_AMT_D` | $2,495,658 | $2,495,932 |
| `ASAHE_46_071_ADJ_PL2_AMT_D` | $8,722,322 | $8,721,942 |
| `ASAHE_46_071_ADJ_PL1_AMT_D` | $1,072,786 | $1,072,904 |
| `ASAHE_46_071_ADJ_PRIOR_LAW_D` | $338,618 | $338,771 |

The December I&S sheet also changes 6,736 non-run cells across 26 physical
columns, with 25 distinct headings among those columns. The six Austin
comparisons are direct report checks. The wider count describes a workbook
revision comparison. TEA clarification or an official correction is needed
to choose a December series for the conflicting fields. The published broad
DPE release remains tied to the November bytes. The separately qualified
Line 1 refined ADA projection uses its own exact source checks and release
identity. [Austin facilities report](https://tealprod.tea.state.tx.us/fsp/Reports/CrystalReportViewer.aspx?rpt=2&year=2026&run=47422&cdn=227901&charters=N&format=html)
· [Refined ADA source notes](attendance-sources.md)

- Cayuga's `MENTOR_ALLOT` is absent in the XLSX but its matching district/run
  report displays `$0`. That field is held; the report display is not used to
  fill the source blank. The retained audit checked 120 selected report-display
  comparisons: 119 matched at displayed precision and this one did not. This
  is separate from exact workbook-cell replay.
- Facilities lines 16 and 28 have an unresolved published formula question.
  The known dependency closure includes lines 17, 18, **27**, 29, 30 and 34,
  `ASAHE_46_071_ADJ`, `EDA_STATE_SHARE_ADJ` and `TOT_STATE_AID`. Those amounts
  remain held. No intended correction or alternative entitlement is inferred.
- Other holds concern ambiguous units/periods, obsolete or internal fields,
  staff descriptions accompanied by fractional values, five-plus versus
  greater-than-five teacher thresholds and repeated state/county context.
  Their raw values remain retained; they are not independently additive
  district measurements or a replacement for direct Texas observations.

`RDSPD_AMT_DIFF` is a published per-student funding-rate parameter derived from
statewide quantities, not a district total. Its currency-per-pupil unit and
definition must accompany it; it must never be summed across district rows.

## Checking newer reports against the dictionary

For current figures, prefer the latest verified revision of the same measure,
recipient, funding year, stage and estimate basis. For a workbook check, use
its own statewide run. Preserve pinned citations. [TEA reconciles payments
and earnings](https://tea.texas.gov/about-tea/state-funding/state-funding-manuals/settle-up-one-pager.pdf)
at settle-up. A revised allotment alone cannot establish a payment or recovery.
See [when attendance figures change](attendance-sources.md#attendance-revisions-and-funding-settle-up).

These checks use the December 29, 2026 copies of the two bulk workbooks.
They do not change the released DPE source above. On each sheet sum only
reported numeric values, retaining blanks separately. Match the dictionary’s
*Summary of Finance Reports* field and the printed measure before comparing
line numbers.

### 2025–26 Near Final

[Workbook 47660](https://tea.texas.gov/about-tea/state-funding/fy2025-2026-sof-data.xlsx)
· [Dictionary](https://tea.texas.gov/about-tea/state-funding/fy2025-2026-sof-data-dictionary-runid-47660.xlsx)
· [Statewide 47660](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47660&charters=N&format=html)
· [Later statewide 47680](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47680&charters=N&format=html)

Across Lines 21–47, 12 of 27 workbook sums match the statewide report
in each column. Every one of the other 15 exceeds it by exactly the amount
on that field for Texas School of the Arts (220814). Line 47 already totals
Tier One. The workbook’s Line 47 LPE sum exceeds printed LPE by $2,909,972.
Its DPE sum exceeds printed NF by $2,924,888. Do not add the differences
together or drop the recipient. TEA’s inclusion rule remains unresolved. Keep the
[Line 1 hold](attendance-sources.md#which-funding-revision-to-use) in place.

The later statewide report agrees on Lines 1–6 but raises total FSP/ASF
state aid on Line 63 by $41,525 LPE and $70,025 NF. Matching attendance
does not establish that the rest of a report is unchanged.

Workbook SHA-256 `7e05a047a183b27ff64db344c5495cb0624f676c9a1fb4c9bdf3c09e9efe692f`.

#### When a newer total still differs from its components

For a current statewide 2025–26 Near Final figure, use 47680, the latest
run on [TEA’s statewide menu](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/dashboard?rpt=StatewideSummaryOfFinances&cat=SummaryOfFinance)
when checked December 29, 2026. Keep 47660 for checks against its workbook.

In each *Other Programs Detail Report*, sum Lines 1–26 as signed dollars
and subtract printed Line 27. The differences below agree across HTML and
Excel. Line 27 itself agrees with the same run’s statewide SOF Line 52 in
both columns. The 47660 dictionary maps both lines to `OTHER_PROGRAMS_AMOUNT`
on the *Summary of Finance Reports* sheet, rows 321 and 66.

| Detail report | Last Update | LPE difference | Near Final difference |
| --- | --- | ---: | ---: |
| [47660](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=38&year=2026&run=47660&charters=N&format=html) | Dec 8, 2026 | −$7 | −$6 |
| [47679](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=38&year=2026&run=47679&charters=N&format=html) | Dec 15, 2026 | +$42,243 | +$46,690 |
| [47680](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=38&year=2026&run=47680&charters=N&format=html) | Dec 17, 2026 | +$718 | +$355 |

The menu lists [47679](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47679&charters=N&format=html)
on December 16. Its detail report says December 15. Neither date establishes
when a payment settled. From 47679 to 47680, only Line 12 changed among
the 26 Near Final components. It decreased $3,128 while Line 27 increased
$43,207. Preserve the printed total with its run and flag the unresolved
difference. These components cannot reproduce the total or establish the
amount owed to any recipient.

### 2026–27 Preliminary

[Workbook 47665](https://tea.texas.gov/about-tea/state-funding/fy2026-2027-sof-data.xlsx)
· [Dictionary](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/fy2026-2027-sof-data-dictionary-runid-47665.xlsx)
· [Statewide 47665](https://tealprod.tea.state.tx.us/Tea.FspReports.Web/ReportView?rpt=130&run=47665&charters=N&format=html)

- **Early education.** Dictionary row 265 includes full-day pre-K in
  `EARLY_ED_ALLOT`. In both columns, the printed report splits the
  $777,812,215 total into Line 29 ($273,734,334) and Line 30 ($504,077,881).
  For all 1,229 recipients on each output sheet, `EE_PREK_ALLOT` +
  `EE_EDBIL_ALLOT` + `EE_ALLK3_ALLOT` equals the total. Adding Line 30 to
  that total would count pre-K twice.
- **Other allotments.** Dictionary Lines 30–33 appear on printed Lines 31–34.
  Mentor has no corresponding line here. Printed Line 42 matches
  `PREP_TOT_ALLOT` ($40,378,261 in each column). Dictionary Lines 42–47
  appear on printed Lines 43–48.
- **Special education.** Dictionary row 145 defers the new intensity tiers
  and service groups until Near Final. All 13 related inputs are blank
  across both sheets. The separate transition adjustment
  `SPECED_ADJ_481022` already has 1,193 nonzero amounts, 31 zeroes and
  five blanks per output sheet. Keep those states distinct. See
  [TEA’s transition guidance](https://tea.texas.gov/taa-letters/special-education-funding-updates).

Workbook SHA-256 `eadbdd6cf0a5cbf2a199314b753c83c9d2b59135cc5efba3995e2f347127056b`.

## Preparation and release boundary

Use the existing offline financial command with a retained provenance store:

```sh
uv run python -m teadata.scripts.refresh_financials \
  --sof-dpe --store /path/to/retained/provenance --output /path/to/new/candidate
```

The command refuses an existing output. It emits an **unpublished candidate**,
not a qualified or activated release. Original-cell replay, exact scientific
dispatch admission, independent review, normal-parent composition, immutable
publication and application adoption are separate steps. The command does not
change a selected release by itself. The normal 0.0.168 selector is finalized
only after its separate integration qualification.

Release 0.0.168 corrects the publisher citation metadata without changing the
selected values, periods, units or original evidence. It binds the official
funding page and workbook URL to the retained November 17, 2026 HTTP receipt.
The dataset-specific metadata alias preserves that actual download time;
its later recording time is a separate observation. Version 0.0.167 remains
immutable and has incomplete top-level URL/download-date citation metadata;
its original publisher receipts remain in its reference evidence.

The 21 unchanged native attachments use their exact published 0.0.167 URLs,
manifest hashes, build IDs and editions. Offline use requires their verified
cache entries. This rollout reuses their unchanged source qualifications and
checks the changed child and normal-parent integration separately. The older
full `scripts/check --release` scientific runner requires adjacent local
attachments; it does not qualify a parent with remote attachment references.

After normal integration, `summary_of_finances_dpe` uses the same lazy entity
source namespaces, native tables, discovery, DSL and exports as other attached
datasets. It adds no entity store or parallel query API. Select an exact
district `EditionKey` from `release.for_entity(district, edition="47422")`
for report-edition access. School-year selection applies only to compatible
field measurement periods; it must not turn tax years or as-of dates into
school-year observations.
