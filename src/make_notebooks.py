"""Generate the four executable notebooks the exam asks to be submitted.

The exam asks for notebooks, and for a markdown cell after every activity
stating (a) why this method over the alternatives, (b) what the output
demonstrates, and (c) the deduction for the stakeholder. Hand-maintaining four
notebooks alongside the modules in src/ guarantees they drift apart, and a
notebook whose numbers no longer match the code is worse than no notebook.

So the notebooks are generated, and they are thin: each analysis cell calls the
same function in src/ that the command-line pipeline calls, so there is one
implementation of every calculation. Re-running this script rebuilds the
notebooks; re-executing the notebooks recomputes the numbers.

    python src/make_notebooks.py            # write the four notebooks
    python src/make_notebooks.py --execute  # write them and run them

Two steps are too slow to re-run on every execution: the randomised
hyperparameter search (about 7 minutes) and the ML model comparison before it.
Those cells read the recorded output of src/train_ml.py from ml_results.json
and display it, with the code that produced it shown directly above, and the
notebook says so. Everything else runs live.

A notebook that already contains executed output is not overwritten unless
--force is passed, so one somebody has worked in by hand is never destroyed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"

# Deliberately ASCII only. An earlier generator wrote em dashes and arrows
# that reached disk as mojibake under the default Windows code page.
ASCII_ONLY = True


# ---------------------------------------------------------------------------
# Cell helpers
# ---------------------------------------------------------------------------
def _check(text: str) -> str:
    if ASCII_ONLY:
        bad = sorted({c for c in text if ord(c) > 126})
        if bad:
            raise ValueError(
                f"non-ASCII characters {bad!r} in a notebook cell; they "
                f"become mojibake on Windows. Rewrite in ASCII."
            )
    return text


def md(text: str) -> nbformat.NotebookNode:
    """A markdown cell. Source is stored with real newlines."""
    return new_markdown_cell(_check(text.strip("\n")))


def code(text: str) -> nbformat.NotebookNode:
    """A code cell, compiled before it is written.

    Cell bodies live in triple-quoted strings in this module, so an escape
    written for the module is consumed by the module: a single-backslash n
    inside one of them puts a real newline in the cell and breaks the cell's
    own string literal. That is invisible here and surfaces minutes later as a
    SyntaxError from the executing kernel - it happened twice. Compiling each
    cell at generation time turns that into an immediate failure that names
    the cell.
    """
    body = _check(text.strip("\n"))
    try:
        compile(body, "<notebook cell>", "exec")
    except SyntaxError as exc:
        head = body.splitlines()[0][:70] if body else ""
        raise ValueError(
            f"generated code cell does not compile: {exc.msg} at cell line "
            f"{exc.lineno}. Cell begins: {head!r}. If the offending line holds "
            f"an escape, remember it needs doubling in this module."
        ) from exc
    return new_code_cell(body)


def why(method: str, alternatives: str, output: str, deduction: str,
        marks: str = "") -> nbformat.NotebookNode:
    """The justification cell the exam requires after every activity.

    The three headings are the exam's own wording, so a marker can find each
    part without reading prose.
    """
    head = "### Justification" + (f"  *({marks})*" if marks else "")
    return md(
        f"{head}\n\n"
        f"**(a) Why this method, not the alternatives.** {method} "
        f"{alternatives}\n\n"
        f"**(b) What the output demonstrates.** {output}\n\n"
        f"**(c) Deduction for the stakeholder.** {deduction}"
    )


SETUP = """
import sys
from pathlib import Path

# Make src/ importable whether this notebook is run from notebooks/ or from
# the repository root.
HERE = Path.cwd()
ROOT = HERE.parent if HERE.name == "notebooks" else HERE
sys.path.insert(0, str(ROOT / "src"))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

import config

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
np.random.seed(config.RANDOM_SEED)

print("repository :", ROOT)
print("access ids :", config.ACCESS)
print("seed       :", config.RANDOM_SEED)
print("python     :", sys.version.split()[0])
"""

HEADER_RULE = """
> **The rule this notebook obeys.** The exam paper states: *"After each
> activity, add a markdown cell that states (a) why you chose this method over
> the alternatives, (b) what the output demonstrates, and (c) the deduction for
> your stakeholder. Outputs without this explanation will not earn marks."*
> Every analysis cell below is followed by a **Justification** cell with those
> three parts.
>
> **Where the code lives.** The notebooks call the functions in `src/`; they do
> not re-implement anything. There is one implementation of each calculation in
> this project, so the notebook, the command-line pipeline and the Streamlit
> app can never disagree. Each section names the module it calls.
"""

AUTHORS = """
*Authors: `A12345`, `A12346`. Replace both with the real access numbers, and
sign each section with the access number of whoever did that work - the
presentation marks are awarded individually.*
"""


def title(part: str, subtitle: str, marks: str, modules: str) -> list:
    return [
        md(f"# {part}\n\n## {subtitle}\n\n**{marks}** | DSC8203 Data Science "
           f"Lifecycle | Uganda Christian University, Advent 2026\n\n"
           f"{AUTHORS}\n\n**Modules called by this notebook:** "
           f"{modules}\n\n{HEADER_RULE}"),
        md("## Setup"),
        code(SETUP),
    ]


# ---------------------------------------------------------------------------
# Notebook 1 - Part A
# ---------------------------------------------------------------------------
def notebook_01() -> nbformat.NotebookNode:
    cells = title(
        "Part A - Problem Framing, Data, Cleaning and Exploration",
        "Milestone 1",
        "20 marks: framing 5, acquisition 4, cleaning 5, EDA 6",
        "`clean.py`, `features.py`, `eda.py`",
    )

    # ---- q1 framing -----------------------------------------------------
    cells += [
        md("""
## 1. Problem framing, SDG alignment and hypotheses  *[5 marks]*

*Author: `A12345`*

### The problem

Smallholder farmers in Uganda sell at harvest, when prices are at their
lowest, because they cannot tell whether holding stock for a month would pay
more than it costs to store. District agricultural offices publish price
bulletins, but they report what prices **were**, not what they are likely to
be, and they report means over markets whose price levels differ by double
digits. The decision that is actually being made - sell now or hold - is not
supported by the information currently produced.

### The stakeholder

A **District Agricultural Officer**, who advises farmer groups each month and
must justify that advice in a meeting. This choice of stakeholder constrains
everything downstream: the officer needs a defensible reason, a number they
can quote, and an honest statement of how often the advice is wrong. That is
why Part B weighs interpretability and calibrated intervals as heavily as
accuracy.

### Policy alignment

- **SDG 2 (Zero Hunger), target 2.c** - "Adopt measures to ensure the proper
  functioning of food commodity markets and their derivatives and facilitate
  timely access to market information, including on food reserves, in order to
  help limit extreme food price volatility." Timely market information is the
  target's own wording, and it is exactly what this project produces.
  **[VERIFY the target text against the official SDG indicator framework
  before submission.]**
- **SDG 1 (No Poverty), target 1.4** - access to economic resources for the
  poor, of which price information is one.
- **Uganda National Development Plan IV, Agro-Industrialisation programme** -
  raising smallholder incomes through better market participation.
  **[VERIFY the exact NDP IV programme name and objective number against the
  published plan. Do not submit a paraphrase as if it were a citation.]**

### Hypotheses

| | Null | Alternative | Tested by |
|---|---|---|---|
| **H1** | Relative staple price does not differ across Uganda's four regions, controlling for commodity | It does differ | ANOVA, Welch ANOVA, Kruskal-Wallis; then the GLM's region coefficients |
| **H2** | Month-of-year (season) has no effect on staple price | Seasonal effects are non-zero | ANOVA, Kruskal-Wallis, Friedman; then the GLM's season coefficients |
| **H3** | Retail and wholesale prices have the same central tendency for a given commodity | They differ | Paired t-test and Wilcoxon signed-rank on matched market-commodity-months |

### Variables

- **Dependent variable:** `price`, the monthly price of a food commodity in a
  market, in Ugandan shillings. Continuous and strictly positive.
- **Independent variables:** commodity, market and its geography (region,
  sub-region, latitude, longitude, settlement status), calendar (month,
  season, elapsed time), price type (retail or wholesale), and lagged prices
  of the same series.
- **Unit of analysis:** one commodity, in one market, at one price type, in
  one month. These form 360 monthly series, which is why nothing in this
  project treats the rows as independent.
"""),
        code("""
# The hypotheses and variable roles are not prose decorations - they are read
# back from the code that tests them, so the notebook cannot claim to test
# something the pipeline does not test.
import eda

print("Hypotheses actually implemented in src/eda.py:")
for fn in (eda.test_h1, eda.test_h2, eda.test_h3):
    first_line = [ln.strip() for ln in (fn.__doc__ or "").splitlines() if ln.strip()]
    print(f"  {fn.__name__:<10}{first_line[0] if first_line else '(undocumented)'}")

print(f"\\nDependent variable (config.TARGET)   : {config.TARGET}")
print(f"Series key (config.SERIES_KEYS)      : {config.SERIES_KEYS}")
print(f"Hold-out length (config.HOLDOUT_MONTHS): {config.HOLDOUT_MONTHS} months")
print(f"Columns banned as leakage            : {config.LEAKAGE_COLUMNS}")
"""),
        why(
            marks="question 1, 5 marks",
            method="The framing starts from a decision ('sell now or hold') "
                   "rather than from a dataset, and names one stakeholder who "
                   "has to defend the advice in public.",
            alternatives="The alternative framings considered were a national "
                         "food-security dashboard (no single decision-maker, "
                         "so no way to judge whether a model is good enough) "
                         "and a trader-facing arbitrage tool (rejected on "
                         "ethics: giving price forecasts to traders alone "
                         "widens the information asymmetry the project is "
                         "supposed to close). Three hypotheses are stated "
                         "rather than the required two because H3 turns out "
                         "to be testable on only four commodities, and a "
                         "project should not rest on a hypothesis whose scope "
                         "it discovers late.",
            output="The printed output confirms that the hypotheses named in "
                   "the table are the ones the code tests, and that the "
                   "target, series key and hold-out are fixed in one config "
                   "file rather than scattered.",
            deduction="The officer's question defines what counts as success: "
                      "a model must beat 'quote last month's price' by more "
                      "than the margin a farmer acts on, and must come with a "
                      "reason the officer can state out loud.",
        ),
    ]

    # ---- q2 acquisition -------------------------------------------------
    cells += [
        md("""
## 2. Data acquisition, licensing and privacy  *[4 marks]*

*Author: `A12346`*

Two sources, both collected by script so the collection is reproducible:

1. **Structured panel** - WFP Vulnerability Analysis and Mapping monthly food
   prices for Uganda, via the Humanitarian Data Exchange. Collected by
   `src/collect_prices.py`, which resolves the resource URL through the CKAN
   API rather than hard-coding a download link, follows the redirect to signed
   storage, and refuses to proceed if what arrives is an HTML error page
   instead of a CSV.
2. **Text corpus** - World Bank Documents and Reports plus Europe PMC, on
   Ugandan food prices, markets and food security. Collected by
   `src/collect_text.py`.

**ReliefWeb was attempted and abandoned**, which is recorded here because a
reproducible collection script must say what it does *not* use: the v1 API
returns HTTP 410 (decommissioned) and v2 returns HTTP 403 without a
pre-approved application name. Pointing a marker at a dead endpoint would make
the pipeline unreproducible.
"""),
        code("""
prov = json.loads((config.DATA_RAW / "provenance.json").read_text(encoding="utf-8"))
print(json.dumps(prov, indent=2)[:2000])
"""),
        code("""
raw = pd.read_csv(config.RAW_CSV, low_memory=False)
text = pd.read_csv(config.TEXT_CSV)

# The exam sets hard floors: at least 4,000 observations, at least 8 variables,
# at least 300 text documents. Assert them rather than eyeball them, so a
# shrunken re-download fails loudly instead of quietly under-delivering.
n_obs, n_vars = len(raw) - 1, raw.shape[1]      # row 0 is the HXL tag row
assert n_obs >= 4000, f"only {n_obs} observations"
assert n_vars >= 8, f"only {n_vars} variables"
assert len(text) >= 300, f"only {len(text)} documents"

print(f"structured : {n_obs:,} observations x {n_vars} variables  (floor: 4,000 x 8)")
print(f"text       : {len(text):,} documents                      (floor: 300)")
src = prov["structured_source"]
print(f"licence    : {src['licence']}")
print(f"attribution: {src['attribution']}")
print(f"sha256     : {src['sha256']}")
print(f"resolved by: {src['access_route']}")
print(f"sources NOT used (and why):")
for k, v in prov["text_sources"]["not_used"].items():
    print(f"  {k}: {v}")
print()
print("Variables available:")
print("  " + ", ".join(raw.columns))
print()
print("Text corpus by source:")
print(text["source"].value_counts().to_string())
"""),
        code("""
# De-identification (data minimisation). The corpus keeps only the five
# fields the analysis needs, and author names and affiliations are never
# requested from either API: the minimisation happens at collection time
# rather than by deleting columns afterwards.
print("columns retained in the text corpus:", list(text.columns))

import collect_text as CT

# Demonstrated on a made-up passage, so this notebook prints no personal
# data even if some slipped through the filters.
sample = (
    "Contact the lead author at jane.doe@example.org or +256 700 123456 for "
    "data. See <i>Table 2</i> at https://example.org/report.pdf. Prices rose "
    "(p &lt; 0.001) between 2009-2024, with a 95% CI of 0.90-0.99."
)
print("\\nBEFORE:", sample)
print("\\nAFTER :", CT.deidentify(sample))

# The regexes are narrow on purpose. A loose tag pattern r"<[^>]+>" matched
# from the "<" of "p < 0.001" to the next real tag and destroyed 87 passages
# of genuine text; a loose digit-run pattern flagged 205 year ranges and
# confidence intervals as phone numbers. Both counts are now zero.
corpus = text["text"].fillna("")
import re as _re
for token in ("[EMAIL]", "[PHONE]", "[URL]"):
    hits = int(corpus.str.count(_re.escape(token)).sum())
    print(f"  {token:<9} redactions present in the stored corpus: {hits:,}")
"""),
        why(
            marks="question 2, 4 marks",
            method="Both collectors resolve their source through an API and "
                   "verify what arrived, rather than reading a file somebody "
                   "downloaded by hand.",
            alternatives="A manual download would have been faster but is not "
                         "reproducible and cannot be re-run by a marker. "
                         "Scraping market websites was rejected on terms of "
                         "service grounds. For the text corpus, ReliefWeb was "
                         "the obvious first choice and was abandoned only "
                         "after both API versions were shown to be "
                         "unavailable.",
            output="The assertions prove the dataset clears the exam's floors "
                   "(observations, variables, documents) at the moment the "
                   "notebook is executed, not at some earlier time. The "
                   "before/after passage shows de-identification working, and "
                   "the redaction counts show it is not over-reaching.",
            deduction="The officer can re-run the collection next month and "
                      "get a comparable panel, and can state publicly that no "
                      "personal data was collected - which matters because the "
                      "corpus covers refugee settlements, where "
                      "re-identification risk is a real safeguarding concern "
                      "rather than a compliance formality.",
        ),
    ]

    # ---- q3 cleaning ----------------------------------------------------
    cells += [
        md("""
## 3. Cleaning, validity checks, failed-merge check, engineered features  *[5 marks]*

*Author: `A12345`*

`src/clean.py` runs nine stages in a fixed order. **The order is the design
decision**: scope is applied *before* the outlier check. When validity ran
first, the "extreme price" list was polluted with mugs and exercise books -
non-food items the dataset also carries - and reported 287 outliers. Scoping
to food first drops that to 156 genuine food-price anomalies, which is a
number worth investigating.
"""),
        code("""
report = json.loads((config.DATA_PROCESSED / "cleaning_report.json").read_text(encoding="utf-8"))
for stage, detail in report.items():
    print(f"--- {stage} ---")
    print(json.dumps(detail, indent=2, default=str)[:900])
    print()
"""),
        code("""
# The failed-merge check the exam asks for by name. Market metadata is joined
# to the price panel; a silent inner join would have dropped rows without
# saying so, so the join is validated and the unmatched keys are reported.
print(json.dumps(report.get("merge", report.get("check_merge", {})), indent=2, default=str))
"""),
        code("""
import features as F

frame = F.build_feature_frame(verbose=True)
print()
print(f"canonical modelling sample: {len(frame):,} rows x {frame.shape[1]} columns")
print(f"rows required to have      : {F.MODEL_REQUIRED}")
print()
print("Engineered feature groups (the exam asks for at least two features):")
for group, cols in F.FEATURE_SETS.items():
    print(f"  {group:<20}{len(cols):>3}  {', '.join(cols)}")
"""),
        code("""
# Why the lags are built from the calendar and not from groupby().shift(1).
# A shift takes the previous row, which is the previous observed month, so
# where a series has a gap that becomes a lag of 2, 5 or 14 months while
# looking like a lag of 1. Reindexing on (series_id, period - lag) returns NaN
# for a real gap, which is the honest answer.
demo = frame.sort_values(["series_id", "period"]).copy()
demo["naive_shift"] = demo.groupby("series_id")["price"].shift(1)
mismatch = demo["naive_shift"].notna() & (
    (demo["naive_shift"] - demo["price_lag1"]).abs() > 1e-9
)
print(f"rows where groupby().shift(1) disagrees with the calendar lag: "
      f"{int(mismatch.sum()):,} of {len(demo):,} "
      f"({mismatch.mean() * 100:.2f}%)")
print("Each of those rows would have carried a stale price labelled as "
      "'last month'.")
display(demo.loc[mismatch, ["series_id", "period", "price", "price_lag1",
                            "naive_shift"]].head(8))
"""),
        why(
            marks="question 3, 5 marks",
            method="Cleaning is staged, ordered and logged to JSON, with a "
                   "two-tier outlier rule (a tier-1 absurdity test against the "
                   "commodity median, then a tier-2 robust z-score) and an "
                   "explicit join validation.",
            alternatives="A single global z-score cut was rejected because "
                         "prices differ by orders of magnitude across "
                         "commodities, so it would have deleted every "
                         "expensive commodity. Dropping outliers entirely was "
                         "rejected in favour of flagging them, so the "
                         "sensitivity analysis in Part B can refit without "
                         "them and show what they were worth. For the lags, "
                         "`groupby().shift(1)` was rejected after measuring "
                         "how often it is wrong, shown above.",
            output="The staged report shows what each step removed and why. "
                   "The lag comparison puts a number on a bug that would "
                   "otherwise be invisible: that many rows would have been "
                   "trained on a stale price presented as last month's.",
            deduction="The officer is told how many records were discarded and "
                      "on what rule, which is what makes the resulting advice "
                      "auditable. A bulletin built on silently dropped rows "
                      "cannot be defended when a farmer questions it.",
        ),
    ]

    # ---- q4 EDA ---------------------------------------------------------
    cells += [
        md("""
## 4. Exploratory analysis and preliminary hypothesis testing  *[6 marks]*

*Author: both*

Two decisions govern this whole section.

**Prices cannot be compared across commodities in levels.** A kilo of cassava
flour and a bunch of plantains are not on the same scale, so a raw price gap
between two regions mostly measures which commodities those regions happen to
report. H1 and H2 are about region and season, so every pooled test uses
**relative price** = price divided by that commodity's national median, and
its log. This is what "controlling for commodity" means here, and it is the
same quantity the Gamma GLM models through its log link - so the Part A tests
and the Part B coefficients are directly comparable, which question 1d of Part
B requires.

**The panel is not a sample of independent observations.** 26,537 rows come
from 360 monthly series. Within a series, consecutive prices are strongly
autocorrelated, so the effective sample size is far below the row count and
every naive p-value is anti-conservative. Each pooled test below is therefore
run twice: once on rows, once on one mean per series.
"""),
        code("""
import eda

panel = eda.load()
print(f"{len(panel):,} rows, {panel['series_id'].nunique()} series, "
      f"{panel['date'].min():%Y-%m} to {panel['date'].max():%Y-%m}")
uni = eda.univariate(panel)
"""),
        code("""
biv = eda.bivariate(panel)
"""),
        code("""
mult = eda.multivariate(panel)
"""),
        code("""
figs = eda.save_figures(panel)
for name in figs:
    display(Image(filename=str(config.FIGURES / name)))
"""),
        why(
            marks="question 4a-b, exploration",
            method="Univariate work reports skewness, excess kurtosis and a "
                   "Q-Q plot on both the raw and log scales; bivariate work "
                   "reports Pearson and Spearman side by side; multivariate "
                   "work crosses region with season.",
            alternatives="Reporting only means and standard deviations was "
                         "rejected: at skewness above 4 they describe a "
                         "distribution almost nobody in the data experiences. "
                         "Reporting only a correlation matrix was rejected "
                         "because the Pearson-Spearman gap is itself the "
                         "finding - the relationships are monotone but not "
                         "linear, which is an argument for a link function "
                         "rather than for a straight line.",
            output="Price is strongly right-skewed, heavy-tailed and strictly "
                   "positive, and the log scale is much closer to normal "
                   "without being normal. The region-by-season table shows "
                   "the seasonal swing is not the same size in every region: "
                   "the lines in the second panel are not parallel, which is "
                   "the descriptive case for an interaction term.",
            deduction="Bulletins to farmers should quote medians and "
                      "percentage changes, not means. A mean price quoted to "
                      "a farmer growing a cheap staple is a number they will "
                      "never be offered.",
        ),
        code("""
h1 = eda.test_h1(panel)
"""),
        code("""
h2 = eda.test_h2(panel)
"""),
        code("""
h3 = eda.test_h3(panel)
"""),
        why(
            marks="question 4b, hypothesis tests",
            method="Every test is preceded by a check of its own assumptions - "
                   "Levene for equal variance, D'Agostino for normality - and "
                   "each hypothesis is tested with a parametric and a "
                   "non-parametric test, plus an effect size.",
            alternatives="A single one-way ANOVA per hypothesis would have "
                         "been the textbook answer and would have been wrong "
                         "twice over: Levene rejects equal variance for H1, so "
                         "Welch's ANOVA is reported alongside the classic one, "
                         "and for H2 the right design is Friedman, which uses "
                         "each series as its own block, because averaging a "
                         "series over months averages the seasonal signal "
                         "away. That wrong aggregation is shown rather than "
                         "hidden.",
            output="All three nulls are rejected, and they stay rejected on "
                   "series-level data where the sample size is 360 rather than "
                   "26,537 - so the result is not an artefact of counting "
                   "dependent rows. The effect sizes are the real story: "
                   "region explains about 1.6% and season about 0.3% of "
                   "relative-price variation. Significant and small are not "
                   "the same thing.",
            deduction="Region and season are real but weak. Advice that rests "
                      "on them alone will be wrong often. The officer should "
                      "treat them as context for a forecast, not as the "
                      "forecast - and H3's retail-wholesale gap, though large, "
                      "applies to only four commodities and must be reported "
                      "with that scope attached.",
        ),
        code("""
disagree = eda.find_disagreement(panel)
"""),
        why(
            marks="question 4c, the required disagreement",
            method="A scan over genuine two-group comparisons in the panel, "
                   "reporting every case where a Welch t-test and a "
                   "Mann-Whitney U land on opposite sides of alpha = 0.05.",
            alternatives="Asserting that such a case exists, or constructing "
                         "one from simulated data, would have been quicker and "
                         "would not have been evidence. The first version of "
                         "the scan compared whole regions and whole seasons: "
                         "27 comparisons, zero disagreements, because at a "
                         "sample size in the thousands both families reject "
                         "everything. That null result is kept in the output "
                         "because it is half the lesson - the choice of test "
                         "family only bites at moderate sample size. The scan "
                         "was then widened to market pairs within a commodity, "
                         "which is both the stakeholder's own question and the "
                         "sample size they really have.",
            output="Disagreement appears in about 6% of market-pair "
                   "comparisons and in none of the large-sample ones. In the "
                   "lead case the two means are almost equal while the two "
                   "medians are far apart: a long right tail in one market "
                   "pulls its mean up and inflates the variance the t-test "
                   "divides by, so the t-test sees nothing while the rank test "
                   "sees a clear difference.",
            deduction="When the officer compares two markets, the honest "
                      "answer is the one about typical prices, not mean "
                      "prices. The notebook also records why neither p-value "
                      "should be read as an exact error rate: monthly readings "
                      "from one market are serially correlated, which violates "
                      "the independence assumption of BOTH tests. The formal "
                      "answer comes from Part B's model, which holds "
                      "commodity, season and time constant.",
        ),
        code("""
insights = eda.stakeholder_insights(panel, uni, biv, mult, h1, h2, h3)
"""),
        why(
            marks="question 4d, five insights",
            method="Each insight is stated as a sentence the officer could say "
                   "in a meeting, then backed by the specific number behind "
                   "it, then turned into an action.",
            alternatives="Listing statistical findings (F statistics, "
                         "p-values) was rejected: the stakeholder is not a "
                         "statistician and cannot act on an F statistic. "
                         "Equally, stating actions without the number behind "
                         "them was rejected, because the officer has to defend "
                         "the advice.",
            output="Five insights, each with its evidence and its implied "
                   "action, including two that constrain the rest of the "
                   "project: the typical month-on-month change is small, so "
                   "'quote last month's price' is a strong baseline that any "
                   "model must beat; and settlement markets move far more "
                   "sharply than host-community markets, so one accuracy "
                   "figure cannot serve both.",
            deduction="The officer leaves with five things to say and one "
                      "warning: the single most useful forecast available "
                      "today is last month's price, so a model earns its place "
                      "only by beating that by more than the cost of running "
                      "it.",
        ),
        md("""
## Milestone 1 completion check

| Requirement | Where | Status |
|---|---|---|
| Problem, stakeholder, SDG and NDP alignment | section 1 | done, two `[VERIFY]` items outstanding |
| At least two null and alternative hypotheses | section 1 | three stated, all three tested |
| Reproducible collection, >= 4,000 obs x >= 8 vars | section 2, asserted in code | done |
| >= 300 text documents | section 2, asserted in code | done |
| Licensing, privacy, de-identification | section 2 | done |
| Cleaning, validity checks, failed-merge check | section 3 | done |
| At least two engineered features | section 3 | 23 features in 5 groups |
| EDA: univariate, bivariate, multivariate | section 4 | done |
| Hypothesis tests with assumptions checked | section 4 | done |
| Parametric vs non-parametric disagreement | section 4 | demonstrated by scan |
| Five stakeholder insights | section 4 | done |

**Outstanding before submission:** replace both access numbers in
`src/config.py`; verify the SDG 2.c wording and the NDP IV programme name;
verify the district-to-sub-region mapping and the seasonal calendar marked
`[VERIFY]` in `clean.py`.
"""),
    ]
    return _nb(cells)


# ---------------------------------------------------------------------------
# Notebook 2 - Part B statistical
# ---------------------------------------------------------------------------
def notebook_02() -> nbformat.NotebookNode:
    cells = title(
        "Part B (i) - Statistical Modelling",
        "Milestone 2",
        "20 marks: family and interaction 6, diagnostics 3, leakage and "
        "validation 3, sensitivity and uncertainty 3, evaluation 5",
        "`stat_model.py`, `train_stat.py`, `features.py`, `cv.py`",
    )

    cells += [
        md("""
## 1. Model family, justification and interaction  *[6 marks]*

*Author: `A12345`*

**A Gamma GLM with a log link**, for four reasons that are properties of this
outcome rather than preferences:

1. **Price is strictly positive.** OLS can predict a negative price. A log
   link cannot.
2. **The variance grows with the mean.** Expensive commodities vary in
   absolute shillings far more than cheap ones. Gamma's variance function
   assumes exactly that, so the model is not forced to choose between fitting
   cheap and expensive commodities.
3. **Coefficients are multiplicative.** Under a log link, `exp(beta) - 1` is a
   percentage effect on price. "Prices in this region run 8% higher" is a
   sentence the officer can use; "prices are 143 shillings higher" is not,
   because it is meaningless across commodities on different scales.
4. **It is not the same as OLS on log price.** OLS on `log(price)` models the
   mean of the log, which back-transforms to a median, and needs a smearing
   correction to give an expected price. A Gamma GLM models the mean of price
   directly on a log link. The report uses the mean, so the GLM is the correct
   object.

Two models are fitted, and the distinction matters:

- **Explanatory** - no lagged prices. Its region and season coefficients are
  *total* effects, which is what can be compared with the Part A hypothesis
  tests.
- **Predictive** - includes lagged prices. Its region and season coefficients
  are effects *conditional on* last month's price, which are small by
  construction because last month's price already contains the region and the
  season. Reporting the predictive model's region coefficient as the regional
  effect would be a straightforward error.

The **region x season interaction** is included because the exploratory
region-by-season table showed the seasonal swing differs in size by region -
the non-parallel lines in notebook 01.
"""),
        code("""
import features as F
import train_stat as TS
from stat_model import GammaGLMModel

frame = F.build_feature_frame(verbose=False)
train, test = F.time_split(frame)
F.describe_split(train, test)

explanatory = GammaGLMModel(TS.FORMULA_EXPLANATORY)
explanatory.fit(train)
predictive = GammaGLMModel(TS.FORMULA_PREDICTIVE)
predictive.fit(train)

print("\\nexplanatory formula:", TS.FORMULA_EXPLANATORY)
print("predictive  formula:", TS.FORMULA_PREDICTIVE)
print(f"\\ndispersion phi (explanatory): {explanatory.dispersion:.4f}  "
      f"-> implied coefficient of variation {explanatory.dispersion ** 0.5:.1%}")
"""),
        code("""
# Coefficients as percentage effects, with cluster-robust confidence intervals.
display(TS.interpret_coefficients(explanatory, top=16))
"""),
        code("""
inter = TS.interaction_test(train)
print(json.dumps(inter, indent=2, default=str))
"""),
        why(
            marks="question 1, 6 marks",
            method="Gamma GLM with a log link, fitted twice - once without "
                   "lags for interpretation and once with lags for prediction "
                   "- and an interaction tested by both a likelihood-ratio "
                   "test and a cluster-robust Wald test.",
            alternatives="OLS on raw price was rejected (it can predict "
                         "negative prices and assumes constant variance, which "
                         "Levene rejects). OLS on log price was rejected "
                         "because it models a median, not the mean the report "
                         "needs. Poisson with a log link was rejected because "
                         "price is continuous, not a count, and Poisson's "
                         "variance-equals-mean assumption is far too "
                         "restrictive. A likelihood-ratio test on its own "
                         "would have been inadequate: the LR test ignores the "
                         "clustering, so the robust Wald test is reported "
                         "beside it.",
            output="The dispersion parameter and the coefficient table show "
                   "the model is estimating a sensible multiplicative "
                   "structure, and the interaction test shows whether the "
                   "seasonal pattern genuinely differs by region once "
                   "commodity and price type are held constant.",
            deduction="The officer gets statements of the form 'in this region, "
                      "in this season, prices typically run X% above the "
                      "commodity's national median', each with an interval. "
                      "That is a defensible thing to say in a meeting, and it "
                      "is the reason this model family was preferred even "
                      "though Part B (ii) finds a machine learning model with "
                      "marginally better accuracy.",
        ),
        md("""
## 2. Diagnostics and dependence  *[3 marks]*

*Author: `A12345`*
"""),
        code("""
diag = TS.residual_diagnostics(explanatory, train)
print(json.dumps(diag, indent=2, default=str))
"""),
        code("""
display(TS.vif_table(explanatory, train, top=12))
"""),
        code("""
dep = TS.dependence_diagnostics(explanatory, train)
print(json.dumps(dep, indent=2, default=str))
"""),
        code("""
infl = TS.influence_diagnostics(explanatory, train)
print(json.dumps(infl, indent=2, default=str))
"""),
        why(
            marks="question 2, 3 marks",
            method="Pearson and deviance residuals, a VIF table, a "
                   "three-signal dependence verdict (within-series "
                   "autocorrelation, Durbin-Watson, and the ratio of "
                   "cluster-robust to naive standard errors), and Cook's "
                   "distance for influence.",
            alternatives="A normal Q-Q plot of raw residuals would have been "
                         "the reflex and would mislead: GLM residuals are not "
                         "expected to be normal, so Pearson and deviance "
                         "residuals are used instead. Reading the dispersion "
                         "parameter as a mis-specification signal would also "
                         "have been wrong - unlike Poisson, the Gamma family "
                         "estimates dispersion freely, so deviance over "
                         "degrees of freedom approximately equal to phi is "
                         "expected, not alarming. Only the Durbin-Watson "
                         "statistic was rejected as a sole test of dependence, "
                         "because it is a single number over a frame that is "
                         "not in one time order.",
            output="The three dependence signals agree that observations "
                   "within a series are dependent, and the standard errors "
                   "inflate by roughly a factor of three once that is taken "
                   "into account. Any analysis that had used naive standard "
                   "errors would have reported intervals about a third as wide "
                   "as they should be.",
            deduction="Every interval the officer is shown is already widened "
                      "for this. An interval that is too narrow is worse than "
                      "no interval, because it invites confidence the data "
                      "does not support.",
        ),
        md("""
## 3. Leakage and validation design  *[3 marks]*

*Author: `A12346`*

Three leakage risks were identified and each is closed in code rather than by
intention:

1. **Target leakage.** The raw download carries `usdprice`, which is `price`
   divided by the exchange rate - a deterministic transform of the target. It
   would have produced a near-perfect model that cannot forecast anything. It
   is named in `config.LEAKAGE_COLUMNS` and dropped at source, and
   `features.audit_leakage()` raises if it or anything correlated above the
   threshold reappears.
2. **Preprocessing leakage.** Scaling or encoding fitted on the full dataset
   leaks test-set distribution into training. All preprocessing lives inside a
   scikit-learn `Pipeline`, so it is refitted inside every cross-validation
   fold.
3. **Split leakage.** A random split lets a model see May 2026 while
   predicting April 2026 for the same market. The split is by time, and the
   cost of getting this wrong is measured below rather than asserted.
"""),
        code("""
columns = F.feature_columns()
F.audit_leakage(frame, columns, verbose=True)
print(f"\\ncolumns banned at source: {config.LEAKAGE_COLUMNS}")
"""),
        code("""
F.demonstrate_split_inflation(frame)
"""),
        code("""
from cv import MonthBlockSplit, describe_splitter

# The groups have to be months. Passing F.groups_for_cv(train) here - the
# series ids GroupKFold wants - produces folds cut on alphabetical ranges of
# series names, every fold spanning all 20 years, while the fold table still
# looks plausible. MonthBlockSplit refuses non-month groups for that reason,
# and the refusal is demonstrated below.
splitter = MonthBlockSplit(n_splits=4, min_train_frac=0.55)   # as in train_ml.py
months = train["period"].astype(str)
_ = describe_splitter(splitter, train[columns], train["price"], months,
                      "MonthBlockSplit (expanding window over calendar months)")

try:
    list(splitter.split(train[columns], train["price"],
                        groups=F.groups_for_cv(train)))
except ValueError as exc:
    print("\\nPassing series ids instead of months now raises:")
    print("  " + str(exc).split(". If these")[0])
"""),
        why(
            marks="question 3, 3 marks",
            method="Leakage is audited by an assertion that raises, the split "
                   "is by calendar time, and cross-validation uses an "
                   "expanding window over months.",
            alternatives="`TimeSeriesSplit` was the obvious choice and is "
                         "wrong here: it splits on ROW ORDER, and this frame "
                         "is sorted by (series, month) so that lags can be "
                         "built. Row 0 is one series' 2019 while row 100 may "
                         "be another series' 2008, so TimeSeriesSplit would "
                         "produce folds that mix eras and leak the future into "
                         "the past while looking correct. `MonthBlockSplit` "
                         "splits on the calendar instead and refuses to run "
                         "without being told the months. GroupKFold by series "
                         "answers a different and also useful question - "
                         "generalising to unseen markets - so it is reported "
                         "in Part B (ii) as a secondary check, not as the "
                         "tuning criterion.",
            output="The split-inflation demonstration puts a number on the "
                   "flattery: a random split reports a materially better error "
                   "than a time-based split on the same data and the same "
                   "model. The fold listing proves every validation month is "
                   "strictly later than every training month in its fold.",
            deduction="The accuracy quoted to the officer is the accuracy of "
                      "forecasting a month that had not happened yet, which is "
                      "the only accuracy figure that corresponds to how the "
                      "tool would be used.",
        ),
        md("""
## 4. Sensitivity analysis and uncertainty  *[3 marks]*

*Author: `A12346`*

**These are not the same thing, and the exam marks the distinction.**
Sensitivity analysis keeps the inputs and changes the **assumptions** - the
sample, the family, the functional form - and asks whether the conclusion
survives. The ablation study in Part B (ii) keeps the assumptions and removes
**inputs**, and asks what happens to accuracy. One is about truth, the other
about prediction.
"""),
        code("""
sens = TS.sensitivity_analysis(train, test)
display(sens)
"""),
        code("""
unc = TS.uncertainty_report(predictive, test, level=0.90)
print(json.dumps(unc, indent=2, default=str))
"""),
        code("""
# Block bootstrap, resampling whole series rather than rows - resampling rows
# would break the dependence the diagnostics just established and would give a
# falsely tight interval. About 90 seconds.
boot = TS.block_bootstrap_elasticity(train, n_boot=200)
print(json.dumps(boot, indent=2, default=str))
"""),
        why(
            marks="question 4, 3 marks",
            method="Eight sensitivity variants (sample scope, outlier "
                   "handling, model family, functional form), a "
                   "simulation-based prediction interval that propagates both "
                   "parameter and observation uncertainty, and a block "
                   "bootstrap that resamples series.",
            alternatives="Changing one assumption at a time and reporting only "
                         "the headline model would have hidden the finding "
                         "that matters most: restricting the sample to "
                         "host-community markets changes both the error and "
                         "the key elasticity substantially. A naive bootstrap "
                         "over rows was rejected because it assumes "
                         "independence the dependence diagnostics have already "
                         "ruled out; it would have produced an interval that "
                         "looks precise and is not. Delta-method standard "
                         "errors on the fitted mean were rejected because they "
                         "describe uncertainty about the average price, not "
                         "about the next observed price, which is what the "
                         "officer is asked about.",
            output="The variant table shows which conclusions are robust and "
                   "which are assumptions in disguise. The interval report "
                   "shows empirical coverage close to the nominal 90%, so the "
                   "stated uncertainty is approximately honest.",
            deduction="The officer can be told not just the forecast but how "
                      "much of it depends on choices the analyst made. The "
                      "single most important entry is the settlement scope: "
                      "the accuracy figure for a host-community market and for "
                      "a settlement market are not the same number and must "
                      "not be quoted as one.",
        ),
        md("""
## 5. Evaluation, metrics and limitations  *[5 marks]*

*Author: both*
"""),
        code("""
y_true = test["price"].to_numpy(dtype=float)
rows = {
    "Baseline: persistence (last month)": TS.baseline_persistence(train, test),
    "Baseline: commodity mean": TS.baseline_commodity_mean(train, test),
    "Gamma GLM, explanatory (no lags)": explanatory.predict(test),
    "Gamma GLM, predictive (with lags)": predictive.predict(test),
}
display(pd.DataFrame({name: TS.metrics(y_true, pred)
                      for name, pred in rows.items()}).T)
"""),
        code("""
display(TS.calibration_table(y_true, predictive.predict(test), bins=10))
"""),
        code("""
for name in TS.save_figures(predictive, train, test):
    display(Image(filename=str(config.FIGURES / name)))
"""),
        why(
            marks="question 5, 5 marks",
            method="MAE as the headline, with RMSE, MAPE and median absolute "
                   "error beside it, every model scored against two baselines, "
                   "and a decile calibration table.",
            alternatives="R-squared was rejected as a headline because it "
                         "rewards explaining variance that comes from the "
                         "commodity mix rather than from forecasting skill, "
                         "and because it is not in shillings. F1, ROC-AUC, "
                         "precision and recall are not merely unreported but "
                         "UNDEFINED here: the outcome is a continuous positive "
                         "price, not a class. Reporting accuracy without a "
                         "baseline was rejected because for a persistent "
                         "series an impressive-looking error can still be "
                         "worse than quoting last month's price.",
            output="The predictive GLM beats persistence by roughly 7% on MAE. "
                   "That is a real improvement and a small one. The "
                   "calibration table shows where the error sits by price "
                   "decile - predominantly in the top decile, where the "
                   "expensive commodities are.",
            deduction="The officer should use the model for direction and "
                      "magnitude, with its interval, and should not present it "
                      "as precise. Its honest limitations: it cannot see "
                      "rainfall, fuel or transport costs, border closures or "
                      "market arrivals; it covers 43 monitored markets, not "
                      "remote rural ones; and a shock in any unobserved driver "
                      "will not be anticipated.",
        ),
    ]
    return _nb(cells)


# ---------------------------------------------------------------------------
# Notebook 3 - Part B machine learning
# ---------------------------------------------------------------------------
def notebook_03() -> nbformat.NotebookNode:
    cells = title(
        "Part B (ii) - Machine Learning",
        "Milestone 3",
        "20 marks: models and selection 5, tuning 3, ablation 3, comparison 4, "
        "deployment 5",
        "`train_ml.py`, `cv.py`, `features.py`, `evaluate.py`",
    )

    cells += [
        md("""
## How this notebook handles the expensive steps

The randomised hyperparameter search is 25 candidates by 4 folds = 100 model
fits, about 7 minutes. Re-running it inside a notebook on every execution
would make the notebook unusable for a marker, so the cells below **display
the recorded output of `src/train_ml.py`** from `ml_results.json`, with the
code that produced it shown immediately above. Everything cheap is run live.

This is stated plainly rather than hidden. To reproduce the whole milestone
from scratch:

    python src/train_ml.py

The four model fits, the ablation study and the permutation importance run
live here, because they take seconds rather than minutes.
"""),
        code("""
import features as F
import train_ml as ML
import train_stat as TS
from cv import MonthBlockSplit, describe_splitter

frame = F.build_feature_frame(verbose=False)
columns = F.feature_columns()
numeric, categorical = F.split_feature_types(columns)
train, test = F.time_split(frame)

RESULTS = config.DATA_PROCESSED / "ml_results.json"
if not RESULTS.exists():
    raise SystemExit("run `python src/train_ml.py` first - this notebook "
                     "displays its recorded search output")
recorded = json.loads(RESULTS.read_text(encoding="utf-8"))

print(f"{len(frame):,} rows, {len(columns)} features "
      f"({len(numeric)} numeric, {len(categorical)} categorical)")
print(f"train {len(train):,} rows, hold-out {len(test):,} rows")
print(f"recorded run: {recorded.get('generated_at_utc', 'unknown')}")
"""),
        md("""
## 1. At least three models including an ensemble, plus feature selection  *[5 marks]*

*Author: `A12346`*

Four models, chosen so that each tests a different hypothesis about the data
rather than to pad the count:

| Model | What it assumes | Why it is here |
|---|---|---|
| Ridge regression | effects are linear and additive | the interpretable linear benchmark; regularised because the one-hot commodity and market dummies are many and collinear |
| Decision tree | effects are piecewise constant, interactions are splits | the simplest non-linear model; a single tree is readable, so it shows what the ensembles are buying |
| Random forest | averaging many deep trees reduces variance | **bagging ensemble**; robust, but a large artefact |
| Histogram gradient boosting | errors can be corrected sequentially | **boosting ensemble**; usually the strongest on tabular data |

Two feature-selection methods, one from each family the exam distinguishes: a
**filter** (mutual information, model-free) and an **embedded** method
(`SelectFromModel` on a random forest, using the model's own importances).
"""),
        code("""
models = ML.build_models(numeric, categorical)
# evaluate_models returns (table, fitted_models) - the fitted pipelines are
# reused below so the ablation study does not refit from scratch.
comparison, fitted = ML.evaluate_models(models, train, test, columns)
display(comparison)

for name, note in ML.MODEL_NOTES.items():
    print(f"\\n{name}")
    for key, value in note.items():
        print(f"  {key:<12}{value}")
"""),
        code("""
# Feature selection as recorded by src/train_ml.py. The code that produced it:
#
#     selection = ML.feature_selection_study(
#         train, test, columns, numeric, categorical, base_estimator)
#
# Re-run live by uncommenting; it takes about a minute.
display(pd.DataFrame(recorded["feature_selection"]))
"""),
        why(
            marks="question 6, 5 marks",
            method="Four models spanning linear, single-tree, bagging and "
                   "boosting, all wrapped in pipelines so preprocessing is "
                   "refitted per fold; selection by one filter and one "
                   "embedded method.",
            alternatives="Running three variants of gradient boosting would "
                         "have satisfied the letter of 'at least three models' "
                         "and taught nothing, because they share the same "
                         "assumptions and fail in the same way. A wrapper "
                         "method such as recursive feature elimination was "
                         "considered and rejected on cost: it refits the model "
                         "once per removed feature, which with 107 encoded "
                         "columns is far more expensive than the accuracy it "
                         "buys here.",
            output="The comparison table shows the models are close, and that "
                   "the linear model is competitive - which is itself the "
                   "finding, because the signal is dominated by price "
                   "persistence, a relationship that is close to linear in "
                   "logs. Feature selection changes accuracy only slightly.",
            deduction="The honest argument for feature selection here is "
                      "operational, not statistical: a smaller model is "
                      "cheaper to retrain monthly and easier to explain. It is "
                      "not making the forecast meaningfully better.",
        ),
        md("""
## 2. Hyperparameter optimisation  *[3 marks]*

*Author: `A12346`*
"""),
        code("""
# Recorded output of:
#
#     tuned, search = ML.tune(train, columns, numeric, categorical, n_iter=25)
#
# RandomizedSearchCV, 25 candidates x 4 MonthBlockSplit folds = 100 fits.
search = recorded["hyperparameter_search"]
print(f"{search['search']}: {search['n_candidates']} candidates x 4 folds "
      f"= {search['n_fits']} fits in {search['seconds']:,.0f}s")

print("\\nsearch space:")
for key, values in search["search_space"].items():
    print(f"  {key:<34}{values}")

print("\\nbest parameters:")
for key, value in search["best_params"].items():
    print(f"  {key:<34}{value}")

print(f"\\nbest candidate   CV MAE : {search['best_cv_mae']:,.1f} UGX")
print(f"worst candidate  CV MAE : {search['worst_cv_mae']:,.1f} UGX")
print(f"gain from tuning        : "
      f"{search['cv_gain_vs_worst_candidate']:,.1f} UGX")

print(f"\\nbias-variance: training MAE {search['best_train_mae']:,.1f} vs "
      f"validation MAE {search['best_cv_mae']:,.1f}, "
      f"gap {search['train_validation_gap']:,.1f} UGX")
print("  A large positive gap means variance (overfitting); a small gap")
print("  with both values high would mean bias.")

print(f"\\nGroupKFold-by-series cross-check: "
      f"{search['groupkfold_cv_mae']:,.1f} UGX")
print("  Reported as a SECONDARY check, not as the tuning criterion. It")
print("  answers 'can this generalise to an unseen market?', while the")
print("  task is to forecast forward in time for markets already monitored.")

print(f"\\ntuned {recorded['tuned_family']} on the hold-out: "
      f"MAE {recorded['tuned_metrics']['MAE']:,.1f} UGX")
print(f"best UNTUNED model was {recorded['best_untuned']}, and that is the")
print("model carried forward as the ML representative - so the final")
print("comparison is not rigged in favour of the family that was given a")
print("tuning budget.")
"""),
        code("""
# The validation design is cheap to re-derive, so it runs live. Same splitter
# settings train_ml.py uses, and months rather than series ids as the groups,
# so these fold boundaries are the ones the recorded search used.
_ = describe_splitter(MonthBlockSplit(n_splits=4, min_train_frac=0.55),
                      train[columns], train["price"],
                      train["period"].astype(str), "MonthBlockSplit")
"""),
        why(
            marks="question 7, 3 marks",
            method="Randomised search over six boosting hyperparameters, "
                   "scored by an expanding-window month-block cross-validation, "
                   "with a GroupKFold-by-series cross-check reported "
                   "separately.",
            alternatives="Exhaustive grid search over the same ranges would "
                         "have been hundreds of fits for no better result; "
                         "randomised search covers a wider range of each "
                         "parameter for a fixed budget. Tuning against the "
                         "hold-out set was the tempting shortcut and would "
                         "have invalidated the final comparison, so the "
                         "hold-out is touched exactly once, in section 4.",
            output="Tuning moved validation error substantially from the worst "
                   "candidate to the best, and the training-versus-validation "
                   "gap identifies which side of the bias-variance trade-off "
                   "the model sits on. The GroupKFold cross-check gives a "
                   "different number because it answers a different question: "
                   "generalising to unseen markets rather than forward in "
                   "time.",
            deduction="Tuning is worth doing once and re-checking quarterly, "
                      "not every month. The officer needs to know that the "
                      "reported accuracy is for forecasting forward in time - "
                      "the number for a brand-new market is different and "
                      "worse.",
        ),
        md("""
## 3. Ablation study  *[3 marks]*

*Author: `A12345`*

**Four techniques the exam insists are not the same, kept separate here:**

| Technique | What changes | What it answers | Where |
|---|---|---|---|
| Sensitivity analysis | the **assumptions** | does the conclusion survive? | notebook 02, section 4 |
| **Ablation study** | **features are removed** | which inputs drive predictions? | here |
| Feature importance | nothing; the model is interrogated | what contributed? | section 3b below |
| Explainability | nothing; a prediction is decomposed | how was this forecast formed? | section 3b below |
"""),
        code("""
# The ablation runs on the model carried forward as the ML representative,
# which here is the best untuned model: the tuned boosting model did not beat
# it on the hold-out, and ablating a model nobody proposes to deploy would
# describe the wrong thing.
best_untuned = comparison.iloc[0]["model"]
print(f"best untuned model by hold-out MAE : {best_untuned}")
print(f"family given a tuning budget       : {recorded['tuned_family']}")
print(f"its tuned hold-out MAE             : "
      f"{recorded['tuned_metrics']['MAE']:,.1f} UGX")
print(f"ML representative in the recorded run: {recorded['best_untuned']}")
print()

ml_model = fitted[best_untuned]
ablation = ML.ablation_study(ml_model, train, test)
display(ablation)
"""),
        code("""
importance = ML.explain(ml_model, test, columns, top=12)
display(importance)
"""),
        why(
            marks="questions 8 and 9c, 3 marks",
            method="Features are removed in the groups they were engineered "
                   "in, and the model is refitted each time; importance is "
                   "measured by permutation on the raw input columns.",
            alternatives="Removing one column at a time was rejected because "
                         "the lag features are highly correlated with each "
                         "other: drop `price_lag1` alone and `price_roll3` "
                         "absorbs most of its signal, so the ablation would "
                         "report that the single most important feature in the "
                         "model does not matter. Group-wise removal answers "
                         "the question actually being asked - which KIND of "
                         "information drives the forecast. Built-in tree "
                         "importances were rejected in favour of permutation "
                         "importance because impurity-based importances are "
                         "biased towards high-cardinality features, and here "
                         "that means market and commodity dummies.",
            output="Removing the lag group degrades error dramatically; "
                   "removing calendar, geography, commodity identity or market "
                   "structure barely moves it, and one group is very slightly "
                   "harmful. Price persistence is doing nearly all the work.",
            deduction="Collecting more market metadata would not improve the "
                      "forecast. What would improve it is information the panel "
                      "does not contain at all - rainfall, transport costs, "
                      "harvest calendars, market arrivals. That is a procurement "
                      "recommendation, and it falls out of the ablation rather "
                      "than from opinion.",
        ),
        md("""
## 4. Final comparison on one shared hold-out, and the recommendation  *[4 marks]*

*Author: both*

The exam requires "the same final hold-out test set for all models". That is a
promise unless it is checked, so `src/evaluate.py` loads the three saved
artefacts, scores them on one row index, and **asserts** that the index is
identical for every model before printing anything.
"""),
        code("""
import subprocess
proc = subprocess.run([sys.executable, str(ROOT / "src" / "evaluate.py")],
                      capture_output=True, text=True, cwd=str(ROOT))
print(proc.stdout or proc.stderr)
"""),
        code("""
display(pd.read_csv(config.DATA_PROCESSED / "final_comparison.csv"))
print()
for key, value in recorded["recommendation"]["criteria"].items():
    print(f"{key:<26}{value}")
print()
print("RECOMMENDED:", recorded["recommendation"]["selected"])
print()
print(recorded["recommendation"]["rationale"])
"""),
        why(
            marks="question 9, 4 marks",
            method="One shared hold-out of the most recent 12 months, an "
                   "assertion that the row index is identical across models, "
                   "and a recommendation made against six named criteria "
                   "rather than on accuracy alone.",
            alternatives="Comparing numbers copied from each training script's "
                         "own output was rejected: those are promises about the "
                         "same test set, not proof, and a single change to the "
                         "feature frame would break the comparability silently. "
                         "Recommending the most accurate model was rejected "
                         "because the accuracy gap between the best machine "
                         "learning model and the statistical model is far "
                         "smaller than the price movements the stakeholder acts "
                         "on, so it cannot justify giving up interpretable "
                         "coefficients and calibrated intervals.",
            output="The identical-index check passes, so the comparison is "
                   "like-for-like. Both modelling approaches beat persistence "
                   "by about 7% on MAE and are within about one shilling of "
                   "each other - an improvement of roughly 0.1% of a typical "
                   "price.",
            deduction="The **Gamma GLM is recommended**. On a difference that "
                      "small, interpretability, calibrated intervals, safe "
                      "extrapolation during inflation and a cheaper "
                      "maintenance path decide it. An officer who has to "
                      "justify advice in a meeting can quote a coefficient; "
                      "nobody can quote an ensemble.",
        ),
        md("""
## 5. Deployment reflection  *[5 marks]*

*Author: `A12345`*
"""),
        code("""
for section, items in recorded["reflection"].items():
    print(f"\\n{section.replace('_', ' ').upper()}")
    for item in items:
        print(f"  - {item}")
"""),
        code("""
for name in ["ml_summary.png"]:
    path = config.FIGURES / name
    if path.exists():
        display(Image(filename=str(path)))
"""),
        why(
            marks="question 10, 5 marks",
            method="The reflection answers the exam's four questions "
                   "specifically - what new data to collect, what evidence "
                   "would show the model is untrustworthy, how drift is "
                   "monitored, and what triggers retraining - with named "
                   "thresholds rather than generalities, and the coverage "
                   "figures derived from the panel rather than typed in.",
            alternatives="A generic paragraph about monitoring was rejected "
                         "because it is unactionable: 'monitor performance' is "
                         "not a specification, whereas 'withdraw the model if "
                         "rolling three-month MAE exceeds the persistence "
                         "baseline for two consecutive months' is one.",
            output="A deployment specification with numeric thresholds: PSI "
                   "above 0.2 on any top-five feature, interval coverage drift "
                   "away from nominal 90%, data freshness alert at 45 days, "
                   "champion-challenger promotion, and quarterly retraining "
                   "regardless.",
            deduction="The officer is given the conditions under which the "
                      "tool should be switched off. That is the part most "
                      "likely to be omitted and the part that protects the "
                      "farmers: a model that is quietly wrong for six months "
                      "does more harm than no model, because advice was acted "
                      "on.",
        ),
    ]
    return _nb(cells)


# ---------------------------------------------------------------------------
# Notebook 4 - Part C
# ---------------------------------------------------------------------------
def notebook_04() -> nbformat.NotebookNode:
    cells = title(
        "Part C - Text Analytics, Integration and Prototype",
        "Milestone 4",
        "17 marks in this notebook: preprocessing and TF-IDF 5, clustering 3, "
        "integration 3, recommendations and monitoring 4, plus the prototype 5 "
        "in app/app.py",
        "`nlp.py`, `train_ml.py`, `app/app.py`",
    )

    cells += [
        md("""
## 1. Text preprocessing and TF-IDF  *[5 marks]*

*Author: `A12346`*

The corpus is World Bank and Europe PMC documents on food prices, markets and
food security - about half of them explicitly about Uganda, the rest regional
comparators.

**That description is the result of an audit, not of the query.** The Europe
PMC query was `(Uganda) AND ("food security" OR ...)`, which made it tempting
to call the whole corpus Ugandan. Europe PMC matches on the whole record -
subject headings, affiliations, reference lists - while only the abstract is
stored, so a document can satisfy a Uganda query without the stored text
naming Uganda. Measuring that is the first cell below: a document is kept if
it names Uganda **or** is topically about food and agriculture, and the
residue that was neither - Lebanese economic indicators, Kenyan resettlement
policy, tractor hire schemes - is dropped. The exam's floor of 300 documents
is met by the Uganda-only subset alone, so the filter costs nothing in
compliance and buys an accurate description.

**Two further preprocessing decisions are deliberate departures from the
default recipe.**

**Negations are kept.** The standard English stop-word list removes *no*,
*not*, *nor*, *cannot* and nine others. In a food-security corpus that is
destructive: "households were **not** food insecure" and "households were food
insecure" collapse to the same bag of terms. The negations are subtracted back
out of the stop-word list.

**Lemmatisation, not stemming.** Stemming is faster and produces non-words -
*includ*, *insecur* - which cannot be read in a theme label the stakeholder is
meant to interpret. WordNet lemmatisation returns real words. (The fallback
rule-based lemmatiser originally carried a generic `-ing` rule that produced
*includ*, contradicting the very reason for choosing lemmatisation; the rule
was removed and NLTK WordNet is used when available.)
"""),
        code("""
import nlp

docs = pd.read_csv(config.TEXT_CSV)
print(f"{len(docs):,} documents collected")

# Relevance audit before anything else. The Europe PMC query was
# `(Uganda) AND ("food security" OR ...)`, which made it tempting to describe
# the corpus as documents about Ugandan food markets. Europe PMC matches on
# the whole record - subject headings, affiliations, references - while only
# the abstract is stored, so a document can satisfy the query without the
# stored text naming Uganda. The audit measures that rather than assuming it.
docs, relevance = nlp.relevance_audit(docs)
print()
print(f"stop words: {len(nlp.STOP_WORDS):,} "
      f"(English list minus {len(nlp.NEGATIONS)} negations, "
      f"plus {len(nlp.CORPUS_SPECIFIC_STOPWORDS)} corpus-specific terms)")
print(f"negations deliberately retained: {sorted(nlp.NEGATIONS)}")

# The example is chosen, not taken at index 0. A before/after passage is only
# evidence if it exercises the two decisions under discussion, so the first
# document containing a negation is used: that is where keeping `not` and
# `no` visibly changes the meaning of the output.
import re as _re

NEG_PATTERN = _re.compile(r"\\b(?:not|no|neither|without|cannot)\\b", _re.I)
hits = docs["text"].fillna("").map(NEG_PATTERN.search)
row = docs.loc[hits.notna() & hits.astype(bool), "text"].iloc[0]
# A window around the negation, because a fixed first-N-characters slice can
# cut the very word the demonstration is about - it did on the first attempt.
at = NEG_PATTERN.search(row).start()
example = row[max(0, at - 200):at + 260]
print("\\nBEFORE:\\n", example)
processed = nlp.preprocess(example)
print("\\nAFTER :\\n", processed)
print("\\nnegations surviving in the processed text:",
      [w for w in processed.split() if w in nlp.NEGATIONS])
"""),
        code("""
# Why TF-IDF and not Bag of Words: the evidence, not the assertion. These
# terms appear in almost every document, so under raw counts they would
# dominate every vector and every cluster centroid.
#
# Everything from here runs on the audited corpus - `docs` was reassigned by
# relevance_audit above - so the themes are not diluted by the documents that
# concerned neither Uganda nor food systems.
clean_docs = [nlp.preprocess(t) for t in docs["text"].fillna("")]
clean_docs = [d for d in clean_docs if len(d.split()) >= 20]
print(f"{len(clean_docs):,} of {len(docs):,} audited documents survive the "
      f"20-token floor; the rest are abstract stubs too short to cluster")
display(nlp.document_frequency_evidence(clean_docs, top=12))
"""),
        code("""
from sklearn.feature_extraction.text import TfidfVectorizer

vectoriser = TfidfVectorizer(min_df=5, max_df=0.5, ngram_range=(1, 2),
                             sublinear_tf=True)
matrix = vectoriser.fit_transform(clean_docs)
print(f"TF-IDF matrix: {matrix.shape[0]:,} documents x "
      f"{matrix.shape[1]:,} terms")
print("min_df=5 drops terms in fewer than 5 documents (noise and typos); "
      "max_df=0.5 drops terms in over half the corpus (no discriminating "
      "power); 1-2 grams keep phrases such as 'food security'; sublinear tf "
      "dampens repeated terms in long documents.")
"""),
        why(
            marks="question 1, 5 marks",
            method="Lower-casing, tokenising on a letters-only pattern, "
                   "stop-word removal with negations retained, WordNet "
                   "lemmatisation, then TF-IDF with 1-2 grams and sublinear "
                   "term frequency.",
            alternatives="Bag of Words was rejected on the evidence shown "
                         "above: the near-ubiquitous terms would swamp every "
                         "vector. Stemming was rejected because the themes "
                         "must be readable by the stakeholder. The default "
                         "stop-word list was rejected unmodified because it "
                         "deletes negations, which in this corpus inverts "
                         "meaning. Word embeddings or a transformer were "
                         "rejected as disproportionate: the corpus is under a "
                         "thousand documents, and TF-IDF with readable terms "
                         "is interpretable, which is the whole point of the "
                         "exercise for this stakeholder.",
            output="The audit states the corpus composition in numbers - "
                   "roughly half the documents name Uganda, with the share "
                   "far higher in the World Bank subset than in Europe PMC - "
                   "so the corpus is described as it is rather than as the "
                   "query implied. The document-frequency table then "
                   "quantifies the Bag of Words problem rather than asserting "
                   "it, and the before/after passage shows the pipeline "
                   "keeping negations and producing real words.",
            deduction="Theme labels the officer can read in a meeting, and a "
                      "corpus where 'not food insecure' has not been silently "
                      "turned into 'food insecure'. The officer is also told "
                      "that half this evidence base is regional rather than "
                      "Ugandan, which is what decides how far a theme can be "
                      "carried into a local decision.",
        ),
        md("""
## 2. Clustering the corpus into themes  *[3 marks]*

*Author: `A12346`*
"""),
        code("""
k, k_table = nlp.choose_k(matrix, k_range=range(3, 11))
display(k_table)
print(f"\\nK chosen: {k}")
print(f"silhouette range across the whole grid: "
      f"{k_table['silhouette'].max() - k_table['silhouette'].min():.4f}")
"""),
        code("""
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=k, random_state=config.RANDOM_SEED, n_init=10)
labels = kmeans.fit_predict(matrix)
terms = nlp.top_terms(kmeans, vectoriser, n=10)
for cluster, words in terms.items():
    print(f"theme {cluster}  [{nlp.label_cluster(words)}]")
    print(f"    {', '.join(words)}")
"""),
        why(
            marks="question 2, 3 marks",
            method="K-means on the TF-IDF matrix, with K chosen by inspecting "
                   "silhouette and inertia across a grid, and the choice "
                   "ultimately justified on the interpretability of the top "
                   "terms.",
            alternatives="Supervised classification was rejected because the "
                         "corpus has no labels, and inventing labels by "
                         "keyword search would have been circular - the "
                         "classifier would then merely recover the keywords. "
                         "Within clustering, K-means was preferred to "
                         "hierarchical clustering for interpretability at this "
                         "scale (centroid top-terms read directly as themes) "
                         "and to LDA because LDA's mixed-membership output is "
                         "harder to present to a non-technical stakeholder.",
            output="**The silhouette scores are all about 0.01, with a range "
                   "of roughly 0.002 across the entire grid.** That is "
                   "reported plainly rather than dressed up: the corpus has no "
                   "well-separated cluster structure, which is expected for "
                   "TF-IDF vectors of topically overlapping documents in a "
                   "high-dimensional space. K is therefore NOT justified by "
                   "the silhouette - it is justified by the top terms being "
                   "readable and distinct, and that is stated as the "
                   "justification.",
            deduction="The themes are a navigational aid for the officer - a "
                      "way to find which literature discusses which commodity "
                      "- not a claim that the literature divides into K "
                      "natural groups. Presenting a silhouette of 0.01 as "
                      "evidence of structure would be misleading.",
        ),
        md("""
## 3. Linking the text to Parts A and B  *[3 marks]*

*Author: `A12345`*

Two routes, tested separately and reported honestly.

**Direct** - turn each commodity's theme profile into numeric features and
refit the machine learning model with them. **Indirect** - use the themes as
context in the prototype's recommendation panel.

The join key is **commodity**, chosen on measured coverage: commodity names
appear in about 35% of the corpus, district names in about 7%. A district-level
join would have linked almost nothing.
"""),
        code("""
text_features = nlp.commodity_text_features(docs.iloc[:len(clean_docs)],
                                            labels, k)
display(text_features.head(12))
"""),
        code("""
integration = nlp.test_direct_integration(text_features)
print(json.dumps(integration, indent=2, default=str))
"""),
        why(
            marks="question 3, 3 marks",
            method="The direct route is tested by refitting the same model "
                   "three ways - without text features, with them, and with "
                   "them replacing commodity identity - and then re-running "
                   "each configuration under several random seeds to measure "
                   "run-to-run noise.",
            alternatives="Reporting the with-text error against the "
                         "without-text error and stopping there was the "
                         "obvious move and would have been wrong: the "
                         "improvement is about 7 shillings of MAE, and the "
                         "spread across random seeds alone is about 16. "
                         "Without the seed check the notebook would have "
                         "claimed an effect that is smaller than its own "
                         "measurement noise.",
            output="The text features produce a small apparent improvement "
                   "that is **smaller than the run-to-run variation across "
                   "seeds**. The correct conclusion is that no effect has been "
                   "demonstrated, and that is what is recorded.",
            deduction="The literature corpus earns its place in this project "
                      "through the indirect route - giving the officer context "
                      "for why a commodity behaves as it does, such as cassava "
                      "mosaic and brown streak disease appearing in the cassava "
                      "theme - and not by making the forecast better. Claiming "
                      "a 7-shilling gain as a result of text mining would not "
                      "survive a single re-run with a different seed.",
        ),
        md("""
## 4. The prototype  *[5 marks]*

*Author: `A12346`*

`app/app.py` is a Streamlit decision-support tool for the District
Agricultural Officer. Launch it from the repository root:

    streamlit run app/app.py

It has the three parts the exam asks for: **inputs** (commodity, market, price
type, month being forecast, last observed price), a **prediction** with a 90%
interval, and a **recommendation panel** that turns the number into advice -
hold, sell, or no strong signal - with the drivers behind it, the relevant
literature theme, and a volatility warning when the selected market is in a
refugee settlement.

Nothing is trained in the app. It loads the saved artefact, which is what makes
it reproducible and fast, and is also why `GammaGLMModel` lives in its own
module: a class defined in a script that is run directly pickles as
`__main__.GammaGLMModel` and cannot be loaded anywhere else.
"""),
        code("""
# The app is a consumer of artefacts. Verify here that the artefact it needs
# exists and loads, so a broken demo is discovered now and not in front of the
# class.
import joblib

path = config.RECOMMENDED_MODEL_PKL
print(f"artefact : {path.name}  ({path.stat().st_size / 1024:,.0f} KB)")
model = joblib.load(path)
print(f"loads as : {type(model).__module__}.{type(model).__name__}")

import features as F
_, holdout = F.time_split(F.build_feature_frame(verbose=False))
one = holdout.iloc[[0]]
if hasattr(model, "predict_interval"):
    mean, lo, hi = model.predict_interval(one, level=0.90, n_sims=400)
    print(f"example  : {one['commodity'].iloc[0]} in "
          f"{one['market'].iloc[0]}, {one['date'].iloc[0]}")
    print(f"           actual {float(one['price'].iloc[0]):,.0f} UGX, "
          f"forecast {float(mean[0]):,.0f} UGX "
          f"[90%: {float(lo[0]):,.0f} to {float(hi[0]):,.0f}]")
else:
    print(f"forecast : {float(model.predict(one[F.feature_columns()])[0]):,.0f} UGX")
"""),
        md("""
> **Screenshots.** Paste two screenshots of the running app here before
> submission - one showing the inputs and forecast, one showing the
> recommendation panel - so the notebook evidences the prototype even when it
> is read without running it.
"""),
        why(
            marks="question 4, 5 marks",
            method="A Streamlit app that loads the saved artefact and renders "
                   "inputs, a forecast with an interval, and a recommendation "
                   "in the stakeholder's own terms.",
            alternatives="A notebook with widgets was rejected because the "
                         "officer will not run a notebook. A REST API was "
                         "rejected as the wrong deliverable for a stakeholder "
                         "who needs a screen, not an endpoint. Training inside "
                         "the app was rejected because it would make every page "
                         "load slow and non-reproducible.",
            output="A working tool that turns a price forecast into a hold or "
                   "sell recommendation, shows what drove it, and widens its "
                   "own warning when the market is in a refugee settlement.",
            deduction="The officer can use this in a meeting. Crucially the app "
                      "also states its own limits on screen - what it cannot "
                      "see, how it is monitored, and the ethical requirement "
                      "that forecasts reach farmer groups and the district "
                      "office at the same time, because a forecast released "
                      "only to traders weakens the bargaining position of the "
                      "farmers it is meant to help.",
        ),
        md("""
## 5. Recommendations and monitoring  *[4 marks]*

*Author: both*
"""),
        code("""
ml = json.loads((config.DATA_PROCESSED / "ml_results.json").read_text(encoding="utf-8"))
for section, items in ml["reflection"].items():
    print(f"\\n{section.replace('_', ' ').upper()}")
    for item in items:
        print(f"  - {item}")
print()
print(pd.read_csv(config.DATA_PROCESSED / "final_comparison.csv").to_string(index=False))
"""),
        md("""
### Recommendations to the District Agricultural Officer

1. **Adopt the Gamma GLM, and publish the interval with every number.** It
   beats 'quote last month's price' by about 7% on mean absolute error, and
   unlike the machine learning alternative it comes with coefficients that can
   be stated in a meeting and intervals that are approximately calibrated.
2. **Report settlement and host-community markets separately.** Settlement
   prices move about 1.5 times as sharply month-to-month. One headline accuracy
   figure for both would overstate reliability in exactly the markets where the
   stakes are highest.
3. **Quote medians and percentage changes in farmer bulletins, never means.**
   At skewness above four, the mean price is a number most farmers will never
   be offered.
4. **Fund the data the model is missing before funding a better model.** The
   ablation study shows the forecast is driven almost entirely by price
   persistence; more market metadata will not help. Rainfall, transport and
   fuel costs, harvest calendars and market arrivals would.
5. **Release forecasts to farmer groups and the district office
   simultaneously.** This is an ethical requirement, not a courtesy: a price
   forecast held only by traders widens the information asymmetry this project
   exists to narrow.

### Monitoring plan

| Signal | Threshold | Action |
|---|---|---|
| Rolling 3-month MAE vs persistence baseline | above baseline for 2 consecutive months | withdraw, do not patch |
| Prediction-interval coverage | drifts from nominal 90% | recalibrate intervals |
| PSI on any top-5 feature | above 0.2 | investigate drift, consider retraining |
| Unseen category fallback rate | rising trend | market or commodity mix has changed |
| Data freshness | no new HDX month within 45 days | alert; do not forecast on stale inputs |
| Scheduled refresh | quarterly regardless | champion-challenger on the same held-out months |
"""),
        why(
            marks="question 5, 4 marks",
            method="Five recommendations, each traced to a specific result in "
                   "Parts A to C, and a monitoring table with a numeric "
                   "threshold and a named action for every signal.",
            alternatives="Recommending the most accurate model was rejected: "
                         "the gap is about one shilling on a typical price of "
                         "roughly 2,400, which is smaller than the movements "
                         "the officer acts on. Recommending 'monitor the model' "
                         "without thresholds was rejected because it cannot be "
                         "complied with or audited.",
            output="A decision the district office can act on, with the "
                   "conditions for switching the tool off stated as plainly as "
                   "the conditions for using it.",
            deduction="The officer gets a tool, the margin within which to "
                      "trust it, and the explicit instruction to stop using it "
                      "when it stops beating last month's price. The most "
                      "valuable recommendation is the fourth one, which "
                      "redirects spending from modelling towards the data that "
                      "would actually improve the forecast.",
        ),
    ]
    return _nb(cells)


# ---------------------------------------------------------------------------
def _nb(cells: list) -> nbformat.NotebookNode:
    nb = new_notebook(cells=cells)
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": sys.version.split()[0]},
    }
    return nb


BUILDERS = {
    "01_PartA_framing_data_eda.ipynb": notebook_01,
    "02_PartB_statistical_modelling.ipynb": notebook_02,
    "03_PartB_machine_learning.ipynb": notebook_03,
    "04_PartC_nlp_integration.ipynb": notebook_04,
}


def has_executed_output(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        nb = nbformat.read(path, as_version=4)
    except Exception:
        return False
    return any(c.get("outputs") for c in nb.cells if c.cell_type == "code")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true",
                        help="run the notebooks after writing them")
    parser.add_argument("--force", action="store_true",
                        help="overwrite notebooks that already hold output")
    parser.add_argument("--only", default=None,
                        help="build one notebook, by filename prefix e.g. 01")
    args = parser.parse_args()

    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    written = []
    for name, builder in BUILDERS.items():
        if args.only and not name.startswith(args.only):
            continue
        path = NOTEBOOKS / name
        if has_executed_output(path) and not args.force:
            print(f"SKIP  {name}  (already holds executed output; "
                  f"--force to overwrite)")
            continue
        nb = builder()
        # Give every cell an id before validating; without this nbformat warns
        # on each notebook and will eventually refuse them outright.
        nbformat.validator.normalize(nb)
        nbformat.validate(nb)
        nbformat.write(nb, path)
        n_code = sum(1 for c in nb.cells if c.cell_type == "code")
        n_just = sum(1 for c in nb.cells if c.cell_type == "markdown"
                     and c.source.startswith("### Justification"))
        print(f"wrote {name}  {len(nb.cells)} cells "
              f"({n_code} code, {n_just} justification)")
        written.append(path)

    if args.execute and written:
        from nbclient import NotebookClient

        for path in written:
            print(f"\nexecuting {path.name} ...")
            nb = nbformat.read(path, as_version=4)
            client = NotebookClient(
                nb, timeout=1800, kernel_name="python3",
                resources={"metadata": {"path": str(NOTEBOOKS)}},
                allow_errors=False,
            )
            client.execute()
            nbformat.write(nb, path)
            print(f"  executed {path.name}")


if __name__ == "__main__":
    main()
