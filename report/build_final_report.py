"""Build the final business report (PDF).

Reuses the layout helpers of report/build_report.py (the interim report
generator). The report is written here as HTML and printed to PDF with headless
Chrome (or Edge).

Where the numbers come from:
  * sections 3-6 (registration, EDA, preparation, modelling): the executed
    notebook, sections 2-9
  * sections 7-10 (deployment, workflow, output evaluation, recommendations):
    read live from the executed notebook's output tables, from
    models/model_metadata.json (the model the pipeline committed) and from the
    GitHub API responses the notebook saved in report/evidence/
  * the appendix: live source code, folder tree and script output

Run from the repository root, after executing the notebook:

    python report/build_final_report.py

Build-only dependency: pypdf (page numbers in the contents).
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_report as br  # noqa: E402
from build_report import box, code_block, esc, fig, h, table, ul  # noqa: E402

ROOT = br.ROOT
REPORT_DIR = br.REPORT_DIR
NOTEBOOK = ROOT / "notebooks" / "predictive_maintenance.ipynb"
EVIDENCE = REPORT_DIR / "evidence"

LEARNER = br.LEARNER
PROJECT = br.PROJECT
REPO_URL = br.REPO_URL
APP_URL = "https://project3-engine-predictive-maintenance.streamlit.app"
REPORT_DATE = "11 December 2026"

br.HTML_OUT = REPORT_DIR / "_final_report_build.html"
br.PDF_OUT = REPORT_DIR / "JyotirmoyPramanik_Project3_PredictiveMaintenance_FinalReport.pdf"
br.FIG_TITLES.update({
    17: ("fig17_app_response_curve.png", "What the app returns as engine speed and fuel pressure change"),
    18: ("fig18_github_repository.png", "GitHub repository: folder structure on the main branch"),
    19: ("fig19_github_workflow_run.png", "GitHub Actions: executed workflow with all five jobs passed"),
    20: ("fig20_github_actions_history.png", "GitHub Actions: history of pipeline runs"),
    21: ("fig21_streamlit_app_prediction.png", "Streamlit Community Cloud: the deployed app returning a prediction"),
    22: ("fig22_streamlit_app_batch.png", "Streamlit Community Cloud: scoring a CSV file of engines in the deployed app"),
    23: ("fig23_gains_and_deciles.png", "Value of ranking engines by predicted risk (test set)"),
})
CSS = br.CSS.replace("Interim report", "Final report") + """
.box { break-inside: avoid; }
.toc .cols2 { columns: 2; column-gap: 9mm; }
.toc .cols2 .entry, .toc .cols2 .lst { break-inside: avoid; }
.toc .entry { font-size: 9.2pt; margin: 0.5mm 0; }
.toc .entry.l2 { margin-top: 1.4mm; }
.toc .lst { font-size: 8.4pt; }
.toc .lst b { min-width: 16mm; }
"""


# --------------------------------------------------------------------------- #
# Live inputs                                                                   #
# --------------------------------------------------------------------------- #
def notebook_tables() -> dict[str, tuple[int, list[list[str]]]]:
    """title -> (notebook table number, body rows) for every numbered table in the executed notebook."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    out: dict[str, tuple[int, list[list[str]]]] = {}

    def clean(cell: str) -> str:
        return html.unescape(re.sub(r"<.*?>", "", cell)).strip()

    for cell in nb["cells"]:
        title = None
        for o in cell.get("outputs", []):
            data = o.get("data", {})
            if "text/markdown" in data:
                m = re.match(r"\*\*Table (\d+): (.*)\*\*", "".join(data["text/markdown"]).strip())
                if m:
                    title = (int(m.group(1)), m.group(2))
            elif "text/html" in data and title and "<tbody" in "".join(data["text/html"]):
                body = "".join(data["text/html"]).split("<tbody>", 1)[1]
                rows = [[clean(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, flags=re.S)]
                        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", body, flags=re.S)]
                out[title[1]] = (title[0], [r for r in rows if r])
                title = None
    return out


NB_TABLES = notebook_tables()


def nb(title_part: str) -> tuple[int, list[list[str]]]:
    """Notebook table whose title contains title_part."""
    hits = [v for k, v in NB_TABLES.items() if title_part.lower() in k.lower()]
    if len(hits) != 1:
        raise SystemExit(f"ERROR: expected one notebook table matching {title_part!r}, found {len(hits)}. "
                         "Execute the notebook first.")
    return hits[0]


META = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
RUNS = sorted(json.loads((EVIDENCE / "workflow_runs.json").read_text(encoding="utf-8"))["workflow_runs"],
              key=lambda r: r["run_number"])
LATEST = max((r for r in RUNS if r["conclusion"] == "success"), key=lambda r: r["run_number"])
LATEST_JOBS = sorted(json.loads((EVIDENCE / "latest_run_jobs.json").read_text(encoding="utf-8"))["jobs"],
                     key=lambda j: j["started_at"])
RUN_URL = LATEST["html_url"]


def _secs(a: str, b: str) -> float:
    from datetime import datetime
    f = "%Y-%m-%dT%H:%M:%SZ"
    return (datetime.strptime(b, f) - datetime.strptime(a, f)).total_seconds()


def num(text: str) -> float:
    return float(text.replace(",", "").replace("%", "").replace("+", ""))


# Deployed (pipeline-committed) model at its threshold
T = META["test_at_threshold"]
N_TEST = META["n_test"]
FLAGGED = T["tp"] + T["fp"]
N_FAULTY = T["tp"] + T["fn"]
N_HEALTHY = T["tn"] + T["fp"]
SAVED = N_TEST - FLAGGED
THR = META["threshold"]


# --------------------------------------------------------------------------- #
# Content                                                                       #
# --------------------------------------------------------------------------- #
def cover() -> str:
    return f"""
<section class="cover">
  <div class="kicker">Capstone Project AIML · Final Report</div>
  <h1 class="title">Predicting Engine Maintenance Needs from Sensor Data</h1>
  <div class="subtitle">{PROJECT}</div>
  <div class="rule"></div>
  <table class="meta">
    <tr><td>Learner</td><td>{LEARNER}</td></tr>
    <tr><td>Report</td><td>Final report: data registration, exploratory data analysis, data preparation, model building with experiment tracking, model deployment, automated workflow, output evaluation and recommendations</td></tr>
    <tr><td>Date</td><td>{REPORT_DATE}</td></tr>
    <tr><td>Repository</td><td>{REPO_URL}</td></tr>
    <tr><td>Deployed app</td><td>{APP_URL}</td></tr>
    <tr><td>Companion file</td><td>JyotirmoyPramanik_Project3_PredictiveMaintenance_Notebook.html (executed notebook with all code and outputs)</td></tr>
  </table>
  <div class="cover-key">
    <div><b>19,535</b><span>engine sensor snapshots</span></div>
    <div><b>0.70</b><span>ROC-AUC of the deployed XGBoost model</span></div>
    <div><b>5 jobs</b><span>automated from data check to deployed model</span></div>
    <div><b>{nb("Inspecting the highest-risk")[1][0][4]}</b><span>fault rate in the top 10% of engines by predicted risk</span></div>
  </div>
</section>"""


def contents_page() -> str:
    return ('<section class="toc newpage"><h2 class="plain">Contents</h2><div class="cols2">[[TOC]]</div>'
            '<h2 class="plain" style="margin-top:6mm">List of figures</h2><div class="cols2">[[LOF]]</div>'
            '<p class="tnote">Figure numbers are those of the executed notebook, so every figure can be traced to the code that '
            'produced it. Figures not shown in the main body are in Appendix D.</p>'
            '<h2 class="plain" style="margin-top:6mm">List of tables</h2><div class="cols2">[[LOT]]</div></section>')


def executive_summary() -> str:
    cap = nb("Inspecting the highest-risk")[1]
    half = next(r for r in cap if r[0] == "50%")
    be = nb("Break-even")[1]
    be90 = next(r for r in be if "0.90" in r[0])
    t = table("glance", "Key results at a glance", ["Area", "Result", "What it means for the business"], [
        ["Data", "19,535 engine snapshots, 6 sensors, 63.1% labelled <i>needs maintenance</i>; clean apart from one impossible reading",
         "A large maintenance backlog: deciding <i>which</i> engines to inspect first matters as much as detection"],
        ["Strongest signal", "Low engine speed: 81.9% of engines below 600 rpm need maintenance",
         "A simple, explainable early-warning rule for operators"],
        ["Model", f"XGBoost, selected from six tuned tree models; test ROC-AUC {T['roc_auc']:.3f} (no-skill baseline 0.500); 101 parameter sets logged in MLflow",
         "A real but moderate ranking skill: good for prioritising, not for clearing engines"],
        ["Alert setting", f"Threshold {THR:.3f}: catches {T['recall']:.1%} of faulty test engines with {SAVED:,} fewer inspections ({SAVED / N_TEST:.0%})",
         f"Cheaper than inspecting everything only if a missed fault costs less than about {be90[3]} inspections"],
        ["Ranking value", f"Top 10% of engines by risk: {cap[0][4]} are faulty. With capacity for half the fleet: {half[2]} faults found vs {half[3]} in random order",
         f"{half[6]} faults found for the same workshop effort"],
        ["Deployment", "Streamlit app on Streamlit Community Cloud: single-engine form and fleet CSV scoring",
         "Technicians and planners can use the model from a browser"],
        ["Automation", f"GitHub Actions pipeline of five jobs; {len(RUNS)} runs, all successful; the model is committed to <code>main</code> by the pipeline",
         "Retraining and redeployment need no manual work and every model is traceable"],
    ], align="lll", cls="wide")
    return f"""
{h(2, "1", "Executive summary", new_page=True)}
<p><b>Problem.</b> Unplanned engine failures cause costly repairs, downtime and safety risks for owners and fleet operators.
This project delivers a working predictive-maintenance solution: a model that reads six engine sensors and flags engines that
<b>need maintenance</b>, an app that staff can use from a browser, and an automated pipeline that retrains and republishes the model [1].</p>
<p><b>What the data shows.</b> The 19,535 engine snapshots are clean, and <b>63.1% are labelled as needing maintenance</b>. Engine speed is by far the
strongest warning sign: the fault rate falls from 84.2% in the slowest fifth of engines to 46.5% in the fastest. High fuel pressure is a
second signal. Each sensor alone is weak, but together they separate fault rates from 35% to 89%.</p>
<p><b>What was built.</b> A validation script registers the dataset and stops the pipeline on bad data. A preparation script cleans the data and
makes a stratified 80/20 split. Six tree-based models were tuned over 101 parameter sets with every trial logged in MLflow, and
<b>XGBoost</b> was selected. A <b>Streamlit app</b>, deployed on Streamlit Community Cloud, loads the model from the repository, stores
the user's readings in a DataFrame and returns the maintenance decision. A <b>GitHub Actions workflow</b> runs registration, preparation,
training, an app test and the model commit on every push, and the app redeploys from the <code>main</code> branch.</p>
{t}
<p><b>Recommendation.</b> Use the model's score to <b>order the inspection queue</b>, highest risk first. That is where it adds clear value:
the same workshop capacity finds about a fifth more faults. Do not use it to excuse engines from inspection unless a missed fault is
cheap, because nearly two-thirds of engines need maintenance and even the lowest-risk tenth is faulty about a third of the time. Add a simple
low-speed rule for operators, add sensor-health checks, and collect sensor history and repair outcomes so the automated pipeline can
retrain a stronger model (section 10).</p>
"""


def business_context() -> str:
    return f"""
{h(2, "2", "Business context and objective", new_page=True)}
<p><b>Context.</b> Vehicle breakdowns and engine failures lead to expensive repairs, operational downtime and safety risks for individual
owners and fleet operators. Manufacturers, fleet managers and service providers want to use engine health readings such as speed,
temperatures and pressures to predict when an engine needs maintenance, so the work happens <i>before</i> the failure [1]. The sensor
values in the data are consistent with both small engines (lawnmowers, generators, compact machinery) and larger vehicle engines.</p>
<p><b>Objective.</b> Build and deploy a model that classifies an engine as <b>needs maintenance (class 1)</b> or <b>operating normally
(class 0)</b> from six sensor readings, to reduce unplanned breakdowns, extend engine life, schedule maintenance better and give
operators data-driven insight.</p>
<p><b>How success is measured.</b> The two errors have different costs. A <b>missed fault</b> (false negative) leaves a failing engine in
service and risks a breakdown; it is the expensive error. A <b>needless inspection</b> (false positive) costs technician time. The model
is therefore judged on how well it <b>ranks</b> engines by risk (ROC-AUC) and on the inspections it saves while still catching at
least 90% of faulty engines. Plain accuracy is a weak measure: a rule that flags every engine is already 63.1% accurate, and every
model is compared with that rule.</p>
<p><b>Scope.</b> This final report covers the whole project: data registration, exploratory data analysis (EDA), data preparation, model
building with experiment tracking, deployment, the automated workflow, output evaluation and recommendations. Code and raw outputs are in the
Appendix and in the companion executed notebook (HTML).</p>
"""


def data_registration() -> str:
    t_checks = table("regchecks", "Dataset registration checks and results", ["Check", "Rule", "Result"], [
        ["File present", "<code>data/engine_data.csv</code> exists and can be read", "Passed"],
        ["Expected columns", "Exactly the 7 expected columns: 6 sensors + <code>Engine Condition</code>", "Passed: all 7 present, none extra"],
        ["Data types and values", "Every column numeric; no negative readings; more than 0 rows", "Passed: 19,535 rows"],
        ["Target values", "Only {0, 1}, both classes present", "Passed: 7,218 normal / 12,317 faulty"],
        ["Missing values / duplicates", "Warn if present", "None found"],
        ["Plausibility", "Warn if coolant temp &gt; 120 °C, lub oil temp &gt; 150 °C or rpm &gt; 8,000", "1 warning: one coolant reading of 195.5 °C"],
        ["Registry", "Write <code>data/dataset_registry.json</code>: SHA-256, rows, columns, class counts", "Written; the pipeline fails if it is out of date"],
    ], align="lll")
    return f"""
{h(2, "3", "Data registration")}
{h(3, "3.1", "Methodology")}
<p>The project uses one <b>master folder</b>, which is also the root of the GitHub repository, with a <b><code>data</code> subfolder</b>
that holds the dataset CSV (<code>data/engine_data.csv</code>, 1.3 MB). The dataset is <b>registered</b> by a validation script,
<code>src/register_data.py</code>. The script defines the expected columns, loads the CSV, checks columns, types and values, and
<b>prints a summary</b> (shape, types, missing values, duplicates, descriptive statistics and class balance; Appendix A.1). A breach of
the data contract makes the script exit with an error. It also writes a registry file with the dataset's fingerprint. The same script is the
<b>first job</b> of the GitHub Actions pipeline, so invalid or changed data stops the pipeline before any model is trained.</p>
{h(3, "3.2", "Results")}
{t_checks}
{box("Business implications", ul([
    "<b>Bad data cannot silently reach the model:</b> a data drop with a missing sensor or corrupted values stops the pipeline at registration, in about a minute.",
    "<b>Every model can be traced to its data:</b> the registry fingerprint ties each model to the exact dataset version, which supports audits."]))}
"""


def eda() -> str:
    t_dict = table("dict", "Data dictionary and summary statistics", ["Column", "Description", "Unit", "Min", "Median", "Mean", "Max", "Skew"], [
        ["<code>Engine rpm</code>", "Engine speed", "rpm", "61", "746", "791.2", "2,239", "0.94"],
        ["<code>Lub oil pressure</code>", "Lubricating oil pressure", "bar", "0.00", "3.16", "3.30", "7.27", "0.20"],
        ["<code>Fuel pressure</code>", "Fuel supply pressure", "bar", "0.00", "6.20", "6.66", "21.14", "1.22"],
        ["<code>Coolant pressure</code>", "Coolant pressure", "bar", "0.00", "2.17", "2.34", "7.48", "1.31"],
        ["<code>lub oil temp</code>", "Lubricating oil temperature", "°C", "71.32", "76.82", "77.64", "89.58", "1.50"],
        ["<code>Coolant temp</code>", "Coolant temperature", "°C", "61.67", "78.35", "78.43", "195.53", "0.40"],
        ["<code>Engine Condition</code>", "Target: 0 = operating normally, 1 = needs maintenance", "class", "0", "1", "0.63", "1", "–"],
    ], align="lllrrrrr",
        note="n = 19,535 for every column; no missing values, no duplicate rows, all columns numeric. Source: program brief [1]. The brief gives pressures in “bar or kPa”; the observed range (0–21) is only plausible in bar. Notebook Tables 2–3.")
    t_class = table("byclass", "Sensor readings by class and strength of association with the target",
                    ["Sensor", "Median normal", "Median faulty", "Point-biserial r", "Mann–Whitney p", "Fault rate, lowest → highest quintile"], [
        ["engine_rpm", "843.0", "690.0", "−0.268", "&lt; 1e-300", "84.2% → 46.5%"],
        ["fuel_pressure", "5.824", "6.421", "+0.116", "8.1e-78", "51.5% → 69.7%"],
        ["lub_oil_temp", "77.09", "76.66", "−0.094", "1.2e-58", "72.3% → 57.8%"],
        ["lub_oil_pressure", "3.067", "3.214", "+0.061", "1.5e-18", "see Figure 5"],
        ["coolant_temp", "78.77", "78.10", "−0.046", "9.0e-11", "see Figure 5"],
        ["coolant_pressure", "2.182", "2.158", "−0.024", "0.080", "flat"],
    ], note="Sorted by strength of association. Mann–Whitney U [9] is used because several sensors are skewed. Notebook Table 5 and Figure 5.")
    t_rpm = table("rpmband", "Fault rate by engine-speed band", ["Engine rpm band", "0–299", "300–499", "500–599", "600–699", "700–799", "800–899", "900–999", "1,000–1,199", "1,200–1,499", "1,500+"], [
        ["Engines", "22", "2,189", "2,853", "3,248", "3,033", "2,546", "1,895", "2,044", "1,380", "325"],
        ["Needs maintenance", "100.0%", "87.2%", "77.7%", "68.3%", "62.7%", "54.1%", "48.9%", "50.3%", "42.9%", "37.5%"],
    ], cls="small", note="Overall rate 63.1%. Notebook Table 6 (shown as Figure 6 in Appendix D).")
    t_ins = table("insights", "EDA insights and business implications", ["#", "Insight", "Evidence", "Business implication"], [
        ["1", "<b>Low engine speed is the strongest warning sign</b>", "r ≈ −0.27; 84.2% fault rate in the slowest rpm quintile vs 46.5% in the fastest; 81.9% below 600 rpm; 100% below 300 rpm", "Use sustained low-rpm operation (below about 600 rpm) as a simple inspection trigger"],
        ["2", "<b>High fuel pressure raises risk</b>", "r ≈ +0.12; 71.8% fault rate above 15 bar", "Monitor fuel-system pressure as a secondary trigger"],
        ["3", "<b>Most engines in the data need maintenance</b>", "63.1% class 1", "Prioritising the inspection queue matters as much as detection"],
        ["4", "<b>Some readings look like sensor faults</b>", "A coolant reading of 195.5 °C; near-zero pressures with fault rates at or below average (44–60%)", "Add sensor-health checks so faulty sensors don't trigger or hide alerts"],
        ["5", "<b>Signals are weak individually but independent, and they add up</b>", "All sensor-to-sensor |r| &lt; 0.1; 35% → 89% fault rate across rpm × fuel-pressure cells", "A multivariate tree-based model is needed; expect a modest lift over the 63% baseline"],
    ], align="llll", cls="wide")
    return f"""
{h(2, "4", "Exploratory data analysis")}
{h(3, "4.1", "Data collection and background")}
<p>The dataset, <code>engine_data.csv</code>, was provided by the program as part of the capstone brief [1]. Each row is one snapshot of an
engine's six sensor readings with a label saying whether the engine needs maintenance. There are no timestamps or engine identifiers, so
each snapshot is treated as an independent observation.</p>
{h(3, "4.2", "Methodology")}
<p>The analysis was done in Python with pandas [11], SciPy [10], matplotlib and seaborn [14] (notebook sections 3–7) in four layers.
<b>Data overview:</b> shape, types, completeness and summary statistics. <b>Univariate:</b> class balance, histograms and boxplots, outliers
by the 1.5 × IQR rule. <b>Bivariate:</b> each sensor compared between classes (medians, point-biserial correlation, Mann–Whitney U test)
and fault rates by sensor quintile and operating band. <b>Multivariate:</b> correlation matrices, a pairplot, and a two-way fault-rate
heatmap of the two strongest sensors. With 19,535 rows even tiny differences are statistically significant, so the analysis focuses on
<b>effect sizes</b> rather than p-values.</p>
{h(3, "4.3", "Data overview")}
{t_dict}
<p><b>Observations.</b> The data has 19,535 snapshots, six numeric sensors and a binary target, with <b>no missing values and no duplicates</b>.
There is no ID column and no column that leaks the answer, so all six sensors are candidate features. The ranges are physically plausible
except one coolant temperature of <b>195.5 °C</b>, which points to a faulty sensor.</p>
{h(3, "4.4", "Univariate analysis")}
{fig(2, "Speed, fuel pressure and coolant pressure are right-skewed; lub oil pressure has two peaks; lub oil temperature has a second cluster at 80–88 °C.", "88%")}
<p><b>Observations.</b> <b>63.1%</b> of engines (12,317) need maintenance and 36.9% (7,218) are normal (Figure 1, Appendix D). The positive
class is the majority, so a model that always says “needs maintenance” is already 63.1% accurate. <b>Engine speed</b> is right-skewed with
a median of 746 rpm. <b>Lub oil pressure is bimodal</b> (peaks near 2.6 and 3.9 bar), which fits the brief's mix of small and large
engines. <b>Fuel and coolant pressure</b> have long upper tails, and <b>lub oil temperature</b> has a second cluster at 80–88 °C that the
IQR rule flags as outliers (13.4%) although the values are believable.</p>
{box("Business implications", ul([
    "With almost two-thirds of snapshots flagged, <b>deciding which engines to inspect first</b> is as valuable as detecting faults.",
    "The pressure and temperature tails are real operating extremes, so they are kept. Only physically impossible readings are treated as sensor faults."]))}
{h(3, "4.5", "Bivariate analysis")}
{t_class}
{fig(5, "The fault rate falls steadily with engine speed and rises with fuel pressure; coolant pressure is flat.", "88%")}
{t_rpm}
<p><b>Observations.</b> <b>Engine speed is the strongest single indicator</b>: faulty engines run slower (median 690 vs 843 rpm), all 22
engines below 300 rpm need maintenance, and 81.9% of the 5,064 engines below 600 rpm do. <b>Fuel pressure is second</b>: 71.8% of
engines above 15 bar need maintenance. Faulty engines also run slightly cooler. <b>Coolant pressure shows no significant difference</b>
between classes. The classes overlap heavily for every sensor, so no single threshold separates them.</p>
{box("Business implications", ul([
    "<b>Low engine speed is the clearest early-warning signal</b> and makes a simple, explainable inspection trigger.",
    "No single sensor is enough, so a <b>model that combines the sensors</b> is needed."]))}
{h(3, "4.6", "Multivariate analysis")}
{fig(10, "The fault rate ranges from 35% (high speed, low fuel pressure) to 89% (low speed, high fuel pressure).", "74%")}
<p><b>Observations.</b> The sensors are almost independent: the largest correlation between two sensors is 0.073, so there is no
multicollinearity and no redundant sensor (Figures 7–9, Appendix D). Engine speed and fuel pressure <b>add up</b>: within every
fuel-pressure band the fault rate rises as speed falls, and together they span 35% to 89%, much wider than either alone.</p>
{box("Business implications", ul([
    "The signal is spread over several weak, independent sensors with thresholds and combined effects. <b>Tree-based ensembles</b> suit this.",
    "The realistic goal is a <b>useful lift over the 63% baseline</b>, expressed in inspections saved and faults caught."]))}
{h(3, "4.7", "Insights from the EDA")}
{t_ins}
"""


def data_preparation() -> str:
    t_rules = table("rules", "Data cleaning decisions", ["Item", "Rule", "Reason (evidence from the EDA)", "Rows removed"], [
        ["Missing values, duplicate rows", "Drop (safeguard)", "None found", "0"],
        ["Implausible coolant temperature", "Drop rows above <b>120 °C</b>", "195.5 °C is physically implausible for a liquid-cooled engine: a faulty sensor", "1"],
        ["Near-zero pressures, IQR outliers", "<b>Keep</b>", "Plausible states and real long tails; fault rates in these bands are at or below average", "0"],
        ["Unnecessary columns", "<b>None to remove</b>", "No ID, timestamp or leakage column; sensors are nearly independent (max |r| = 0.073)", "–"],
        ["Column names; scaling", "Rename to snake_case; no scaling", "Code-friendly names; tree models don't depend on scale", "–"],
    ], align="lllr", cls="wide", note="19,535 rows in, 19,534 rows out. Notebook Tables 8–9.")
    t_split = table("split", "Train and test split sizes and class balance", ["Split", "Rows", "Normal (0)", "Faulty (1)", "Faulty share"], [
        ["Train (80%)", "15,627", "5,774", "9,853", "63.05%"], ["Test (20%)", "3,907", "1,444", "2,463", "63.04%"],
    ], note="Stratified on the target, <code>random_state = 42</code>. Kolmogorov–Smirnov tests find no difference between the train and test distribution of any sensor (p = 0.31 to 0.86; Figure 11, Appendix D). Notebook Tables 10–11.")
    return f"""
{h(2, "5", "Data preparation", new_page=True)}
{h(3, "5.1", "Methodology")}
<p>The preparation logic lives in one script, <code>src/prepare_data.py</code>, so the notebook (section 8) and the pipeline run the same code. The script:</p>
<ol>
<li><b>Loads</b> <code>data/engine_data.csv</code> directly from the repository's <code>data</code> folder and re-applies the registration checks.</li>
<li><b>Cleans</b> the data with the rules in [[T:rules]], each based on evidence from the EDA, and keeps only the modelling columns.</li>
<li><b>Splits</b> the cleaned data into training (80%) and test (20%) sets, stratified on the target, with a fixed seed.</li>
<li><b>Saves</b> <code>data/train.csv</code> and <code>data/test.csv</code> locally. They are generated files, so they are not committed to git.</li>
</ol>
<p>In GitHub Actions the <code>prepare</code> job runs this script and <b>uploads the two files as the workflow artifact
<code>splits</code></b>. The <code>train</code> job downloads that artifact, so training always uses the splits made in the same run.</p>
{h(3, "5.2", "Results")}
{t_rules}
{t_split}
<p><b>Observations.</b> Cleaning removed <b>one row</b> out of 19,535. The stratified split gives 15,627 training and 3,907 test rows with
the same class balance, and the test set is a fair sample of the same population. The pipeline produced the identical split on the Linux runner.</p>
{box("Business implications", ul([
    "Performance measured on the test set should carry over to new engines from the same fleet, and cleaning was deliberately minimal, so the model learns from the full range of real conditions.",
    "Every retraining uses identical, reproducible splits, because the same script runs in the pipeline."]))}
"""


def modelling() -> str:
    t_cmp = table("cmp", "Model comparison against the baseline (sorted by cross-validated ROC-AUC)",
                  ["Model", "Tuned hyper-parameters", "Sets tried", "CV ROC-AUC", "± std", "Test ROC-AUC", "Test PR-AUC", "F1 @0.5", "Threshold", "Recall", "Precision", "Missed faults"], [
        ["<b>XGBoost (selected)</b> [3]", "trees, learning rate, depth, row and column subsample, min child weight, L2", "20", "<b>0.703</b>", "0.006", "<b>0.702</b>", "<b>0.800</b>", "0.764", "0.467", "0.901", "0.673", "244"],
        ["Gradient boosting [6]", "trees, learning rate, depth, subsample, min leaf", "12", "0.702", "0.006", "0.700", "0.798", "0.763", "0.467", "0.901", "0.675", "243"],
        ["AdaBoost [7]", "trees, learning rate, base-tree depth", "12", "0.701", "0.006", "0.700", "0.798", "0.763", "0.464", "0.907", "0.674", "229"],
        ["Random forest [5]", "trees, depth, min leaf, max features, class weight", "15", "0.700", "0.006", "0.696", "0.792", "0.761", "0.461", "0.900", "0.675", "247"],
        ["Bagging [8]", "trees, sample share, feature share, min leaf", "12", "0.694", "0.008", "0.693", "0.789", "0.774", "0.512", "0.903", "0.668", "238"],
        ["Decision tree", "depth, min leaf, criterion, class weight", "30", "0.687", "0.008", "0.676", "0.769", "0.681", "0.315", "0.899", "0.666", "248"],
        ["Baseline (flag every engine)", "none", "–", "0.500", "0.000", "0.500", "0.630", "0.773", "–", "1.000", "0.630", "0"],
    ], cls="small wide", align="llrrrrrrrrrr",
        note="CV = 5-fold stratified cross-validation on the training split; selection uses the CV ROC-AUC column only. “@0.5” = default cut-off. Threshold, recall, precision and missed faults are on the 3,907 test engines at each model's tuned threshold. 101 parameter sets in total. Notebook Table 12 (local run).")
    t_thr = table("thr", "Decision threshold: recall target vs missed faults and inspections saved (test set, 3,907 engines)",
                  ["Policy", "Threshold", "Recall", "Precision", "Engines flagged", "Faults missed (FN)", "Needless inspections (FP)", "Inspections saved"], [
        ["Baseline: flag every engine", "–", "1.000", "0.630", "3,907", "0", "1,444", "0"],
        ["Recall target 0.95", "0.418", "0.951", "0.658", "3,561", "121", "1,219", "346"],
        ["<b>Recall target 0.90 (chosen)</b>", "<b>0.467</b>", "<b>0.901</b>", "<b>0.673</b>", "<b>3,295</b>", "<b>244</b>", "<b>1,076</b>", "<b>612</b>"],
        ["Recall target 0.85", "0.502", "0.853", "0.689", "3,049", "361", "947", "858"],
        ["Recall target 0.80", "0.532", "0.813", "0.708", "2,828", "461", "826", "1,079"],
    ], cls="wide", note="Each threshold is chosen on out-of-fold training predictions, then applied once to the test set. Notebook Tables 15–16.")
    t_imp = table("imp", "XGBoost feature importance", ["Sensor", "engine_rpm", "fuel_pressure", "lub_oil_temp", "lub_oil_pressure", "coolant_pressure", "coolant_temp"], [
        ["Permutation importance (drop in test ROC-AUC)", "0.1378", "0.0275", "0.0145", "0.0131", "0.0035", "0.0027"],
        ["Built-in importance (gain share)", "0.526", "0.166", "0.122", "0.079", "0.055", "0.052"],
    ], note="Permutation importance: 20 shuffles of each sensor on the test set. Notebook Table 17.")
    return f"""
{h(2, "6", "Model building with experiment tracking", new_page=True)}
{h(3, "6.1", "Methodology")}
<p>Training lives in <code>src/train_model.py</code>, so the notebook (section 9) and the <code>train</code> job in GitHub Actions run the same code.</p>
<ol>
<li><b>Load the data.</b> The script loads <code>data/train.csv</code> and <code>data/test.csv</code>. In the pipeline, the <code>train</code>
job first downloads them from the <b><code>splits</code> workflow artifact</b> made by the <code>prepare</code> job.</li>
<li><b>Define the models and parameters.</b> A majority-class baseline plus six tree-based classifiers (decision tree, bagging, random forest,
AdaBoost, gradient boosting, XGBoost), each with a grid of hyper-parameter values ([[T:cmp]]).</li>
<li><b>Tune.</b> <code>RandomizedSearchCV</code> [2] samples parameter sets from each grid (101 in total) and scores each with
5-fold stratified cross-validation on the training split only.</li>
<li><b>Select on cross-validated ROC-AUC</b> [12], which measures how well a model ranks faulty engines above healthy ones. F1 at the default
cut-off cannot be used: the flag-everything baseline scores F1 = 0.773, higher than every real model at 0.5.</li>
<li><b>Set the operating threshold</b> to keep <b>recall ≥ 0.90</b> with the highest precision, chosen on out-of-fold predictions from the training split.</li>
<li><b>Evaluate once on the test set:</b> ROC-AUC, PR-AUC, accuracy, precision, recall, F1 and the confusion matrix.</li>
<li><b>Log all tuned parameters in MLflow</b> [4]. Each candidate is a parent run and each parameter set tried is a nested child run with every
tuned hyper-parameter and its CV scores, so all 101 sets are recorded. The pipeline uploads the tracking store as the <code>mlflow-runs</code> artifact.</li>
<li><b>Save the best model</b> with its metadata (feature order, threshold, metrics, library versions) to <code>models/</code>. The pipeline
commits these files to the repository (section 8).</li>
</ol>
{h(3, "6.2", "Results")}
{t_cmp}
<p><b>Observations.</b> Every model beats the baseline on ranking quality, but the lift is modest. <b>XGBoost</b> scores 0.703 ± 0.006 in
cross-validation and 0.702 on the unseen test set; the two agree, so the model is not overfitting. The top four models are within 0.0024
ROC-AUC of each other, less than one CV standard deviation, and XGBoost is the fastest of them to train. Its best settings (200 trees,
depth 3, learning rate 0.03) describe a small, strongly regularised model, which fits a weak, noisy signal. The tuning results for
all 101 parameter sets and the top MLflow runs are in Figure 12 (Appendix D) and Appendix B.</p>
{fig(14, "The baseline flags all 1,444 healthy test engines; XGBoost at 0.5 clears 490 but misses 350 faults; at 0.467 it clears 368 while missing 244.", "66%")}
{t_thr}
<p><b>Observations.</b> At the chosen threshold the model flags 3,295 of the 3,907 test engines: <b>612 fewer inspections (−16%)</b> and
368 fewer needless ones (−25%), at the price of <b>244 missed faults (9.9%)</b>. The threshold is a business lever: moving from
90% to 95% recall catches 123 more faults for 143 more needless inspections. Section 10 works out which setting is cheapest.</p>
{t_imp}
<p><b>Observations.</b> Engine speed dominates: shuffling it drops test ROC-AUC by 0.14. Fuel pressure, lub oil temperature and lub oil
pressure follow, and the coolant sensors add almost nothing. This matches the EDA ranking, so the model's behaviour is explainable to engineers (Figure 16, Appendix D).</p>
{box("Business implications", ul([
    "<b>The model ranks engines by risk well enough to prioritise work</b>, but a ROC-AUC of 0.70 is not accurate enough to declare an engine safe on its own.",
    "<b>The ceiling is in the data, not the algorithm.</b> Six very different models all stop near ROC-AUC 0.70; a single snapshot of six sensors carries limited information.",
    "<b>Every result is traceable:</b> each tuned parameter set is logged, and the saved model records its data fingerprint, code commit and metrics."]))}
"""


def deployment() -> str:
    n_ex, ex = nb("Example engines scored")
    n_chk, chk = nb("Deployed model: test metrics")
    t_app = table("app", "How the app meets each deployment requirement", ["Requirement", "Implementation", "Where"], [
        ["Load the model committed to the repository", f"Reads <code>models/model_metadata.json</code> and the model file the pipeline committed (<code>models/{META.get('portable_model_file') or META['model_file']}</code>). Feature order and threshold come from the metadata; nothing is hard-coded", "<code>load_model()</code>, <code>load_metadata()</code>"],
        ["Get the inputs and save them into a DataFrame", "A form with six numeric inputs (ranges and units shown). The values are stored in a one-row pandas DataFrame in the training column order, shown to the user, then scored", "<code>single_engine()</code>, <code>inputs_to_frame()</code>"],
        ["Decision", "Fault probability compared with the tuned threshold: <i>Maintenance required</i> or <i>Operating normally</i>, with a suggested action and warnings for out-of-range or near-zero readings", "<code>score()</code>, <code>range_warnings()</code>"],
        ["Fleet use", "A second tab scores an uploaded CSV (one row per engine), sorts by risk and offers the result as a download", "<code>fleet_batch()</code>"],
        ["Dependencies file", "<code>app/requirements.txt</code>: streamlit 1.68.0, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, xgboost 3.4.1, joblib 1.6.0, the versions used in training", "<code>app/requirements.txt</code>"],
        ["Deploy on Streamlit Community Cloud", f"Deployed from the <code>main</code> branch with <code>app/app.py</code> as the entry point and Python 3.14. The app redeploys when <code>main</code> changes", f"{APP_URL}"],
    ], align="lll", cls="wide", note="Full source in Appendix C.4–C.6.")
    t_ex = table("examples", "Example engines scored by the deployed model, as the app scores them",
                 ["Engine", "rpm", "Lub oil pressure", "Fuel pressure", "Coolant pressure", "Lub oil temp", "Coolant temp", "Fault probability", "Decision"],
                 ex, align="lrrrrrrrl", cls="small wide",
                 note=f"Inputs are held in a DataFrame with the columns in training order. Unchanged sensors are at their dataset medians. Alert threshold {THR:.3f}. Notebook Table {n_ex}.")
    return f"""
{h(2, "7", "Model deployment", new_page=True)}
{h(3, "7.1", "Methodology")}
<p>The model is served by a <b>Streamlit app</b> (<code>app/app.py</code>) deployed on <b>Streamlit Community Cloud</b> directly from the
GitHub repository. The app has no model logic of its own: it loads the model and the metadata that the pipeline committed, so a retrained
model, or a new threshold, reaches users without changing the app.</p>
<p><b>Portable model file.</b> During deployment testing, the pickled XGBoost model written on the pipeline's Linux runner could not be
loaded on Windows (XGBoost reported a corrupted input stream). Training now also saves the model in XGBoost's own portable format, and the
app loads that file. Loaded in the notebook, the committed file reproduces the test metrics the pipeline recorded for it exactly
(notebook Table {n_chk}).</p>
<p><b>Testing.</b> Five headless tests (<code>tests/test_app.py</code>, Streamlit's <code>AppTest</code>) start the app, enter readings,
and check that the inputs land in a DataFrame in the right order and that the app's answer equals the model's. The pipeline runs them
against every newly trained model before it is committed (Appendix B.4).</p>
{t_app}
{h(3, "7.2", "Results")}
{t_ex}
{fig(17, "At median fuel pressure the fault probability falls from about 0.92 at low speed towards the threshold at high speed; higher fuel pressure shifts the curve up.", "86%")}
<p><b>Observations.</b> The app's answers follow the EDA. A typical engine, with every sensor at its median, scores {ex[0][7]}, close to the
63% fleet average and above the threshold. Low speed with high fuel pressure scores {ex[1][7]}, and a fast engine with low fuel pressure and
warm oil scores {ex[2][7]} and is reported as operating normally. Engine speed moves the answer most (Figure 17). The screenshots of the
deployed app in section 9 show the same values.</p>
{box("Business implications", ul([
    "<b>Staff can use the model without any code:</b> type six readings, or upload a file for the whole fleet, and get a decision with its probability.",
    "<b>The probability supports prioritising:</b> the batch view sorts engines by risk, so the workshop starts with the highest-risk engines.",
    "<b>Sensor problems are surfaced:</b> out-of-range and near-zero readings raise a warning, so a faulty sensor is less likely to be mistaken for a healthy or failing engine."]))}
"""


def workflow() -> str:
    n_jobs_tab, jobs_rows = nb("Jobs and steps defined")
    purpose = {
        "register": "Runs <code>src/register_data.py</code>; fails on invalid data or an out-of-date registry",
        "prepare": "Runs <code>src/prepare_data.py</code>; uploads <code>train.csv</code> and <code>test.csv</code> as the <code>splits</code> artifact",
        "train": "Downloads <code>splits</code>; runs <code>src/train_model.py</code> with MLflow tracking; uploads the <code>mlflow-runs</code> and <code>model</code> artifacts",
        "test-app": "Installs <code>app/requirements.txt</code>; downloads <code>model</code>; runs the app's headless tests",
        "commit-model": "Downloads <code>model</code>; commits <code>models/</code> and <b>pushes to <code>main</code></b> with the bot account",
    }
    dur = {j["name"]: _secs(j["started_at"], j["completed_at"]) for j in LATEST_JOBS}
    rows = []
    for r in jobs_rows:
        order, job, name, needs, steps = r
        rows.append([order, f"<code>{job}</code>", needs, purpose.get(job, name), str(len(steps.split("; "))), f"{dur.get(name, 0):.0f} s"])
    total_steps = sum(int(r[4]) for r in rows)
    t_jobs = table("jobs", f"Pipeline jobs in .github/workflows/pipeline.yml and their duration in run {LATEST['run_number']}",
                   ["#", "Job", "Runs after", "What it does", "Steps", "Duration"], rows, align="llllrr", cls="wide",
                   note=f"Durations from run id {LATEST['id']}. Every job passed. Notebook Tables {n_jobs_tab}–{n_jobs_tab + 2}; the workflow file is in Appendix C.7.")
    run_rows = [[str(r["run_number"]), str(r["id"]), r["run_started_at"][:16].replace("T", " "), r["event"], f"<code>{r['head_sha'][:7]}</code>",
                 esc(r["display_title"][:62] + ("…" if len(r["display_title"]) > 62 else "")), r["conclusion"] or r["status"],
                 f"{_secs(r['run_started_at'], r['updated_at']) / 60:.1f}"] for r in RUNS]
    t_runs = table("runs", "Executed workflow runs on GitHub", ["Run", "Run id", "Started (UTC)", "Trigger", "Commit", "Commit message", "Result", "Minutes"],
                   run_rows, align="lllllllr", cls="small wide", note=f"Source: GitHub API, saved in <code>report/evidence/</code>. Latest run: {RUN_URL}")
    n_c, commits = nb("Commit history of the main branch")
    bot = [c for c in commits if c[2].startswith("pipeline")]
    t_bot = table("bot", "Commits pushed to main automatically by the pipeline", ["Commit", "Date (UTC)", "Message"],
                  [[f"<code>{c[0]}</code>", c[1], esc(c[3])] for c in bot], align="lll",
                  note=f"Author: <code>github-actions[bot]</code>. The full commit history is in notebook Table {n_c}.")
    n_s, side = nb("Model trained in this notebook vs")
    sd = {r[0]: r[1:] for r in side}
    return f"""
{h(2, "8", "Automated GitHub Actions workflow", new_page=True)}
{h(3, "8.1", "Methodology")}
<p>The whole machine-learning process runs from one workflow file in the repository, <b><code>.github/workflows/pipeline.yml</code></b> [13].</p>
{ul(["<b>Trigger.</b> A push to <code>main</code> that changes the data, the scripts in <code>src/</code>, the app, the tests, the requirements or the workflow itself starts the pipeline. It can also be started by hand.",
     f"<b>Steps.</b> The YAML file lists {len(rows)} jobs with {total_steps} named steps ([[T:jobs]]). Each job runs on a fresh GitHub-hosted Ubuntu runner with Python 3.14 and starts only if the job before it passed.",
     "<b>Artifacts connect the jobs.</b> The splits pass from <code>prepare</code> to <code>train</code>, and the model from <code>train</code> to <code>test-app</code> and <code>commit-model</code>, as workflow artifacts.",
     "<b>Automatic push to main.</b> <code>commit-model</code> commits the new model to <code>main</code>. Its message carries <code>[skip ci]</code> and <code>models/</code> is not a trigger path, so the push does not start a second run.",
     "<b>Automatic deployment.</b> Streamlit Community Cloud watches <code>main</code> and redeploys the app after each push, so the workflow is automated end to end: from a pushed change to the model served in the app."])}
{h(3, "8.2", "Results")}
{t_jobs}
{t_runs}
{t_bot}
<p><b>Observations.</b> The Actions history lists {len(RUNS)} runs of the workflow and every run succeeded. The latest run executed all {len(rows)} jobs on the
final version of the repository in {_secs(LATEST['run_started_at'], LATEST['updated_at']) / 60:.1f} minutes, most of it
training. The pipeline then pushed its own commit to <code>main</code> with the retrained model, including the portable file the app loads.
The pipeline-trained model has the same XGBoost parameters as the notebook's and near-identical results: test ROC-AUC
{sd['test ROC-AUC'][1]} vs {sd['test ROC-AUC'][0]}, recall {sd['test recall'][1]} vs {sd['test recall'][0]} and {sd['missed faults (FN)'][1]} vs
{sd['missed faults (FN)'][0]} missed faults (notebook Table {n_s}). The small differences come from XGBoost running on a different operating
system and Python patch version. A model that breaks the app cannot be committed, because <code>commit-model</code> waits for <code>test-app</code>.</p>
{box("Business implications", ul([
    "<b>Retraining needs no manual work.</b> When new data or a code change is pushed, the model is validated, retrained, tested and published in 10 to 11 minutes, and the app picks it up.",
    "<b>Every deployed model is traceable</b> to a commit, a dataset fingerprint, a pipeline run and its MLflow records, which supports audits and rollbacks.",
    "<b>Failures stop early and cheaply.</b> Bad data stops at registration, about a minute in, before any training time is spent."]))}
"""


def output_evaluation() -> str:
    t_links = table("links", "Links to the outputs", ["Output", "Link"], [
        ["GitHub repository", REPO_URL],
        ["Workflow file", f"{REPO_URL}/blob/main/.github/workflows/pipeline.yml"],
        [f"Executed workflow (run {LATEST['run_number']})", RUN_URL],
        ["All workflow runs", f"{REPO_URL}/actions"],
        ["Streamlit app", APP_URL],
    ], align="ll")
    ex = nb("Example engines scored")[1]
    return f"""
{h(2, "9", "Output evaluation", new_page=True)}
{h(3, "9.1", "Methodology")}
<p>The outputs were checked where they run: the repository and the executed workflow on GitHub, and the app on Streamlit Community Cloud.
The screenshots were captured from the public pages after the latest pipeline run with a script (<code>report/capture_evidence.py</code>)
and are also shown in the notebook (section 12).</p>
{t_links}
{h(3, "9.2", "GitHub: repository and executed workflow")}
{fig(18, "The master folder holds data/, src/, app/, models/, tests/, notebooks/, report/ and .github/workflows/.", "66%")}
{fig(19, "The latest run with all five jobs passed, in the order register → prepare → train → test-app → commit-model.", "70%")}
<p><b>Observations.</b> The repository shows the master folder with the <code>data</code> subfolder, the three pipeline scripts in
<code>src</code>, the app with its dependencies file, the model committed by the pipeline and the workflow file. The executed workflow
shows all five jobs with a green tick, and the run history (Figure 20, Appendix D) shows every run as successful.</p>
{h(3, "9.3", "Streamlit Community Cloud: deployed app")}
{fig(21, "The app shows the entered readings as a DataFrame and returns the decision with the fault probability.", "64%")}
{fig(22, "The batch tab scores an uploaded CSV file, sorts the engines by risk and offers the predictions as a download.", "64%")}
<p><b>Observations.</b> The deployed app loads the committed model and returns <i>Maintenance required</i> with a fault probability of
{ex[1][7]} for the low-speed, high-fuel-pressure example, the same value the notebook computes from the committed model ([[T:examples]]).
The batch tab scores a file of engines in one step.</p>
{box("Business implications", ul([
    "<b>The solution is live and usable from a browser</b>, with no installation for the user.",
    "<b>Everything is verifiable:</b> anyone with the links can inspect the code, the pipeline runs and the app."]))}
"""


def insights() -> str:
    n_cap, cap = nb("Inspecting the highest-risk")
    n_cost, cost = nb("Total cost of each alert policy")
    n_be, be = nb("Break-even")
    top, half = cap[0], next(r for r in cap if r[0] == "50%")
    be90 = next(r for r in be if "0.90" in r[0])
    be95 = next(r for r in be if "0.95" in r[0])
    lo, hi = min(num(r[3]) for r in be), max(num(r[3]) for r in be)
    t_cap = table("capacity", "Limited workshop capacity: inspecting the highest-risk engines first (test set)",
                  ["Share of fleet inspected", "Engines inspected", "Faults found, model ranking", "Faults found, random order", "Hit rate (model)", "Share of all faults found", "Extra faults found"],
                  cap, cls="wide", note=f"{N_TEST:,} test engines, {N_FAULTY:,} faulty (fleet hit rate {N_FAULTY / N_TEST:.1%}). Deployed model. Notebook Table {n_cap}.")

    def short(name: str) -> str:
        return re.sub(r"\s*\(threshold.*\)", "", name)
    ratios = ["1", "2", "3", "5", "10", "20"]
    cost_rows = []
    for r in cost:
        vals = [num(v) for v in r[3:]]
        cost_rows.append([short(r[0]), r[1], r[2]] + r[3:])
    for j in range(len(ratios)):
        best = min(range(len(cost_rows)), key=lambda i: num(cost_rows[i][3 + j]))
        cost_rows[best][3 + j] = f"<b>{cost_rows[best][3 + j]}</b>"
    t_cost = table("cost", "Total cost of each alert policy in inspection units, by cost of a missed fault (cheapest in bold)",
                   ["Policy", "Engines inspected", "Faults missed"] + [f"Ratio {r}" for r in ratios], cost_rows, cls="small wide",
                   note=f"Cost = engines inspected + ratio × faults missed, where ratio = cost of one missed fault ÷ cost of one inspection. Planned repairs of caught faults cost the same under every policy and are left out. Break-even ratios against inspecting every engine: {', '.join(short(r[0]).replace('Model alert, recall target ', '') + ' → ' + r[3] for r in be)}. Notebook Tables {n_cost}–{n_be}.")
    t_rec = table("recs", "Recommendations", ["#", "Recommendation", "Evidence", "Expected benefit"], [
        ["1", "<b>Use the model to order the inspection queue</b>, highest predicted risk first, rather than to excuse engines from inspection",
         f"Top-decile hit rate {top[4]} vs {N_FAULTY / N_TEST:.1%} average; {half[6]} faults found at 50% capacity ([[T:capacity]])", "More faults fixed per workshop hour; the riskiest engines are seen first"],
        ["2", "<b>Where a missed fault is expensive, keep inspecting every engine</b> and use the score only for scheduling",
         f"Break-even cost ratio about {be90[3]} ([[T:cost]])", f"Avoids the {be90[2]} missed faults per {N_TEST:,} engines that the 90% alert would let through"],
        ["3", "<b>Where inspections are the bottleneck or a missed fault is cheap</b> (small equipment, easy access), use the alert at a recall target of 0.95",
         f"{be95[1]} fewer inspections for {be95[2]} missed faults ([[T:cost]])", f"About {num(be95[1]) / N_TEST:.0%} less inspection work with 95% of faults still caught"],
        ["4", "<b>Add a low-speed rule for operators:</b> sustained running below about 600 rpm triggers a check",
         "81.9% of engines below 600 rpm need maintenance ([[T:rpmband]]); rpm is the dominant model feature ([[T:imp]])", "A simple rule that works without the app"],
        ["5", "<b>Watch fuel pressure as a second trigger and add sensor-health checks</b> for impossible or near-zero readings",
         "71.8% fault rate above 15 bar; one 195.5 °C coolant reading ([[T:insights]])", "Fewer alerts caused or hidden by faulty sensors"],
        ["6", "<b>Collect richer data:</b> sensor history over time, engine age and type, vibration, repair records and actual costs",
         "Six different models all stop near ROC-AUC 0.70 ([[T:cmp]])", "The most likely route to a model accurate enough to skip inspections safely"],
        ["7", "<b>Record the outcome of every inspection</b> the app triggers and push it as new training data",
         "The pipeline retrains, tests and redeploys automatically on a data push (section 8)", "The model improves with use, and the threshold can be set from real costs"],
    ], align="llll", cls="wide")
    return f"""
{h(2, "10", "Actionable insights and recommendations", new_page=True)}
{h(3, "10.1", "Methodology")}
<p>Two business questions were answered with the deployed model's probabilities on the {N_TEST:,} test engines, which the model never saw
during training or tuning (notebook section 13). <b>Limited capacity:</b> if only part of the fleet can be inspected, how many more faults
are found by inspecting in order of predicted risk? <b>Alert policy:</b> for a range of cost ratios (cost of one missed fault ÷ cost of
one inspection), which policy is cheapest: inspect every engine, follow the model's alerts, or run to failure?</p>
{h(3, "10.2", "Key takeaways")}
{t_cap}
{fig(23, "Left: the model's ranking finds faults faster than random order. Right: the actual fault rate falls from the highest-risk decile to the lowest.", "90%")}
{t_cost}
{ul([f"<b>Ranking engines by risk finds faults faster.</b> Among the 10% of engines the model rates highest, <b>{top[4]} are faulty</b>, against {N_FAULTY / N_TEST:.1%} for the fleet. A workshop with capacity for half the fleet finds <b>{half[2]} faults instead of {half[3]}</b> by following the ranking: {half[6].lstrip('+')} more faults ({num(half[6]) / num(half[3]):.0%}) for the same number of inspections.",
     "<b>The predicted risk is a reliable ordering.</b> The actual fault rate falls from the highest-risk decile to the lowest, with small reversals in the middle (Figure 23).",
     f"<b>As an on/off alert, the model only pays when missed faults are cheap.</b> At the 90% recall setting it saves {be90[1]} inspections and misses {be90[2]} faults, so it is cheaper than inspecting every engine only if a missed fault costs less than about <b>{be90[3]} inspections</b> (break-even {lo:.1f} to {hi:.1f} across settings). A breakdown with towing, downtime and secondary damage normally costs far more.",
     f"<b>Running to failure is the most expensive policy</b> once a missed fault costs more than about {N_TEST / N_FAULTY:.1f} inspections.",
     "<b>Why the alert saves so little:</b> nearly two-thirds of engines need maintenance, and one sensor snapshot separates the classes only moderately. Even in the lowest-risk tenth about a third of engines are faulty, so skipping them is costly.",
     "<b>The operational side is ready:</b> the app is live, and the pipeline retrains, tests and republishes the model without manual work."])}
{h(3, "10.3", "Recommendations")}
{t_rec}
{h(3, "10.4", "Limitations")}
{ul(["<b>Snapshots, not histories.</b> Each row is one moment with no engine identifier or timestamp, so the model cannot use trends, which are usually the strongest maintenance signals.",
     "<b>Label and prevalence.</b> “Needs maintenance” is a binary label of unknown origin, and its 63% prevalence is far higher than a typical fleet's. The threshold and the cost figures should be re-checked on real fleet data.",
     "<b>Assumed units and costs.</b> Pressures are assumed to be in bar. The cost analysis uses cost ratios, not actual repair and inspection costs.",
     "<b>Free hosting tier.</b> Streamlit Community Cloud puts idle apps to sleep, so the first visit after a quiet period takes longer to load."])}
"""


def references() -> str:
    refs = [
        "Program Office, Capstone Project AIML. <i>Project 3 – Predictive Maintenance: project description, data dictionary and evaluation rubric</i> (ProjectDescription.docx) and dataset <code>engine_data.csv</code>. Provided to learners, 2026.",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825–2830.",
        "Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. <i>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</i>, 785–794.",
        "Zaharia, M. et al. (2018). Accelerating the machine learning lifecycle with MLflow. <i>IEEE Data Engineering Bulletin</i>, 41(4), 39–45.",
        "Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45(1), 5–32.",
        "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. <i>Annals of Statistics</i>, 29(5), 1189–1232.",
        "Freund, Y. and Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. <i>Journal of Computer and System Sciences</i>, 55(1), 119–139.",
        "Breiman, L. (1996). Bagging predictors. <i>Machine Learning</i>, 24(2), 123–140.",
        "Mann, H. B. and Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. <i>Annals of Mathematical Statistics</i>, 18(1), 50–60.",
        "Virtanen, P. et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. <i>Nature Methods</i>, 17, 261–272.",
        "McKinney, W. (2010). Data structures for statistical computing in Python. <i>Proceedings of the 9th Python in Science Conference</i>, 56–61.",
        "Davis, J. and Goadrich, M. (2006). The relationship between precision-recall and ROC curves. <i>Proceedings of the 23rd International Conference on Machine Learning</i>, 233–240.",
        "GitHub Docs. <i>Workflow syntax for GitHub Actions</i>; <i>Store and share data with workflow artifacts</i>. docs.github.com (accessed December 2026).",
        "Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. <i>Computing in Science &amp; Engineering</i>, 9(3), 90–95; Waskom, M. L. (2021). seaborn: Statistical data visualization. <i>Journal of Open Source Software</i>, 6(60), 3021.",
        "Streamlit Docs. <i>Deploy your app on Community Cloud</i>; <i>App dependencies for your Community Cloud app</i>; <i>App testing</i>. docs.streamlit.io (accessed December 2026).",
    ]
    items = "".join(f"<li>{r}</li>" for r in refs)
    return f"""
{h(2, "11", "References")}
<ol class="refs">{items}</ol>
<p class="muted">The data, methods and tools used are cited above. No text or figures were copied from other sources. The screenshots in
section 9 are of this project's own repository and app.</p>
"""


def pytest_output() -> str:
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-v", "-p", "no:cacheprovider", "--color=no"],
                           cwd=ROOT, capture_output=True, text=True, timeout=600)
        return r.stdout.replace(str(ROOT), ".").replace(str(Path(sys.executable).parent), "<venv>").strip()
    except Exception as e:  # pragma: no cover
        return f"(test output unavailable: {e})"


def appendix() -> str:
    n_top, top5 = nb("Top five MLflow child runs")
    n_log, log_rows = nb("MLflow experiment")
    n_chk, chk = nb("Deployed model: test metrics")
    n_s, side = nb("Model trained in this notebook vs")
    n_c, commits = nb("Commit history of the main branch")
    t_runs = table("mlruns", "MLflow experiment “engine-predictive-maintenance”: runs logged per candidate (notebook run)",
                   ["Model", "Parent run id", "Child runs (parameter sets)", "Best CV ROC-AUC", "Worst CV ROC-AUC"], log_rows,
                   appendix=True, note=f"Run ids shortened to 8 characters. Notebook Table {n_log}.")
    t_top5 = table("top5", "Top five MLflow child runs for XGBoost (tuned parameters and CV scores)",
                   ["Rank", "min_child_weight", "colsample_bytree", "max_depth", "subsample", "learning_rate", "n_estimators", "reg_lambda", "CV ROC-AUC", "± std", "CV F1"],
                   [[str(i)] + (r[1:] if len(r) == 11 else r) for i, r in enumerate(top5, 1)], appendix=True, cls="small wide",
                   note=f"All 101 child runs are in the executed notebook and in the <code>mlflow-runs</code> artifact of each pipeline run. Notebook Table {n_top}.")
    t_side = table("cicmp", "Notebook (Windows) run vs pipeline (Linux) run of the selected model", ["Metric", "Notebook run (section 6)", "Pipeline run (committed and deployed)"],
                   side, align="lrr", appendix=True, note=f"Notebook Table {n_s}.")
    t_chk = table("deployedchk", "Deployed model: test metrics recorded by the pipeline vs recomputed from the committed file", ["Metric", "Recorded by the pipeline", "Recomputed in the notebook"],
                  chk, align="lrr", appendix=True, note=f"Notebook Table {n_chk}.")
    t_commits = table("commits", "Commit history of the main branch", ["Commit", "Date (UTC)", "Pushed by", "Message"],
                      [[f"<code>{c[0]}</code>", c[1], c[2], esc(c[3])] for c in commits], align="llll", appendix=True, cls="small wide",
                      note=f"Notebook Table {n_c}.")
    t_exp = table("exp", "Additional checks, intermediate experiments and design decisions", ["Check or experiment", "Finding", "Decision"], [
        ["Select models on F1 for class 1 (original plan)", "The flag-everything baseline scores F1 0.773; every tuned model scores about 0.76 at 0.5", "Select on CV ROC-AUC; tune the threshold for recall ≥ 0.90"],
        ["Threshold chosen on the test set", "Would leak test information into the model choice", "Threshold chosen on out-of-fold training predictions only"],
        ["Larger random-forest grid", "231 s locally for CV ROC-AUC 0.7009", "Trimmed grid: 0.7005, selection unchanged, faster pipeline"],
        ["Drop vs cap the 195.5 °C coolant reading", "Only one row; capping would invent a value", "Drop the row"],
        ["Load the pipeline's pickled XGBoost model on Windows", "Failed: XGBoost reported a corrupted input stream; a locally trained pickle loaded", "Also save XGBoost's portable UBJSON file; the app loads that"],
        ["Error analysis: who is missed at the 90% alert?", "Even the lowest-risk decile is about one-third faulty (Figure 23)", "Recommend ranking over an on/off alert (section 10)"],
        ["<code>| tee</code> in workflow steps could hide a failing script", "Default shell has no <code>pipefail</code>", "Workflow sets <code>shell: bash</code>, which enables it"],
        ["Automated checks of the training code (interim phase)", "20 of 20 passed: threshold rule vs brute force, failure exits, reproducibility", "Kept as the basis for the pipeline"],
    ], align="lll", appendix=True, cls="wide")
    code_files = [
        ("C.1", ROOT / "src" / "register_data.py", "src/register_data.py: dataset registration and validation"),
        ("C.2", ROOT / "src" / "prepare_data.py", "src/prepare_data.py: cleaning and stratified split"),
        ("C.3", ROOT / "src" / "train_model.py", "src/train_model.py: tuning, MLflow tracking, evaluation, saving"),
        ("C.4", ROOT / "app" / "app.py", "app/app.py: Streamlit app"),
        ("C.5", ROOT / "app" / "requirements.txt", "app/requirements.txt: dependencies file for the deployment"),
        ("C.6", ROOT / "tests" / "test_app.py", "tests/test_app.py: headless tests of the app"),
        ("C.7", ROOT / ".github" / "workflows" / "pipeline.yml", ".github/workflows/pipeline.yml: GitHub Actions workflow"),
    ]
    extra = [(1, "62%"), (3, "92%"), (4, "92%"), (6, "80%"), (7, "92%"), (8, "70%"), (9, "70%"), (11, "92%"), (12, "88%"),
             (13, "92%"), (15, "82%"), (16, "92%"), (20, "80%")]
    notes = {1: "Almost two-thirds of the snapshots are labelled as needing maintenance.",
             3: "Most points beyond the whiskers are long real tails; the 195.5 °C coolant reading is the exception.",
             4: "Faulty engines run at lower speed and slightly higher fuel pressure, but the classes overlap for every sensor.",
             6: "Every engine below 300 rpm needs maintenance; the rate falls to 37.5% above 1,500 rpm.",
             7: "Every sensor-to-sensor correlation is below 0.1 in absolute value.",
             8: "Pearson and Spearman agree: associations with the target are weak, led by engine speed and fuel pressure.",
             9: "No pair of sensors cleanly separates normal from faulty engines.",
             11: "Training and test distributions overlap almost exactly for every sensor.",
             12: "Each dot is one parameter set scored by 5-fold CV (one MLflow child run).",
             13: "The ROC curve sits clearly above the no-skill diagonal.",
             15: "Lowering the cut-off raises recall but adds needless inspections.",
             16: "Shuffling engine speed costs 0.14 ROC-AUC; the coolant sensors add almost nothing.",
             20: "Every pipeline run on GitHub finished successfully."}
    return f"""
{h(2, "A", "Appendix A: Dataset registration evidence", new_page=True)}
{h(3, "A.1", "Output of the registration script")}
<p>Raw console output of <code>python src/register_data.py</code>, run from the repository root.</p>
<pre class="out">{esc(br.registration_output())}</pre>
{h(3, "A.2", "Repository folder structure")}
<p>Files tracked by git, plus the generated folders that are git-ignored and shared as pipeline artifacts.</p>
<pre class="out">{esc(br.repo_tree())}</pre>
{h(2, "B", "Appendix B: Model logs, pipeline evidence and additional checks", new_page=True)}
{h(3, "B.1", "MLflow runs")}
{t_runs}
{t_top5}
{h(3, "B.2", "Notebook model vs pipeline model")}
{t_side}
{t_chk}
{h(3, "B.3", "Commit history")}
{t_commits}
{h(3, "B.4", "App test output")}
<p>Raw output of <code>python -m pytest tests -v</code> against the model committed by the pipeline. The same tests run in the <code>test-app</code> job.</p>
<pre class="out">{esc(pytest_output())}</pre>
{h(3, "B.5", "Additional checks and intermediate experiments")}
{t_exp}
{h(2, "C", "Appendix C: Source code", new_page=True)}
<p>The full source behind this report, as committed to the repository. The notebook imports the scripts in <code>src/</code> and adds the
analysis and plotting code (see the companion HTML notebook).</p>
{"".join(h(3, n, title.split(":")[0]) + code_block(p, title) for n, p, title in code_files)}
{h(2, "D", "Appendix D: Additional figures", new_page=True)}
<p>Figures from the executed notebook that support the main body.</p>
{"".join(fig(n, notes[n], w) for n, w in extra)}
"""


# --------------------------------------------------------------------------- #
# Assembly                                                                      #
# --------------------------------------------------------------------------- #
def assemble(pages: dict[str, int] | None) -> str:
    for reg in (br.TABLES, br.APPENDIX_TABLES, br.FIGURES, br.HEADINGS):
        reg.clear()
    body = (cover() + contents_page() + executive_summary() + business_context() + data_registration() + eda()
            + data_preparation() + modelling() + deployment() + workflow() + output_evaluation() + insights()
            + references() + appendix())
    br.FIGURES.sort()
    toc, lof, lot = br.toc_html(pages)
    body = body.replace("[[TOC]]", toc).replace("[[LOF]]", lof).replace("[[LOT]]", lot)
    numbers = {k: f"Table {i}" for i, (k, _) in enumerate(br.TABLES, 1)}
    numbers.update({k: f"Table B{i}" for i, (k, _) in enumerate(br.APPENDIX_TABLES, 1)})
    body = re.sub(r"\[\[T:(\w+)\]\]", lambda m: numbers[m.group(1)], body)
    for number, _, _ in br.HEADINGS:
        anchor = f'id="s{number.replace(".", "-")}">'
        body = body.replace(anchor, anchor + f'<span class="mk">@@H{number}@@</span>', 1)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{LEARNER} – {PROJECT} – Final report</title>'
            f'<style>{CSS} .mk {{ font-size: 1px; color: #ffffff; letter-spacing: 0; }}</style></head><body>{body}</body></html>')


def main() -> int:
    if "@@" in APP_URL:
        print("WARNING: APP_URL is not set; the report will show a placeholder.")
    br.render(assemble(None))
    pages = br.heading_pages()
    br.render(assemble(pages))
    from pypdf import PdfReader
    n_pages = len(PdfReader(str(br.PDF_OUT)).pages)
    body_end = pages.get("HA", n_pages + 1) - 1
    br.HTML_OUT.unlink(missing_ok=True)
    print(f"Wrote {br.PDF_OUT.relative_to(ROOT)}  ({n_pages} pages; main body ends on page {body_end}; "
          f"{br.PDF_OUT.stat().st_size / 1e6:.1f} MB)")
    print(f"Tables: {len(br.TABLES)} in the body + {len(br.APPENDIX_TABLES)} in the appendix; figures: {len(br.FIGURES)}")
    missing = [n for n, _, _ in br.HEADINGS if "H" + n not in pages]
    if missing:
        print("WARNING: page number not found for headings:", ", ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
