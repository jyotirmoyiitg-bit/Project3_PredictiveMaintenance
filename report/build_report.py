"""Build the interim business report (PDF) from the notebook's figures and results.

The report body is written here as HTML and printed to PDF with headless Chrome
(or Edge). Numbers in the body come from the executed notebook
(notebooks/predictive_maintenance.ipynb); the appendix pulls the live source
code, the repository layout and the dataset-registration output, so it always
matches the repository.

Run from the repository root:

    python report/build_report.py

Build-only dependency: pypdf (used to fill in the page numbers in the contents).
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
HTML_OUT = REPORT_DIR / "_interim_report_build.html"
PDF_OUT = REPORT_DIR / "JyotirmoyPramanik_Project3_PredictiveMaintenance_InterimReport.pdf"

LEARNER = "Jyotirmoy Pramanik"
PROJECT = "Project 3 – Predictive Maintenance"
REPO_URL = "https://github.com/jyotirmoyiitg-bit/Project3_PredictiveMaintenance"
CI_RUN = "45958658436"
CI_RUN_URL = f"{REPO_URL}/actions/runs/{CI_RUN}"
REPORT_DATE = "27 November 2026"

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser", "msedge",
]

# --------------------------------------------------------------------------- #
# Numbering helpers: tables are numbered in order of appearance; figures keep  #
# the numbers printed on the notebook images (Figure 1 ... Figure 16).        #
# --------------------------------------------------------------------------- #
TABLES: list[tuple[str, str]] = []        # (key, title)
APPENDIX_TABLES: list[tuple[str, str]] = []
FIGURES: list[tuple[int, str]] = []
HEADINGS: list[tuple[str, str, int]] = []  # (number, title, level)

FIG_TITLES = {
    1: ("fig01_target_distribution.png", "Engine condition class balance"),
    2: ("fig02_feature_histograms.png", "Distribution of each sensor reading"),
    3: ("fig03_feature_boxplots.png", "Spread and outliers of each sensor reading"),
    4: ("fig04_features_by_condition.png", "Sensor readings by engine condition"),
    5: ("fig05_failure_rate_by_quintile.png", "Share of engines needing maintenance by sensor quintile"),
    6: ("fig06_failure_rate_by_rpm_band.png", "Engines needing maintenance by engine-speed band"),
    7: ("fig07_correlation_heatmaps.png", "Correlation between sensors and engine condition"),
    8: ("fig08_target_correlation.png", "Strength of each sensor's association with engine condition"),
    9: ("fig09_pairplot.png", "Pairwise relationships of the sensors (random sample of 3,000 engines)"),
    10: ("fig10_rpm_fuel_interaction.png", "Joint effect of engine speed and fuel pressure"),
    11: ("fig11_train_test_split_check.png", "Train and test sets are representative of each other"),
    12: ("fig12_tuning_trials.png", "Hyper-parameter search results by model"),
    13: ("fig13_roc_pr_curves.png", "XGBoost: test-set ROC and precision–recall curves"),
    14: ("fig14_confusion_matrices.png", "Test-set confusion matrices: baseline vs selected model"),
    15: ("fig15_threshold_tradeoff.png", "Recall and precision across decision thresholds (test set)"),
    16: ("fig16_feature_importance.png", "XGBoost: which sensors drive the prediction"),
}


def esc(s: str) -> str:
    return html.escape(str(s), quote=False)


def h(level: int, number: str, title: str, new_page: bool = False) -> str:
    HEADINGS.append((number, title, level))
    cls = ' class="newpage"' if new_page else ""
    return f'<h{level}{cls} id="s{number.replace(".", "-")}"><span class="num">{number}</span> {esc(title)}</h{level}>'


def table(key: str, title: str, header: list[str], rows: list[list], *, note: str = "",
          align: str = "", appendix: bool = False, cls: str = "") -> str:
    """A numbered table. `align` gives one letter per column: l (left) or r (right)."""
    reg = APPENDIX_TABLES if appendix else TABLES
    reg.append((key, title))
    label = f"[[T:{key}]]"
    al = align or ("l" + "r" * (len(header) - 1))
    th = "".join(f'<th class="{a}">{c}</th>' for c, a in zip(header, al))
    body = []
    for r in rows:
        tds = "".join(f'<td class="{a}">{c}</td>' for c, a in zip(r, al))
        body.append(f"<tr>{tds}</tr>")
    note_html = f'<div class="tnote">{note}</div>' if note else ""
    return (f'<div class="tbl {cls}"><div class="tcap"><b>{label}:</b> {esc(title)}</div>'
            f'<table><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table>{note_html}</div>')


def fig(n: int, reading: str, width: str = "100%") -> str:
    fname, title = FIG_TITLES[n]
    FIGURES.append((n, title))
    src = (FIG_DIR / fname).as_uri()
    return (f'<figure style="width:{width}"><img src="{src}" alt="Figure {n}: {esc(title)}">'
            f'<figcaption><b>Figure {n}:</b> {esc(title)}. <span class="read">{reading}</span></figcaption></figure>')


def box(title: str, body: str, kind: str = "biz") -> str:
    return f'<div class="box {kind}"><div class="boxt">{title}</div>{body}</div>'


def ul(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def code_block(path: Path, title: str) -> str:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    numbered = "\n".join(f'<span class="ln">{i:>3}</span>{esc(l)}' for i, l in enumerate(lines, 1))
    return (f'<div class="codehead">{esc(title)} <span class="muted">({len(lines)} lines)</span></div>'
            f'<pre class="code">{numbered}</pre>')


def repo_tree() -> str:
    """Folder structure from the files git tracks, plus the git-ignored generated folders."""
    try:
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout.split()
    except Exception:
        files = []
    tree: dict = {}
    for f in files:
        node = tree
        for part in f.split("/"):
            node = node.setdefault(part, {})
    extras = {"data": {"train.csv  (generated, git-ignored, CI artifact 'splits')": {},
                       "test.csv   (generated, git-ignored, CI artifact 'splits')": {}},
              "mlruns  (MLflow store, git-ignored, CI artifact 'mlflow-runs')": {}}
    for k, v in extras.items():
        tree.setdefault(k, {}).update(v)
    out = [ROOT.name + "/   (master folder = git repository)"]

    def walk(node: dict, prefix: str):
        keys = sorted(node, key=lambda k: (not node[k], k.lower()))
        for i, k in enumerate(keys):
            last = i == len(keys) - 1
            out.append(prefix + ("└── " if last else "├── ") + k + ("/" if node[k] else ""))
            if node[k]:
                walk(node[k], prefix + ("    " if last else "│   "))
    walk(tree, "")
    return "\n".join(out)


def registration_output() -> str:
    try:
        r = subprocess.run([sys.executable, str(ROOT / "src" / "register_data.py")],
                           cwd=ROOT, capture_output=True, text=True, timeout=300)
        text = (r.stdout + r.stderr).replace(str(ROOT) + "\\", "").replace(str(ROOT) + "/", "")
        return text.replace(str(ROOT), ".").replace("\\", "/")
    except Exception as e:  # pragma: no cover
        return f"(registration output unavailable: {e})"


# --------------------------------------------------------------------------- #
# Content                                                                       #
# --------------------------------------------------------------------------- #
def cover() -> str:
    return f"""
<section class="cover">
  <div class="kicker">Capstone Project AIML · Interim Report</div>
  <h1 class="title">Predicting Engine Maintenance Needs from Sensor Data</h1>
  <div class="subtitle">{PROJECT}</div>
  <div class="rule"></div>
  <table class="meta">
    <tr><td>Learner</td><td>{LEARNER}</td></tr>
    <tr><td>Report</td><td>Interim report: data registration, exploratory data analysis, data preparation, model building with experiment tracking</td></tr>
    <tr><td>Date</td><td>{REPORT_DATE}</td></tr>
    <tr><td>Repository</td><td>{REPO_URL}</td></tr>
    <tr><td>Companion file</td><td>JyotirmoyPramanik_Project3_PredictiveMaintenance_Notebook.html (executed notebook with all code and outputs)</td></tr>
  </table>
  <div class="cover-key">
    <div><b>19,535</b><span>engine sensor snapshots</span></div>
    <div><b>6 + 1</b><span>tree models + baseline compared</span></div>
    <div><b>101</b><span>tuned parameter sets logged in MLflow</span></div>
    <div><b>−16%</b><span>inspections at 90% fault recall</span></div>
  </div>
</section>"""


def contents_page() -> str:
    # Filled in after the first render ([[TOC]] placeholder)
    return '<section class="toc newpage"><h2 class="plain">Contents</h2>[[TOC]]<h2 class="plain" style="margin-top:7mm">List of figures</h2>[[LOF]]<h2 class="plain" style="margin-top:7mm">List of tables</h2>[[LOT]]</section>'


def executive_summary() -> str:
    t = table("glance", "Key results at a glance", ["Area", "Result", "What it means for the business"], [
        ["Data", "19,535 snapshots, 6 sensors, 63.1% labelled <i>needs maintenance</i>; no missing values or duplicates",
         "A large maintenance backlog: deciding <i>which</i> engines to inspect first matters as much as detection"],
        ["Strongest signal", "Low engine speed: 81.9% of engines below 600 rpm need maintenance (100% below 300 rpm)",
         "A simple, explainable early-warning rule for operators"],
        ["Data preparation", "1 implausible row removed (coolant 195.5 °C); stratified 80/20 split, 15,627 / 3,907 rows",
         "Minimal cleaning keeps the full range of real operating conditions"],
        ["Best model", "XGBoost, CV ROC-AUC 0.703 ± 0.006, test ROC-AUC 0.702 (baseline 0.500)",
         "A real but modest ranking skill: useful for prioritising, not for clearing engines"],
        ["Operating point", "Threshold 0.467: recall 0.901, precision 0.673 on the test set",
         "9 in 10 faults caught with 612 fewer inspections (−16%) and 368 fewer needless ones (−25%)"],
        ["Tracking & pipeline", "101 parameter sets logged as MLflow runs; GitHub Actions trains and commits the best model",
         "Every result can be traced and reproduced; retraining is automatic"],
    ], align="lll", cls="wide")
    return f"""
{h(2, "1", "Executive summary", new_page=True)}
<p><b>Problem.</b> Unplanned engine failures cause costly repairs, downtime and safety risks for owners and fleet operators.
This project builds a model that reads six engine sensors (speed, three pressures and two temperatures) and flags engines that
<b>need maintenance</b>, so technicians can step in before a breakdown [1].</p>
<p><b>What the data shows.</b> The data covers 19,535 engine snapshots and is clean: no missing values or duplicates, and one physically
impossible reading. <b>63.1% of engines are labelled as needing maintenance</b>, so a "flag everything" rule is already 63% accurate.
Engine speed is by far the strongest warning sign. Failure rates fall from 84.2% in the slowest fifth of engines to 46.5% in the
fastest, and 81.9% of engines idling below 600 rpm need maintenance. High fuel pressure is a secondary signal: 71.8% of engines above
15 bar need maintenance. The sensors are almost independent of each other and each is only a weak signal, but together they add up.
The failure rate ranges from 35% to 89% across combinations of speed and fuel pressure.</p>
<p><b>What was built.</b> The dataset is registered and validated by a script that stops the pipeline if the expected columns or values
are wrong. A preparation script removes the single faulty reading and creates a stratified 80/20 train/test split, which the GitHub Actions
pipeline passes to the training job as a workflow artifact. Six tree-based models (decision tree, bagging, random forest, AdaBoost,
gradient boosting and XGBoost) were tuned with 5-fold cross-validation over 101 parameter sets. Every set was logged in MLflow, and each
model was compared with the flag-everything baseline.</p>
<p><b>Result.</b> <b>XGBoost</b> was selected, with a cross-validated ROC-AUC of <b>0.703</b> and <b>0.702</b> on unseen test engines. The four
strongest models are statistically tied. With the decision cut-off set so the model still catches <b>90% of faulty engines</b>, it needs
<b>612 fewer inspections (−16%)</b> than inspecting every engine, and <b>368 fewer needless inspections (−25%)</b>, on the 3,907 test
engines. The price is that 244 faulty engines (9.9%) are missed.</p>
{t}
<p><b>Recommendation.</b> Use the model to <b>prioritise the inspection queue</b> by predicted risk, not to declare engines safe. Set the cut-off
from the real cost of a missed fault against an extra inspection: going from 90% to 95% recall costs about 1.2 extra inspections per extra
fault caught. Every model stops near ROC-AUC 0.70, so the main limit is the information in a single sensor snapshot. Collecting sensor history,
engine age and maintenance records is the most promising way to improve accuracy. The final phase will deploy the model as a
Streamlit app and complete the automated pipeline.</p>
"""


def business_context() -> str:
    return f"""
{h(2, "2", "Business context and problem statement", new_page=True)}
{h(3, "2.1", "Business context")}
<p>Vehicle breakdowns and engine failures lead to large financial losses for individual owners and fleet operators: expensive repairs,
operational downtime and safety risks. Automobile manufacturers, fleet managers and service providers want data-driven ways to improve
engine reliability and schedule maintenance better. Engine health parameters such as speed, temperatures and pressures can be used to
predict when an engine needs maintenance, so the intervention happens <i>before</i> the failure [1].</p>
<p>The sensor values are consistent with both small engines (lawnmowers, portable generators, compact machinery) and larger vehicle
engines. The model therefore needs to work across a range of engine sizes and operating regimes.</p>
{h(3, "2.2", "Objective")}
<p>Build a classification model that uses engine sensor readings to decide whether an engine <b>needs maintenance (class 1)</b> or is
<b>operating normally (class 0)</b>. The solution should:</p>
{ul(["reduce unplanned breakdowns and costly repairs",
     "improve engine performance and lifespan",
     "optimise maintenance schedules to minimise downtime",
     "give manufacturers and fleet operators data-driven insights for decisions"])}
{h(3, "2.3", "How success is measured")}
<p>For the business, the two errors have very different costs:</p>
{ul(["<b>A missed fault (false negative)</b> means an engine that needs maintenance keeps running. This risks a breakdown, towing, downtime, secondary damage and safety incidents. It is the expensive error.",
     "<b>A needless inspection (false positive)</b> sends a healthy engine to the workshop. It costs technician time and some downtime, but far less than a breakdown."])}
<p>The model is therefore judged on how well it <b>ranks</b> engines by risk (ROC-AUC), and then on how many inspections it saves while
still catching at least <b>90% of faulty engines</b> (recall ≥ 0.90). Plain accuracy is a weak measure here: because 63.1% of engines
need maintenance, a rule that flags every engine is already 63.1% accurate. Every model is compared with that rule.</p>
{h(3, "2.4", "Scope of this interim report")}
<p>This report covers the first four stages of the project: data registration, exploratory data analysis (EDA), data preparation, and
model building with experiment tracking. Deployment (a Streamlit app), the complete automated workflow and the final recommendations
follow in the final report. All code and outputs behind this report are in the companion executed notebook (HTML) and in the
repository ({REPO_URL}). Code and raw outputs are in the Appendix.</p>
"""


def data_registration() -> str:
    t_checks = table("regchecks", "Dataset registration checks and results", ["Check", "Rule", "Result"], [
        ["File present", "<code>data/engine_data.csv</code> exists and can be read", "Passed"],
        ["Expected columns", "Exactly the 7 expected columns: 6 sensors + <code>Engine Condition</code>", "Passed: all 7 present, none extra"],
        ["Data types", "Every column numeric", "Passed"],
        ["Target values", "Only {0, 1}, both classes present", "Passed: 7,218 normal / 12,317 faulty"],
        ["Negative readings", "No sensor value below 0", "Passed"],
        ["Row count", "More than 0 rows", "Passed: 19,535 rows"],
        ["Missing values / duplicates", "Warn if present", "None found"],
        ["Plausibility", "Warn if coolant temp > 120 °C, lub oil temp > 150 °C or rpm > 8,000", "1 warning: one coolant reading of 195.5 °C"],
        ["Registry", "Write <code>data/dataset_registry.json</code>: SHA-256, rows, columns, class counts", "Written; CI fails if it is out of date"],
    ], align="lll")
    return f"""
{h(2, "3", "Data registration", new_page=True)}
{h(3, "3.1", "Methodology")}
<p>The project uses a single <b>master folder</b>, which is also the root of the GitHub repository, with a <b><code>data</code></b>
subfolder that holds the dataset CSV (<code>data/engine_data.csv</code>, 1.3 MB). It is committed to the repository so every pipeline run uses the same data.</p>
<p>The dataset is <b>registered</b> by a validation script, <code>src/register_data.py</code>. The script defines the expected columns,
loads the CSV, checks the columns, types and values, and prints a summary (shape, types, missing values, duplicates, descriptive statistics
and class balance). Any breach of the data contract makes the script exit with an error, which stops the pipeline before any model is trained.
Readings that are possible but suspicious produce warnings instead. The script also writes a small registry file with the dataset's
fingerprint (SHA-256 hash), row count, columns and class counts.</p>
<p>The same script runs in the notebook (section 2) and as the <b>first job</b> of the GitHub Actions pipeline
(<code>register</code>). That job also fails if the committed registry no longer matches the data, so an unnoticed change to the dataset
cannot reach the model.</p>
{h(3, "3.2", "Validation results")}
{t_checks}
<p>The printed summary is in Appendix A.1 and the folder structure in Appendix A.2. Tested against broken copies of the data (missing or
extra column, target value 2, negative reading, text in a numeric column, missing file), the script failed with a clear message every time.</p>
{box("Business implications", ul([
    "<b>Bad data cannot silently reach the model:</b> a data drop with a missing sensor or corrupted values stops the pipeline at registration.",
    "<b>Every model can be traced to its data:</b> the registry hash ties each model to the exact dataset version, supporting audits.",
    "<b>One reading points to a sensor fault</b> (coolant at 195.5 °C). Live monitoring needs similar sensor-health checks so faulty sensors don't trigger or hide alerts."]))}
"""


def eda() -> str:
    t_dict = table("dict", "Data dictionary", ["Column in CSV", "Description", "Unit"], [
        ["<code>Engine rpm</code>", "Engine speed in revolutions per minute", "RPM"],
        ["<code>Lub oil pressure</code>", "Lubricating oil pressure, which reduces friction and wear", "bar"],
        ["<code>Fuel pressure</code>", "Pressure at which fuel is supplied, critical for combustion", "bar"],
        ["<code>Coolant pressure</code>", "Coolant pressure, which affects temperature regulation", "bar"],
        ["<code>lub oil temp</code>", "Lubricating oil temperature, which affects viscosity", "°C"],
        ["<code>Coolant temp</code>", "Coolant temperature, which prevents overheating", "°C"],
        ["<code>Engine Condition</code>", "Target: 0 = operating normally, 1 = needs maintenance (faulty)", "class"],
    ], align="lll",
        note="Source: program brief [1]. The brief gives pressures in “bar or kPa”; the observed range (0–21) is only plausible in bar, so bar is assumed. The CSV headers differ slightly from the brief’s names (for example <code>Engine rpm</code> vs <code>Engine_RPM</code>); the analysis uses the actual headers, renamed to snake_case.")
    t_types = table("types", "Column types, completeness and ranges", ["Column", "Type", "Non-null", "Missing", "Unique", "Min", "Max"], [
        ["engine_rpm", "int64", "19,535", "0", "1,379", "61", "2,239"],
        ["lub_oil_pressure", "float64", "19,535", "0", "19,534", "0.003", "7.266"],
        ["fuel_pressure", "float64", "19,535", "0", "19,531", "0.003", "21.138"],
        ["coolant_pressure", "float64", "19,535", "0", "19,534", "0.002", "7.479"],
        ["lub_oil_temp", "float64", "19,535", "0", "19,530", "71.322", "89.581"],
        ["coolant_temp", "float64", "19,535", "0", "19,532", "61.673", "195.528"],
        ["engine_condition", "int64", "19,535", "0", "2", "0", "1"],
    ], align="llrrrrr", note="Duplicate rows: 0. Notebook Table 2.")
    t_stats = table("stats", "Summary statistics of the sensor features", ["Sensor", "Mean", "Std", "Min", "25%", "Median", "75%", "Max", "Skew"], [
        ["engine_rpm", "791.2", "267.6", "61.0", "593.0", "746.0", "934.0", "2,239.0", "0.94"],
        ["lub_oil_pressure (bar)", "3.30", "1.02", "0.00", "2.52", "3.16", "4.06", "7.27", "0.20"],
        ["fuel_pressure (bar)", "6.66", "2.76", "0.00", "4.92", "6.20", "7.75", "21.14", "1.22"],
        ["coolant_pressure (bar)", "2.34", "1.04", "0.00", "1.60", "2.17", "2.85", "7.48", "1.31"],
        ["lub_oil_temp (°C)", "77.64", "3.11", "71.32", "75.73", "76.82", "78.07", "89.58", "1.50"],
        ["coolant_temp (°C)", "78.43", "6.21", "61.67", "73.90", "78.35", "82.92", "195.53", "0.40"],
    ], align="lrrrrrrrr", note="n = 19,535 for every sensor. Notebook Table 3 (which also gives kurtosis).")
    t_iqr = table("iqr", "Outliers per sensor under the 1.5 × IQR rule", ["Sensor", "Lower fence", "Upper fence", "Below", "Above", "Share"], [
        ["engine_rpm", "81.5", "1,445.5", "2", "462", "2.4%"],
        ["lub_oil_pressure", "0.21", "6.36", "53", "13", "0.3%"],
        ["fuel_pressure", "0.67", "11.99", "66", "1,069", "5.8%"],
        ["coolant_pressure", "−0.27", "4.72", "0", "785", "4.0%"],
        ["lub_oil_temp", "72.21", "81.59", "5", "2,612", "13.4%"],
        ["coolant_temp", "60.37", "96.45", "0", "2", "0.0%"],
    ], note="Notebook Table 4.")
    t_class = table("byclass", "Sensor readings by class, correlation with the target and Mann–Whitney U test",
                    ["Sensor", "Median normal", "Median faulty", "Mean normal", "Mean faulty", "Point-biserial r", "Mann–Whitney p"], [
        ["engine_rpm", "843.0", "690.0", "885.0", "736.3", "−0.268", "&lt; 1e-300"],
        ["fuel_pressure", "5.824", "6.421", "6.236", "6.901", "+0.116", "8.1e-78"],
        ["lub_oil_temp", "77.09", "76.66", "78.02", "77.42", "−0.094", "1.2e-58"],
        ["lub_oil_pressure", "3.067", "3.214", "3.222", "3.351", "+0.061", "1.5e-18"],
        ["coolant_temp", "78.77", "78.10", "78.80", "78.21", "−0.046", "9.0e-11"],
        ["coolant_pressure", "2.182", "2.158", "2.368", "2.316", "−0.024", "0.080"],
    ], note="Sorted by the strength of the association. Mann–Whitney U [9] is used because several sensors are skewed. Notebook Table 5.")
    t_rpm = table("rpmband", "Failure rate by engine-speed band", ["Engine rpm band", "Engines", "Needs maintenance"], [
        ["0–299", "22", "100.0%"], ["300–499", "2,189", "87.2%"], ["500–599", "2,853", "77.7%"],
        ["600–699", "3,248", "68.3%"], ["700–799", "3,033", "62.7%"], ["800–899", "2,546", "54.1%"],
        ["900–999", "1,895", "48.9%"], ["1,000–1,199", "2,044", "50.3%"], ["1,200–1,499", "1,380", "42.9%"],
        ["1,500–2,239", "325", "37.5%"],
    ], note="Overall rate: 63.1%. Notebook Table 6.")
    t_bands = table("bands", "Failure rate in business-relevant operating bands", ["Operating band", "Engines", "Share of data", "Needs maintenance"], [
        ["Engine rpm &lt; 300", "22", "0.1%", "100.0%"], ["Engine rpm &gt; 1,500", "320", "1.6%", "38.1%"],
        ["Lub oil pressure &lt; 1 bar", "221", "1.1%", "59.7%"], ["Fuel pressure &lt; 1 bar", "116", "0.6%", "44.0%"],
        ["Fuel pressure &gt; 15 bar", "333", "1.7%", "71.8%"], ["Coolant pressure &lt; 0.5 bar", "125", "0.6%", "60.0%"],
        ["Lub oil temp &gt; 85 °C", "950", "4.9%", "53.4%"], ["Coolant temp &gt; 100 °C", "2", "0.0%", "50.0%"],
        ["<b>All engines (baseline)</b>", "<b>19,535</b>", "<b>100.0%</b>", "<b>63.1%</b>"],
    ], note="Notebook Table 7.")
    t_ins = table("insights", "EDA insights and business implications", ["#", "Insight", "Evidence", "Business implication"], [
        ["1", "<b>Low engine speed is the strongest warning sign</b>", "r ≈ −0.27; 84.2% failure rate in the slowest rpm quintile vs 46.5% in the fastest; 81.9% below 600 rpm; 100% below 300 rpm", "Use sustained low-rpm operation (below about 600 rpm) as a simple, explainable inspection trigger"],
        ["2", "<b>High fuel pressure raises risk</b>", "r ≈ +0.12; 71.8% failure rate above 15 bar", "Monitor fuel-system pressure as a secondary trigger (regulator or injector checks)"],
        ["3", "<b>Faulty engines run slightly cooler, with higher oil pressure</b>", "Lower median oil and coolant temperatures and higher oil pressure in class 1", "Engines may be labouring or not reaching operating temperature; field engineers should confirm this"],
        ["4", "<b>Most engines in the data need maintenance</b>", "63.1% class 1", "Prioritising the inspection queue matters as much as detection; rank engines by predicted risk"],
        ["5", "<b>Some readings look like sensor faults</b>", "A coolant reading of 195.5 °C; near-zero pressures with failure rates at or below average", "Add sensor-health checks so faulty sensors don't trigger or hide alerts"],
        ["6", "<b>Signals are weak individually but independent, and they add up</b>", "All sensor-to-sensor |r| &lt; 0.1; overlapping classes; 35% → 89% failure rate across rpm × fuel-pressure cells", "A multivariate tree-based model is needed; expect a modest but valuable lift over the 63% baseline"],
    ], align="llll", cls="wide")

    return f"""
{h(2, "4", "Exploratory data analysis", new_page=True)}
{h(3, "4.1", "Data collection and background")}
<p>The dataset, <code>engine_data.csv</code>, was provided by the program as part of the capstone brief [1]. Each row is one snapshot of an
engine's six sensor readings with a label saying whether the engine needs maintenance. The data has no timestamps or engine identifiers, so
each snapshot is treated as an independent observation. [[T:dict]] lists the columns.</p>
{t_dict}
{h(3, "4.2", "Methodology")}
<p>The analysis was done in Python with pandas [11], SciPy [10], matplotlib and seaborn [14] (notebook sections 3–7). It looks at the data in four layers:</p>
{ul(["<b>Data overview:</b> shape, types, completeness, duplicates and summary statistics.",
     "<b>Univariate:</b> the class balance of the target; a histogram with a kernel density estimate and a boxplot for each sensor; outliers counted with the 1.5 × IQR rule.",
     "<b>Bivariate:</b> each sensor compared between normal and faulty engines with boxplots, medians, the point-biserial correlation and a Mann–Whitney U test; failure rates within each sensor's quintiles and within operating bands chosen for their business relevance.",
     "<b>Multivariate:</b> Pearson and Spearman correlation matrices; a pairplot of all sensors on a random sample of 3,000 engines; a two-way failure-rate heatmap of the two strongest sensors (rpm × fuel pressure) to look for combined effects."])}
<p>With 19,535 rows even tiny differences are statistically significant, so the analysis focuses on <b>effect sizes</b> (correlations and
failure-rate gaps) rather than p-values alone.</p>
{h(3, "4.3", "Data overview")}
{t_types}
{t_stats}
<p><b>Observations.</b> The dataset has 19,535 snapshots with six numeric sensors and a binary target. There are <b>no missing values and
no duplicate rows</b>, so no imputation is needed. Engine speed is recorded in whole rpm; the other sensors are continuous. There is
<b>no ID column and no column that leaks the answer</b>, so all six sensors are candidate features. Most ranges are physically plausible.
The exception is a single coolant temperature of <b>195.5 °C</b>, far above the normal range of a liquid-cooled engine, which probably
comes from a faulty sensor.</p>

{h(3, "4.4", "Univariate analysis")}
{fig(1, "Almost two-thirds of the engine snapshots are labelled as needing maintenance.", "62%")}
<p><b>Class balance.</b> <b>63.1%</b> of engines (12,317) need maintenance and 36.9% (7,218) are normal. Here the positive class is the
majority, which is unusual for failure data. A model that always says “needs maintenance” is already 63.1% accurate, so accuracy alone is
a weak measure and every split must keep this ratio (stratification).</p>
{fig(2, "Speed, fuel pressure and coolant pressure are right-skewed; lub oil pressure has two peaks; lub oil temperature has a second cluster at 80–88 °C.")}
{fig(3, "Most points beyond the whiskers are long real tails, not isolated errors; the 195.5 °C coolant reading is the exception.")}
{t_iqr}
<p><b>Observations.</b></p>
{ul(["<b>Engine speed</b> is right-skewed, with a median of about 746 rpm: most snapshots are at idle to moderate speed, with a tail to about 2,200 rpm.",
     "<b>Lub oil pressure is bimodal</b>, with peaks near 2.6 and 3.9 bar. Two peaks suggest two groups of engines or operating regimes, which fits the brief's mix of small and large engines.",
     "<b>Fuel and coolant pressure</b> have long upper tails (5.8% and 4.0% of values beyond the IQR fences) and some near-zero readings, which may be sensor dropouts or a real loss of pressure.",
     "<b>Lub oil temperature</b> has a sharp peak at 76–78 °C and a second, flatter cluster at about 80–88 °C. The IQR rule flags 13.4% of values, but these are believable temperatures, not errors.",
     "<b>Coolant temperature</b> is close to normal around 78 °C, apart from the single 195.5 °C reading."])}
{box("Business implications", ul([
    "With almost two-thirds of snapshots flagged, the fleet carries a large maintenance backlog. <b>Deciding which engines to inspect first</b> is as valuable as detecting faults.",
    "The pressure and temperature tails are real operating extremes, so they are <b>kept</b>. Only physically impossible readings are treated as sensor faults."]))}

{h(3, "4.5", "Bivariate analysis")}
{fig(4, "Faulty engines run at lower speed and slightly higher fuel pressure, but the two classes overlap heavily for every sensor.")}
{t_class}
{fig(5, "The failure rate falls steadily with engine speed and rises with fuel pressure; coolant pressure is flat.")}
{fig(6, "Every engine below 300 rpm needs maintenance; the rate falls to 37.5% above 1,500 rpm.")}
{t_rpm}
{t_bands}
<p><b>Observations.</b></p>
{ul(["<b>Engine speed is the strongest single indicator</b> (r ≈ −0.27). Faulty engines run slower: median 690 rpm against 843 rpm. The failure rate falls from <b>84.2%</b> in the lowest rpm quintile to <b>46.5%</b> in the highest. All 22 engines below 300 rpm need maintenance, and <b>81.9%</b> of the 5,064 engines below 600 rpm do.",
     "<b>Fuel pressure is the second indicator</b> (r ≈ +0.12): faulty engines have higher fuel pressure (median 6.42 vs 5.82 bar), and 71.8% of engines above 15 bar need maintenance.",
     "<b>Faulty engines run slightly cooler</b>, with slightly higher lub oil pressure. Lub oil temperature is the third-strongest signal: the failure rate falls from 72% in the coolest quintile to 58% in the warmest.",
     "<b>Coolant pressure is the only sensor with no significant difference</b> between classes (p ≈ 0.08).",
     "<b>Near-zero pressures do not mark faulty engines</b> more than average (failure rates 44–60%, at or below the 63.1% baseline). These readings look more like sensor dropouts than failure signatures.",
     "<b>The classes overlap heavily for every sensor</b>, so no threshold on a single sensor separates them."])}
{box("Business implications", ul([
    "<b>Low engine speed is the clearest early-warning signal.</b> Engines running below about 600 rpm need maintenance in more than 80% of cases, which makes sustained low-rpm operation a simple, explainable inspection trigger.",
    "<b>Unusually high fuel pressure</b> is worth monitoring as a secondary trigger, for example as a sign of regulator or injector problems.",
    "Faulty engines running cooler is consistent with engines that are labouring at low speed or not reaching operating temperature. Field engineers should confirm this.",
    "No single sensor is enough on its own, so a <b>model that combines the sensors</b> is needed."]))}

{h(3, "4.6", "Multivariate analysis")}
{fig(7, "Every sensor-to-sensor correlation is below 0.1 in absolute value; engine speed has the strongest link to the target.")}
{fig(8, "Pearson and Spearman agree: the associations with the target are weak, led by engine speed and fuel pressure.", "80%")}
{fig(9, "No pair of sensors cleanly separates normal from faulty engines.", "84%")}
{fig(10, "The failure rate ranges from 35% (high speed, low fuel pressure) to 89% (low speed, high fuel pressure).", "86%")}
<p><b>Observations.</b></p>
{ul(["<b>The sensors are almost independent</b>: the largest correlation between two sensors is 0.073 (lub oil temp and coolant temp). There is no multicollinearity, each sensor carries separate information, and none has to be dropped as redundant.",
     "<b>Associations with the target are weak</b> in both the linear (Pearson) and rank (Spearman) measures. They agree closely, so the weakness is not an artefact of skew.",
     "<b>The classes overlap in every pair of sensors</b> (Figure 9).",
     "<b>Engine speed and fuel pressure add up</b> (Figure 10): within every fuel-pressure band the failure rate rises as speed falls, and within every speed band it rises with fuel pressure. Together they span 35% to 89%, a much wider range than either sensor alone."])}
{box("Business implications", ul([
    "The signal is spread across several weak, independent sensors and includes thresholds and combined effects. <b>Tree-based ensembles</b> (random forest, gradient boosting, XGBoost) are well suited to this.",
    "The realistic goal is a <b>useful lift over the 63% baseline</b>, not near-perfect accuracy. Results should be expressed in business terms: inspections saved and faults caught."]))}

{h(3, "4.7", "Summary of EDA insights")}
{t_ins}
<p><b>What this means for the next stages.</b> Data preparation needs no imputation or de-duplication. Only the physically implausible
coolant reading should be removed, all six sensors are kept, and the split must be stratified. For modelling, every model is compared
with the flag-everything baseline, the cost of missed faults is reflected in the choice of decision threshold, and tree-based ensembles
are the main candidates.</p>
"""


def data_preparation() -> str:
    t_rules = table("rules", "Data cleaning decisions", ["Item", "Rule", "Reason (evidence from the EDA)"], [
        ["Missing values", "Drop affected rows (safeguard)", "None found ([[T:types]])"],
        ["Duplicate rows", "Drop", "None found"],
        ["Implausible coolant temperature", "Drop rows above <b>120 °C</b>", "The 195.5 °C reading is physically implausible for a liquid-cooled engine and points to a faulty sensor (Figure 2)"],
        ["Near-zero pressures", "<b>Keep</b>", "A plausible loss-of-pressure state, not an impossible value; failure rates in these bands are at or below average ([[T:bands]]); tree models are robust to them"],
        ["IQR outliers / long tails", "<b>Keep</b>", "Real readings, for example the second lub oil temperature cluster at 80–88 °C (Figure 2)"],
        ["Unnecessary columns", "<b>None to remove; keep all six sensors</b>", "No ID, timestamp or leakage column; sensors are nearly independent (max |r| = 0.073, Figure 7), so none is redundant"],
        ["Column names", "Rename to snake_case", "Consistent, code-friendly names (for example <code>Engine rpm</code> → <code>engine_rpm</code>)"],
        ["Feature scaling", "None", "Tree-based models don't depend on feature scale"],
    ], align="lll", cls="wide")
    t_removed = table("removed", "Rows removed by each cleaning rule", ["Step", "Rows"], [
        ["Rows loaded", "19,535"], ["Dropped: duplicate rows", "0"], ["Dropped: missing values", "0"],
        ["Dropped: coolant temp &gt; 120 °C", "1"], ["<b>Rows after cleaning</b>", "<b>19,534</b>"],
    ], note="The removed row (original index 2423: 455 rpm, coolant 195.5 °C) was labelled <i>needs maintenance</i>. Notebook Tables 8–9.")
    t_split = table("split", "Train and test split sizes and class balance", ["Split", "Rows", "Normal (0)", "Faulty (1)", "Faulty share"], [
        ["Train (80%)", "15,627", "5,774", "9,853", "63.05%"], ["Test (20%)", "3,907", "1,444", "2,463", "63.04%"],
        ["<b>Total</b>", "<b>19,534</b>", "<b>7,218</b>", "<b>12,316</b>", "<b>63.05%</b>"],
    ], note="Stratified on the target, <code>random_state = 42</code>. Notebook Table 10.")
    t_ks = table("ks", "Train vs test distribution check (two-sample Kolmogorov–Smirnov test)",
                 ["Sensor", "Train mean", "Test mean", "Train median", "Test median", "KS statistic", "p-value"], [
        ["engine_rpm", "791.69", "789.50", "746.00", "746.00", "0.011", "0.861"],
        ["lub_oil_pressure", "3.301", "3.317", "3.154", "3.188", "0.015", "0.466"],
        ["fuel_pressure", "6.645", "6.697", "6.196", "6.210", "0.012", "0.709"],
        ["coolant_pressure", "2.338", "2.324", "2.166", "2.168", "0.015", "0.437"],
        ["lub_oil_temp", "77.63", "77.70", "76.81", "76.85", "0.017", "0.311"],
        ["coolant_temp", "78.44", "78.34", "78.37", "78.31", "0.014", "0.583"],
    ], note="All p-values &gt; 0.3: no sensor's distribution differs between the splits. Notebook Table 11.")
    return f"""
{h(2, "5", "Data preparation", new_page=True)}
{h(3, "5.1", "Methodology")}
<p>The preparation logic lives in one script, <code>src/prepare_data.py</code>, so the notebook (section 8) and the automated pipeline run
exactly the same code. The script:</p>
<ol>
<li><b>Loads</b> <code>data/engine_data.csv</code> directly from the repository's <code>data</code> folder, using a path relative to the
repository, and re-applies the registration checks. Invalid data stops the run.</li>
<li><b>Renames</b> the columns to snake_case.</li>
<li><b>Cleans</b> the data with the rules in [[T:rules]], each based on evidence from the EDA.</li>
<li><b>Splits</b> the cleaned data into training (80%) and test (20%) sets, <b>stratified</b> on the target so both keep the 63/37 class
ratio, with a fixed random seed (42) for reproducibility.</li>
<li><b>Saves</b> <code>data/train.csv</code> and <code>data/test.csv</code> locally. These files are generated, so they are not committed to git.</li>
</ol>
<p>In GitHub Actions, the <code>prepare</code> job runs this script after <code>register</code> passes and <b>uploads the two files as the
workflow artifact <code>splits</code></b>. The <code>train</code> job downloads that artifact, so training always uses the splits produced in
the same pipeline run.</p>
{h(3, "5.2", "Cleaning decisions")}
{t_rules}
{h(3, "5.3", "Results")}
{t_removed}
{t_split}
{fig(11, "Training and test distributions overlap almost exactly for every sensor.")}
{t_ks}
<p><b>Observations.</b> Cleaning removed <b>one row</b> out of 19,535: the 195.5 °C coolant reading. No duplicates or missing values had to be
handled, and 19,534 rows remain with all six sensors and the target. The stratified split gives <b>15,627 training and 3,907 test rows</b>,
with 63.05% and 63.04% needing maintenance. The Kolmogorov–Smirnov test finds no significant difference between the training and test
distributions of any sensor (all p-values between 0.31 and 0.86), so the test set is a fair sample of the same population.</p>
<p>In the pipeline run for the Step 4 commit (run {CI_RUN}), the <code>prepare</code> job produced the same 15,627 / 3,907 split on
the Linux runner and published the <code>splits</code> artifact (Appendix B).</p>
{box("Business implications", ul([
    "Performance measured on the test set should carry over to new engines from the same fleet, because the split favours neither class nor any operating range.",
    "Cleaning was deliberately minimal: only a physically impossible reading was removed. The model learns from the full range of real conditions it will meet in service, including low-pressure and high-temperature states.",
    "The same script runs automatically in the pipeline, so every retraining uses identical, reproducible splits, and bad data stops the pipeline before a model is trained."]))}
"""


def modelling() -> str:
    t_cand = table("cand", "Candidate models and tuned hyper-parameters", ["Model", "Tuned hyper-parameters", "Sets tried"], [
        ["Baseline (majority class)", "none: flags every engine as <i>needs maintenance</i>", "–"],
        ["Decision tree", "<code>max_depth</code>, <code>min_samples_leaf</code>, <code>criterion</code>, <code>class_weight</code>", "30"],
        ["Bagging (trees) [8]", "<code>n_estimators</code>, <code>max_samples</code>, <code>max_features</code>, tree <code>min_samples_leaf</code>", "12"],
        ["Random forest [5]", "<code>n_estimators</code>, <code>max_depth</code>, <code>min_samples_leaf</code>, <code>max_features</code>, <code>class_weight</code>", "15"],
        ["AdaBoost [7]", "<code>n_estimators</code>, <code>learning_rate</code>, tree <code>max_depth</code>", "12"],
        ["Gradient boosting [6]", "<code>n_estimators</code>, <code>learning_rate</code>, <code>max_depth</code>, <code>subsample</code>, <code>min_samples_leaf</code>", "12"],
        ["XGBoost [3]", "<code>n_estimators</code>, <code>learning_rate</code>, <code>max_depth</code>, <code>subsample</code>, <code>colsample_bytree</code>, <code>min_child_weight</code>, <code>reg_lambda</code>", "20"],
        ["<b>Total</b>", "", "<b>101</b>"],
    ], align="llr", note="The value lists searched for each hyper-parameter are in <code>candidates()</code> in <code>src/train_model.py</code> (Appendix C.3).")
    t_runs = table("runs", "MLflow experiment “engine-predictive-maintenance”: runs logged per candidate",
                   ["Model", "Parent run id", "Child runs (parameter sets)", "Best CV ROC-AUC", "Worst CV ROC-AUC"], [
        ["XGBoost", "a505b454", "20", "0.7030", "0.6845"], ["Gradient boosting", "a0056f74", "12", "0.7024", "0.6873"],
        ["AdaBoost", "267bd5c6", "12", "0.7006", "0.6321"], ["Random forest", "7a56db9d", "15", "0.7005", "0.6907"],
        ["Bagging", "7435d561", "12", "0.6937", "0.6380"], ["Decision tree", "971975bc", "30", "0.6867", "0.6374"],
        ["Baseline", "490bbbf4", "0", "–", "–"],
    ], note="Run ids are shortened to 8 characters. The five best XGBoost child runs are in Appendix [[T:top5]]. Notebook Table 13.")
    t_cmp = table("cmp", "Model comparison against the baseline (sorted by cross-validated ROC-AUC)",
                  ["Model", "CV ROC-AUC", "± std", "Test ROC-AUC", "Test PR-AUC", "Acc. @0.5", "F1 @0.5", "Threshold", "Recall", "Precision", "False alarms", "Missed faults"], [
        ["<b>XGBoost (selected)</b>", "<b>0.703</b>", "0.006", "<b>0.702</b>", "<b>0.800</b>", "0.666", "0.764", "0.467", "0.901", "0.673", "1,076", "244"],
        ["Gradient boosting", "0.702", "0.006", "0.700", "0.798", "0.664", "0.763", "0.467", "0.901", "0.675", "1,068", "243"],
        ["AdaBoost", "0.701", "0.006", "0.700", "0.798", "0.663", "0.763", "0.464", "0.907", "0.674", "1,080", "229"],
        ["Random forest", "0.700", "0.006", "0.696", "0.792", "0.665", "0.761", "0.461", "0.900", "0.675", "1,068", "247"],
        ["Bagging", "0.694", "0.008", "0.693", "0.789", "0.659", "0.774", "0.512", "0.903", "0.668", "1,108", "238"],
        ["Decision tree", "0.687", "0.008", "0.676", "0.769", "0.632", "0.681", "0.315", "0.899", "0.666", "1,110", "248"],
        ["Baseline (flag every engine)", "0.500", "0.000", "0.500", "0.630", "0.630", "0.773", "–", "1.000", "0.630", "1,444", "0"],
    ], cls="small wide",
        note="CV = 5-fold stratified cross-validation on the training split; selection uses the CV ROC-AUC column only. “@0.5” = default cut-off. Threshold, recall, precision, false alarms (FP) and missed faults (FN) are on the 3,907 test engines at each model's tuned threshold. Notebook Table 12.")
    t_biz = table("biz", "Business view of the 3,907 test engines",
                  ["Policy", "Engines flagged", "Faults caught (TP)", "Faults missed (FN)", "Needless inspections (FP)", "Healthy cleared (TN)", "Precision of a flag"], [
        ["Baseline: flag every engine", "3,907", "2,463", "0", "1,444", "0", "63.0%"],
        ["XGBoost at 0.5", "3,067", "2,113", "350", "954", "490", "68.9%"],
        ["<b>XGBoost at tuned threshold 0.467</b>", "<b>3,295</b>", "<b>2,219</b>", "<b>244</b>", "<b>1,076</b>", "<b>368</b>", "<b>67.3%</b>"],
    ], cls="wide", note="Notebook Table 15.")
    t_thr = table("thr", "Recall target vs missed faults and needless inspections (test set)",
                  ["Recall target", "Threshold", "Test recall", "Test precision", "Faults missed (FN)", "Needless inspections (FP)", "Inspections saved vs baseline"], [
        ["0.80", "0.532", "0.813", "0.708", "461", "826", "1,079"], ["0.85", "0.502", "0.853", "0.689", "361", "947", "858"],
        ["<b>0.90 (chosen)</b>", "<b>0.467</b>", "<b>0.901</b>", "<b>0.673</b>", "<b>244</b>", "<b>1,076</b>", "<b>612</b>"],
        ["0.95", "0.418", "0.951", "0.658", "121", "1,219", "346"], ["0.98", "0.371", "0.981", "0.646", "48", "1,322", "170"],
    ], cls="wide", note="Each threshold is chosen on out-of-fold training predictions, then applied once to the test set. Notebook Table 16.")
    t_imp = table("imp", "XGBoost feature importance", ["Sensor", "Permutation importance (drop in test ROC-AUC)", "± std", "Built-in importance (gain)"], [
        ["engine_rpm", "0.1378", "0.0080", "0.526"], ["fuel_pressure", "0.0275", "0.0044", "0.166"],
        ["lub_oil_temp", "0.0145", "0.0034", "0.122"], ["lub_oil_pressure", "0.0131", "0.0019", "0.079"],
        ["coolant_pressure", "0.0035", "0.0008", "0.055"], ["coolant_temp", "0.0027", "0.0008", "0.052"],
    ], note="Permutation importance: 20 shuffles of each sensor on the test set. Notebook Table 17.")
    t_meta = table("meta", "Saved model files (committed to the repository by the pipeline)", ["File", "Contents"], [
        ["<code>models/best_model.joblib</code>", "The fitted XGBoost classifier (refit on the full training split)"],
        ["<code>models/model_metadata.json</code>", "Model name and parameters; feature order the app must use; positive class; threshold 0.467 and the recall target; CV and test metrics at 0.5 and at the threshold; train/test sizes; dataset SHA-256; git commit; MLflow run id; library versions"],
        ["<code>models/model_comparison.csv</code>", "The full comparison of all seven candidates ([[T:cmp]])"],
    ], align="ll")
    return f"""
{h(2, "6", "Model building with experiment tracking", new_page=True)}
{h(3, "6.1", "Methodology")}
<p>Training lives in <code>src/train_model.py</code>, so the notebook (section 9) and the <code>train</code> job in GitHub Actions run the same
code on the same splits.</p>
<ol>
<li><b>Load the data.</b> The script loads <code>data/train.csv</code> (15,627 rows) and <code>data/test.csv</code> (3,907 rows). In the pipeline,
the <code>train</code> job first downloads them from the <b><code>splits</code> workflow artifact</b> created by the <code>prepare</code> job.
The script checks that both files exist and contain the expected columns.</li>
<li><b>Define the models and parameters.</b> A majority-class baseline plus six tree-based classifiers, each with a grid of hyper-parameter
values ([[T:cand]]). Tree models suit this data: all inputs are numeric, they need no scaling, and they capture thresholds and combined
effects such as rpm × fuel pressure.</li>
<li><b>Tune.</b> <code>RandomizedSearchCV</code> [2] samples parameter sets from each grid (101 in total) and scores each with
<b>5-fold stratified cross-validation on the training split only</b>.</li>
<li><b>Select on cross-validated ROC-AUC.</b> ROC-AUC measures how well a model ranks faulty engines above healthy ones (0.5 = no skill,
1.0 = perfect) [12]. F1 at the default 0.5 cut-off was the original plan but cannot be used here. With 63% faulty engines the do-nothing
baseline scores F1 = 0.773, higher than every real model at 0.5 (about 0.76), so F1 would select a model that learns nothing.</li>
<li><b>Set the operating threshold.</b> A missed fault costs far more than an extra inspection, so the cut-off is the one that keeps
<b>recall ≥ 0.90</b> with the highest precision. It is chosen on <b>out-of-fold predictions from the training split</b>, never on the test set.</li>
<li><b>Evaluate once on the test set:</b> ROC-AUC, PR-AUC, accuracy, precision, recall, F1 and the confusion matrix.</li>
<li><b>Log everything in MLflow</b> [4] (section 6.3).</li>
<li><b>Save the best model</b> with its metadata to <code>models/</code>. The pipeline then commits it to the repository (section 6.7).</li>
</ol>
{t_cand}
{h(3, "6.2", "Tuning results")}
{fig(12, "Each dot is one parameter set scored by 5-fold CV; the boosted ensembles and the random forest stay close to their best whatever the settings.")}
<p><b>Observations.</b> Tuning matters most for the weaker learners: decision-tree, bagging and AdaBoost settings range from about 0.63 to
0.70 ROC-AUC. The boosted ensembles and the random forest stay within about 0.02 of their best. The best XGBoost settings are
200 trees, depth 3, learning rate 0.03, row subsample 0.85, column subsample 0.6, minimum child weight 5 and L2 penalty 5. This is a
small, strongly regularised model, which fits a weak, noisy signal.</p>
{h(3, "6.3", "Experiment tracking with MLflow")}
<p>Every candidate is logged as an MLflow <b>parent run</b>. Each parameter set tried is a nested <b>child run</b>, so all 101 tuned
parameter sets are recorded. The tracking store is local (<code>mlruns/</code>, git-ignored), and the pipeline uploads it as the
<b><code>mlflow-runs</code></b> artifact, so the runs from every pipeline execution can be downloaded and inspected.</p>
{ul(["<b>Child run (per parameter set):</b> every tuned hyper-parameter, plus the CV mean and standard deviation of ROC-AUC, PR-AUC, F1, recall, precision and accuracy.",
     "<b>Parent run (per candidate):</b> the best parameters (<code>best_*</code>), the CV metrics, the chosen threshold, the training time, and test metrics at 0.5 and at the threshold. Tags hold the dataset hash and git commit.",
     "<b>Best run:</b> tagged <code>best_model = true</code>, with the model file, its metadata and the comparison table attached as artifacts."])}
{t_runs}
{h(3, "6.4", "Model evaluation")}
{t_cmp}
<p><b>Observations.</b></p>
{ul(["<b>Every model beats the baseline on ranking quality, but the lift is modest.</b> The tuned ensembles reach a CV ROC-AUC of about 0.70. XGBoost scores <b>0.703 ± 0.006</b> in cross-validation and <b>0.702</b> on the unseen test set. The two agree closely, so the model is not overfitting. Its test PR-AUC is 0.800 against 0.630 for the baseline.",
     "<b>The top four models are statistically tied.</b> XGBoost, gradient boosting, AdaBoost and random forest are within 0.0024 ROC-AUC of each other, less than one CV standard deviation. XGBoost was selected on the CV score alone. It is also the fastest of the four to train (35 s vs 78–143 s), which suits automatic retraining.",
     "<b>At the default 0.5 cut-off, F1 is no guide.</b> XGBoost's F1 (0.764) is slightly below the baseline's (0.773), even though its accuracy is higher (0.666 vs 0.630). This confirms the choice of ROC-AUC for selection and a separately tuned threshold."])}
{fig(13, "The ROC curve sits clearly above the no-skill diagonal; precision stays above the 63% base rate across most of the recall range.")}
{fig(14, "The baseline flags all 1,444 healthy test engines; XGBoost at 0.5 clears 490 but misses 350 faults; at 0.467 it clears 368 while missing 244.")}
{t_biz}
<p><b>Reading the business view.</b> At the tuned threshold the model flags 3,295 of the 3,907 test engines instead of all of them:
<b>612 fewer inspections (−16%)</b> and <b>368 fewer needless inspections (−25%)</b>. A flag is right 67.3% of the time instead of 63.0%.
The price is <b>244 missed faults (9.9% of faulty engines)</b>.</p>
{h(3, "6.5", "Choosing the decision threshold")}
{fig(15, "Lowering the cut-off raises recall but adds needless inspections; the dashed line marks the chosen 0.467.")}
{t_thr}
<p><b>Observations.</b> The cut-off is a business lever. Moving from 90% to 95% recall catches 123 more faults for 143 more needless
inspections, about <b>1.2 inspections per extra fault caught</b>. Dropping to 80% recall saves 1,079 inspections but misses 461 faults.
Because the thresholds were chosen on training data, the recall achieved on the test set (0.813–0.981) lands on or just above each target,
which shows the threshold rule generalises.</p>
{h(3, "6.6", "What drives the prediction")}
{fig(16, "Shuffling engine speed costs 0.14 ROC-AUC; the coolant sensors add almost nothing.")}
{t_imp}
<p><b>Observations.</b> Engine speed dominates. Shuffling it drops test ROC-AUC by 0.14. Fuel pressure (0.03), lub oil temperature
(0.015) and lub oil pressure (0.013) follow, and both coolant sensors add almost nothing (≤ 0.004). This matches the EDA ranking (sections
4.5–4.6), so the model's behaviour is explainable to engineers.</p>
{h(3, "6.7", "Saving the best model for the pipeline")}
<p>The selected model is refit on the full training split and saved with <code>joblib</code>, together with a metadata file that records
everything the deployment app needs ([[T:meta]]). In GitHub Actions, the <code>train</code> job uploads these files as the
<b><code>model</code></b> artifact. A final <code>commit-model</code> job downloads the artifact and commits <code>models/</code> back to the
<code>main</code> branch. The commit message carries <code>[skip ci]</code> so the commit does not start another run.</p>
{t_meta}
<p>In run {CI_RUN}, all four jobs passed (training took 7 minutes on the runner), and the pipeline pushed its own commit
<code>611cf97</code> with the CI-trained model. That model picked the same XGBoost parameters; its test ROC-AUC (0.701) and confusion
matrix differ only in the third decimal from the notebook run, which is normal for XGBoost across operating systems (Appendix B).</p>
{box("Business implications", ul([
    "<b>Use the model to prioritise, not to clear engines.</b> It ranks engines by risk well enough to cut workshop load by about a sixth while still catching 9 in 10 faults. It is not accurate enough to declare an engine safe on its own.",
    "<b>Set the threshold from real costs.</b> If a roadside breakdown costs more than about 1.2 routine inspections (very likely once towing, downtime and secondary damage are counted), a higher recall target such as 0.95 pays off. The pipeline can retrain with a different target recall in one setting.",
    "<b>Engine speed is the first thing to check</b>, followed by fuel pressure and lubrication readings. Coolant readings alone are a weak signal in this data.",
    "<b>The ceiling is in the data, not the algorithm.</b> Six very different models all stop near ROC-AUC 0.70. A single snapshot of six sensors carries limited information."]))}
"""


def implications() -> str:
    t_rec = table("recs", "Business implications and next steps", ["#", "Implication / recommendation", "Supporting evidence"], [
        ["1", "<b>Rank the inspection queue by predicted risk.</b> Inspect the highest-risk engines first rather than all flagged engines equally.", "63.1% of engines need maintenance; model precision 67.3% vs 63.0% for blanket inspection ([[T:biz]])"],
        ["2", "<b>Adopt the 90%-recall operating point as a starting policy</b>, then tune it with real repair and breakdown costs.", "−16% inspections, −25% needless inspections, 244 of 2,463 faults missed ([[T:thr]])"],
        ["3", "<b>Add a simple low-speed alert</b> (sustained operation below about 600 rpm) alongside the model, as an explainable rule for operators.", "81.9% failure rate below 600 rpm; rpm is the dominant model feature ([[T:rpmband]] and [[T:imp]])"],
        ["4", "<b>Monitor fuel-system pressure</b> as a secondary trigger.", "71.8% failure rate above 15 bar ([[T:bands]])"],
        ["5", "<b>Add sensor-health checks</b> for impossible or dropped-out readings before they reach the model.", "195.5 °C coolant reading; near-zero pressures behave like dropouts (section 4.5)"],
        ["6", "<b>Collect richer data</b>: sensor history over time, vibration, engine age and type, maintenance records.", "All models plateau at ROC-AUC ≈ 0.70 ([[T:cmp]])"],
    ], align="lll", cls="wide")
    return f"""
{h(2, "7", "Business implications and next steps", new_page=True)}
{h(3, "7.1", "Implications for the business")}
{t_rec}
{h(3, "7.2", "Limitations")}
{ul(["<b>Snapshots, not histories.</b> Each row is a single moment with no engine identifier or time stamp, so the model cannot use trends (for example a falling oil pressure over a week), which are usually the strongest maintenance signals.",
     "<b>Label definition.</b> “Needs maintenance” is a binary label of unknown origin. Its 63% prevalence is far higher than a typical fleet's failure rate, so the threshold and the savings figures should be re-checked on real fleet data before use.",
     "<b>Units.</b> Pressures are assumed to be in bar, based on the observed range.",
     "<b>Modest ranking skill.</b> A ROC-AUC of 0.70 is useful for prioritising but not for automated decisions without a human in the loop."])}
{h(3, "7.3", "Next steps (final report)")}
{ul(["<b>Deployment:</b> a Streamlit app that loads <code>models/best_model.joblib</code> from the repository, takes the six sensor readings, builds a one-row data frame in the saved feature order, and shows the risk probability and the maintenance decision at the saved threshold. Deploy it on Streamlit Community Cloud with a pinned dependencies file.",
     "<b>Automated workflow:</b> extend <code>pipeline.yml</code> so the full workflow runs end to end on every relevant push, and pushes code and model updates back to <code>main</code> automatically.",
     "<b>Output evaluation:</b> repository link, folder structure, workflow run and app screenshots.",
     "<b>Actionable recommendations:</b> refine the recommendations above into an alerting and maintenance-prioritisation policy."])}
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
        "GitHub Docs. <i>Store and share data with workflow artifacts</i>; <i>Workflow syntax for GitHub Actions</i>. docs.github.com (accessed November 2026).",
        "Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. <i>Computing in Science &amp; Engineering</i>, 9(3), 90–95; Waskom, M. L. (2021). seaborn: Statistical data visualization. <i>Journal of Open Source Software</i>, 6(60), 3021.",
    ]
    items = "".join(f"<li>{r}</li>" for r in refs)
    return f"""
{h(2, "8", "References", new_page=True)}
<ol class="refs">{items}</ol>
<p class="muted">All text, code and figures in this report are the learner's own work, produced with the libraries cited above. No text or
figures were copied from other sources.</p>
"""


def appendix() -> str:
    reg = registration_output()
    t_top5 = table("top5", "Top five MLflow child runs for XGBoost (tuned parameters and CV scores)",
                   ["Rank", "min_child_weight", "colsample_bytree", "max_depth", "subsample", "learning_rate", "n_estimators", "reg_lambda", "CV ROC-AUC", "± std", "CV F1"], [
        ["1", "5", "0.6", "3", "0.85", "0.03", "200", "5", "0.7030", "0.0062", "0.7642"],
        ["2", "1", "0.6", "2", "1.0", "0.1", "100", "1", "0.7023", "0.0054", "0.7638"],
        ["3", "1", "1.0", "4", "0.85", "0.03", "100", "1", "0.7016", "0.0063", "0.7640"],
        ["4", "10", "0.6", "2", "0.85", "0.05", "100", "1", "0.7014", "0.0060", "0.7684"],
        ["5", "5", "1.0", "4", "0.85", "0.05", "100", "5", "0.7012", "0.0068", "0.7617"],
    ], appendix=True, cls="small wide", note="Notebook Table 14.")
    t_ci = table("ci", f"GitHub Actions run {CI_RUN} (push of the Step 4 commit 729850f)", ["Job", "Needs", "Duration", "Result / output"], [
        ["Register and validate dataset", "–", "1 min 03 s", "Passed; registry up to date"],
        ["Clean and split data", "register", "1 min 07 s", "Passed; artifact <code>splits</code> (train.csv, test.csv)"],
        ["Train models", "prepare", "6 min 58 s", "Passed; artifacts <code>mlflow-runs</code> and <code>model</code>; summary in the job log"],
        ["Commit model", "train", "9 s", "Passed; pushed commit 611cf97 “Update best model from run … [skip ci]”"],
    ], align="llll", appendix=True, note=f"Run page: {CI_RUN_URL}")
    t_cmp_ci = table("cicmp", "Notebook (Windows) run vs pipeline (Linux) run of the selected model", ["Metric", "Notebook run", "Pipeline run (committed model)"], [
        ["Selected model and parameters", "XGBoost, same parameters", "XGBoost, same parameters"],
        ["CV ROC-AUC", "0.7030", "0.7028"], ["Test ROC-AUC", "0.702", "0.701"], ["Threshold", "0.467", "0.466"],
        ["Test recall / precision at the threshold", "0.901 / 0.673", "0.901 / 0.674"],
        ["Needless inspections (FP) / missed faults (FN)", "1,076 / 244", "1,071 / 245"],
    ], align="lll", appendix=True, note="All scikit-learn models reproduced exactly; XGBoost's histogram algorithm gives tiny numeric differences across operating systems and CPUs.")
    t_checks = table("checks", "Additional automated checks of the training code", ["Check", "Result"], [
        ["Threshold rule returns the highest-precision cut-off with recall ≥ target (compared with a brute-force search)", "Passed"],
        ["Threshold rule falls back to the lowest cut-off when no threshold reaches the target", "Passed"],
        ["Missing split file, missing column and unknown model name stop the script with exit code 1", "Passed"],
        ["The saved model, reloaded from disk, reproduces the logged test metrics exactly", "Passed"],
        ["Two runs with the same seed give identical metadata (reproducibility)", "Passed"],
        ["Total", "20 of 20 checks passed"],
    ], align="ll", appendix=True)
    t_exp = table("exp", "Intermediate experiments and design decisions", ["Experiment", "Finding", "Decision"], [
        ["Select models on F1 for class 1 (original plan)", "The flag-everything baseline scores F1 0.773; every tuned model scores about 0.76 at 0.5", "Select on CV ROC-AUC; tune the threshold for recall ≥ 0.90"],
        ["Larger random-forest grid (more trees and feature options)", "231 s locally (about 12 min on the CI runner) for CV ROC-AUC 0.7009", "Trimmed grid: 0.7005, selection unchanged, far faster pipeline"],
        ["Threshold chosen on the test set", "Would leak test information into the model choice", "Threshold chosen on out-of-fold training predictions only"],
        ["Drop vs cap the 195.5 °C coolant reading", "Only one row; capping would invent a value", "Drop the row"],
    ], align="lll", appendix=True, cls="wide")
    code_files = [
        ("C.1", ROOT / "src" / "register_data.py", "src/register_data.py: dataset registration and validation"),
        ("C.2", ROOT / "src" / "prepare_data.py", "src/prepare_data.py: cleaning and stratified split"),
        ("C.3", ROOT / "src" / "train_model.py", "src/train_model.py: tuning, MLflow tracking, evaluation, saving"),
        ("C.4", ROOT / ".github" / "workflows" / "pipeline.yml", ".github/workflows/pipeline.yml: GitHub Actions pipeline"),
    ]
    return f"""
{h(2, "A", "Appendix A: Dataset registration evidence", new_page=True)}
{h(3, "A.1", "Output of the registration script")}
<p>Raw console output of <code>python src/register_data.py</code>, run from the repository root.</p>
<pre class="out">{esc(reg)}</pre>
{h(3, "A.2", "Repository folder structure")}
<p>Files tracked by git, plus the generated folders that are git-ignored and shared as pipeline artifacts.</p>
<pre class="out">{esc(repo_tree())}</pre>
{h(2, "B", "Appendix B: Model logs, pipeline evidence and additional checks", new_page=True)}
{h(3, "B.1", "Training log (notebook run)")}
<pre class="out">  baseline           cv ROC-AUC 0.5000 ± 0.0000  test ROC-AUC 0.5000  (13s)
  decision_tree      cv ROC-AUC 0.6867 ± 0.0076  test ROC-AUC 0.6755  (31s)
  bagging            cv ROC-AUC 0.6937 ± 0.0081  test ROC-AUC 0.6931  (75s)
  random_forest      cv ROC-AUC 0.7005 ± 0.0064  test ROC-AUC 0.6957  (143s)
  adaboost           cv ROC-AUC 0.7006 ± 0.0062  test ROC-AUC 0.7002  (78s)
  gradient_boosting  cv ROC-AUC 0.7024 ± 0.0057  test ROC-AUC 0.7000  (99s)
  xgboost            cv ROC-AUC 0.7030 ± 0.0062  test ROC-AUC 0.7018  (35s)
Training finished in 487 s
Selected model: XGBoost
Best hyper-parameters: {{'subsample': 0.85, 'reg_lambda': 5, 'n_estimators': 200, 'min_child_weight': 5,
                        'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 0.6}}</pre>
{h(3, "B.2", "MLflow child runs")}
{t_top5}
<p>All 101 child runs are listed in the executed notebook and in the <code>mlflow-runs</code> artifact of each pipeline run.</p>
{h(3, "B.3", "Pipeline run evidence")}
{t_ci}
{t_cmp_ci}
{h(3, "B.4", "Additional checks and intermediate experiments")}
{t_checks}
{t_exp}
{h(2, "C", "Appendix C: Source code", new_page=True)}
<p>The full source of the scripts behind this report, as committed to the repository. The notebook imports these scripts and adds the
analysis and plotting code (see the companion HTML notebook).</p>
{"".join(h(3, num, title.split(":")[0]) + code_block(p, title) for num, p, title in code_files)}
"""


CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm;
  @bottom-center { content: "Page " counter(page) " of " counter(pages); font: 8.5pt 'Segoe UI', Arial, sans-serif; color: #5a606c; }
  @bottom-left { content: "J. Pramanik · Project 3 – Predictive Maintenance · Interim report"; font: 7.5pt 'Segoe UI', Arial, sans-serif; color: #8a909c; }
}
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: Calibri, 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.42; color: #1c1e22; margin: 0; }
h1, h2, h3 { font-family: 'Segoe UI', Arial, sans-serif; color: #17324f; break-after: avoid; }
h2 { font-size: 17pt; margin: 0 0 4mm; padding-bottom: 1.5mm; border-bottom: 2px solid #17324f; }
h3 { font-size: 12pt; margin: 6mm 0 2mm; }
h2 .num, h3 .num { color: #2f6db5; margin-right: 1.5mm; }
.newpage { break-before: page; }
p { margin: 0 0 2.6mm; text-align: justify; }
ul, ol { margin: 0 0 2.6mm; padding-left: 6mm; }
li { margin-bottom: 1mm; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9pt; background: #f1f3f6; padding: 0 0.6mm; border-radius: 2px; }
.muted { color: #5a606c; }
.cover { height: 255mm; display: flex; flex-direction: column; justify-content: center; }
.kicker { font: 600 11pt 'Segoe UI', Arial; letter-spacing: .08em; text-transform: uppercase; color: #2f6db5; }
.title { font-size: 28pt; line-height: 1.15; margin: 4mm 0 3mm; }
.subtitle { font: 14pt 'Segoe UI', Arial; color: #3a4250; }
.rule { height: 3px; background: #17324f; width: 40mm; margin: 8mm 0; }
table.meta { border-collapse: collapse; font-size: 10.5pt; margin-bottom: 12mm; }
table.meta td { padding: 1.6mm 4mm 1.6mm 0; vertical-align: top; border: none; }
table.meta td:first-child { color: #5a606c; width: 34mm; font-weight: 600; }
.cover-key { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4mm; }
.cover-key div { border-top: 3px solid #2f6db5; padding-top: 2mm; }
.cover-key b { display: block; font: 700 20pt 'Segoe UI', Arial; color: #17324f; }
.cover-key span { font-size: 9pt; color: #3a4250; }
.tbl { margin: 3mm 0 4mm; break-inside: avoid; }
.tcap { font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.2pt; color: #17324f; margin-bottom: 1.2mm; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; line-height: 1.3; }
th { background: #17324f; color: #fff; font-weight: 600; padding: 1.4mm 1.8mm; vertical-align: bottom; }
td { padding: 1.1mm 1.8mm; border-bottom: 1px solid #dde1e7; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f6f8fa; }
th.r, td.r { text-align: right; } th.l, td.l { text-align: left; }
.tbl.small table { font-size: 7.9pt; } .tbl.small th, .tbl.small td { padding: 1mm 1.2mm; }
.tnote { font-size: 8.2pt; color: #5a606c; margin-top: 1.2mm; }
figure { margin: 3mm auto 4.5mm; break-inside: avoid; }
figure img { width: 100%; display: block; border: 1px solid #e3e6eb; }
figcaption { font-size: 8.8pt; color: #3a4250; margin-top: 1.4mm; }
figcaption .read { color: #3a4250; }
.box { border-left: 4px solid #1d8049; background: #eef7f1; padding: 2.5mm 4mm 1mm; margin: 3mm 0 4mm; -webkit-box-decoration-break: clone; box-decoration-break: clone; }
.box li { break-inside: avoid; }
.boxt { font: 700 9.5pt 'Segoe UI', Arial; color: #1d6b3f; text-transform: uppercase; letter-spacing: .05em; margin-bottom: 1.2mm; }
.box ul { margin-bottom: 1.5mm; }
.toc .entry { display: flex; align-items: baseline; font-size: 10pt; margin: 0.9mm 0; }
.toc .entry.l2 { font-weight: 700; margin-top: 2mm; }
.toc .entry.l3 { padding-left: 7mm; }
.toc .entry .dots { flex: 1; border-bottom: 1px dotted #9aa0aa; margin: 0 2mm; transform: translateY(-1mm); }
.toc .lst { font-size: 9pt; margin: 0.5mm 0; display: flex; }
.toc .lst b { min-width: 19mm; color: #17324f; }
.toc h2.plain { font-size: 14pt; }
.toc .cols { columns: 1; }
pre.out { font-family: Consolas, 'Courier New', monospace; font-size: 7.8pt; line-height: 1.3; background: #f6f8fa; border: 1px solid #dde1e7; padding: 2.5mm 3mm; white-space: pre-wrap; word-break: break-word; }
.codehead { font: 600 9pt 'Segoe UI', Arial; color: #17324f; margin: 2mm 0 1mm; }
pre.code { font-family: Consolas, 'Courier New', monospace; font-size: 7pt; line-height: 1.28; background: #fbfbfc; border: 1px solid #e3e6eb; padding: 2mm 2.5mm; white-space: pre-wrap; word-break: break-word; margin: 0 0 4mm; }
pre.code .ln { color: #a0a6b0; display: inline-block; width: 7mm; user-select: none; }
ol.refs li { margin-bottom: 2mm; text-align: left; }
"""


def toc_html(pages: dict[str, int] | None) -> tuple[str, str, str]:
    def pg(key: str) -> str:
        return str(pages.get(key, "")) if pages else "00"
    toc = []
    for num, title, level in HEADINGS:
        toc.append(f'<div class="entry l{level}"><span>{num}&nbsp;&nbsp;{esc(title)}</span><span class="dots"></span>'
                   f'<span>{pg("H" + num)}</span></div>')
    lof = "".join(f'<div class="lst"><b>Figure {n}</b><span>{esc(t)}</span></div>' for n, t in FIGURES)
    lot = "".join(f'<div class="lst"><b>Table {i}</b><span>{esc(t)}</span></div>' for i, (_, t) in enumerate(TABLES, 1))
    lot += "".join(f'<div class="lst"><b>Table B{i}</b><span>{esc(t)}</span></div>' for i, (_, t) in enumerate(APPENDIX_TABLES, 1))
    return "".join(toc), lof, lot


def assemble(pages: dict[str, int] | None) -> str:
    for reg in (TABLES, APPENDIX_TABLES, FIGURES, HEADINGS):
        reg.clear()
    body = (cover() + contents_page() + executive_summary() + business_context() + data_registration() + eda()
            + data_preparation() + modelling() + implications() + references() + appendix())
    toc, lof, lot = toc_html(pages)
    body = body.replace("[[TOC]]", toc).replace("[[LOF]]", lof).replace("[[LOT]]", lot)
    numbers = {k: f"Table {i}" for i, (k, _) in enumerate(TABLES, 1)}
    numbers.update({k: f"Table B{i}" for i, (k, _) in enumerate(APPENDIX_TABLES, 1)})
    body = re.sub(r"\[\[T:(\w+)\]\]", lambda m: numbers[m.group(1)], body)
    # Invisible page markers for headings, used to find their page numbers after the first render
    for num, _, _ in HEADINGS:
        anchor = f'id="s{num.replace(".", "-")}">'
        body = body.replace(anchor, anchor + f'<span class="mk">@@H{num}@@</span>', 1)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{LEARNER} – {PROJECT} – Interim report</title>'
            f'<style>{CSS} .mk {{ font-size: 1px; color: #ffffff; letter-spacing: 0; }}</style></head><body>{body}</body></html>')


def find_browser() -> str:
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b
    raise SystemExit("ERROR: Chrome or Edge is needed to print the report to PDF.")


def render(html_text: str) -> None:
    HTML_OUT.write_text(html_text, encoding="utf-8")
    browser = find_browser()
    cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
           f"--print-to-pdf={PDF_OUT}", HTML_OUT.as_uri()]
    subprocess.run(cmd, check=True, capture_output=True, timeout=240)


def heading_pages() -> dict[str, int]:
    from pypdf import PdfReader
    pages: dict[str, int] = {}
    for i, page in enumerate(PdfReader(str(PDF_OUT)).pages, 1):
        text = re.sub(r"\s+", "", page.extract_text() or "")   # markers can be split by spaces/newlines
        for m in re.finditer(r"@@H([\w.]+?)@@", text):
            pages.setdefault("H" + m.group(1), i)
    return pages


def main() -> int:
    render(assemble(None))
    pages = heading_pages()
    render(assemble(pages))
    missing = [n for n, _, _ in HEADINGS if "H" + n not in pages]
    from pypdf import PdfReader
    n_pages = len(PdfReader(str(PDF_OUT)).pages)
    HTML_OUT.unlink(missing_ok=True)
    print(f"Wrote {PDF_OUT.relative_to(ROOT)}  ({n_pages} pages, {PDF_OUT.stat().st_size / 1e6:.1f} MB)")
    print(f"Tables: {len(TABLES)} in the body + {len(APPENDIX_TABLES)} in the appendix; figures: {len(FIGURES)}")
    if missing:
        print("WARNING: page number not found for headings:", ", ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
