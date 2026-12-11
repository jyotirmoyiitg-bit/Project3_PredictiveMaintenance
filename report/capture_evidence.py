"""Capture the output-evaluation screenshots for the report (GitHub and Streamlit).

Drives the locally installed Chrome with Playwright (build-only tool:
`pip install playwright`; no browser download needed) and saves PNG files to
report/evidence/. All pages are public, so no sign-in is used.

Usage (from the repository root):
    python report/capture_evidence.py --app-url https://<name>.streamlit.app [--run-id 123]
    python report/capture_evidence.py --only github
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "evidence"
REPO = "jyotirmoyiitg-bit/Project3_PredictiveMaintenance"
REPO_URL = f"https://github.com/{REPO}"

# A high-risk example engine for the app screenshot (low speed, high fuel pressure)
EXAMPLE = {"Engine speed": "450", "Fuel pressure": "14.0"}


def latest_successful_run() -> int:
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/actions/runs?status=success&per_page=1",
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "capstone-evidence"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))["workflow_runs"][0]["id"]


def github(page, run_id: int) -> None:
    page.set_viewport_size({"width": 1280, "height": 1000})
    page.goto(REPO_URL, wait_until="networkidle")
    # The figure is about the folder structure: crop to the file-list column (the side column
    # with About, Contributors and Languages is left out) and drop the latest-commit bar.
    edge = page.evaluate("""() => {
        const lc = document.querySelector('[data-testid="latest-commit"]');
        let row = lc;
        while (row && row.parentElement && !['TR', 'THEAD'].includes(row.tagName) && row.getAttribute('role') !== 'row'
               && row.parentElement.getBoundingClientRect().height < 120) row = row.parentElement;
        if (row) row.style.display = 'none';
        const table = document.querySelector('table[aria-labelledby="folders-and-files"]') || document.querySelector('table');
        return table ? Math.ceil(table.getBoundingClientRect().right) + 16 : 952;
    }""")
    page.screenshot(path=OUT / "github_repository.png", clip={"x": 0, "y": 0, "width": edge, "height": 1000})
    print("saved github_repository.png")

    page.set_viewport_size({"width": 1280, "height": 760})
    page.goto(f"{REPO_URL}/actions/runs/{run_id}", wait_until="networkidle")
    page.wait_for_timeout(2500)
    page.screenshot(path=OUT / "github_workflow_run.png")
    print("saved github_workflow_run.png")

    page.set_viewport_size({"width": 1280, "height": 700})
    page.goto(f"{REPO_URL}/actions", wait_until="networkidle")
    page.wait_for_timeout(1500)
    page.screenshot(path=OUT / "github_actions_history.png")
    print("saved github_actions_history.png")


def settle(page, app) -> None:
    """Wait until the app has finished drawing and is not reconnecting or re-running."""
    page.wait_for_timeout(2500)
    for _ in range(30):
        busy = app.get_by_text("CONNECTING").count() + app.locator('[data-testid="stStatusWidget"]').count()
        if not busy:
            break
        page.wait_for_timeout(1000)
    page.wait_for_timeout(500)


def streamlit(page, app_url: str) -> None:
    page.set_viewport_size({"width": 1280, "height": 1080})
    page.goto(app_url, wait_until="domcontentloaded")
    # Community Cloud serves the app inside an iframe; a local run does not.
    page.wait_for_timeout(4000)
    app = page
    for frame in page.frames:
        if "/~/+/" in frame.url:
            app = frame
    app.get_by_role("button", name="Predict engine condition").wait_for(timeout=180_000)  # allows for a cold start
    for label, value in EXAMPLE.items():
        box = app.get_by_role("spinbutton", name=label, exact=False)
        box.fill(value)
        box.press("Tab")
    app.get_by_role("button", name="Predict engine condition").click()
    app.get_by_text("points vs threshold").first.wait_for(timeout=60_000)
    app.locator('[data-testid="stDataFrame"] canvas').first.wait_for(timeout=60_000)
    settle(page, app)
    page.screenshot(path=OUT / "streamlit_app_prediction.png")
    print("saved streamlit_app_prediction.png")

    sample = OUT / "sample_engines.csv"
    app.get_by_role("tab", name="Fleet batch (CSV)").click()
    app.locator('input[type="file"]').set_input_files(str(sample))
    app.get_by_text("Engines scored").first.wait_for(timeout=60_000)
    settle(page, app)
    page.set_viewport_size({"width": 1280, "height": 900})
    page.screenshot(path=OUT / "streamlit_app_batch.png")
    print("saved streamlit_app_batch.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--app-url", help="URL of the deployed Streamlit app")
    parser.add_argument("--run-id", type=int, help="workflow run to show (default: latest successful run)")
    parser.add_argument("--only", choices=["github", "streamlit"], help="capture one group only")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_context(device_scale_factor=1.5, color_scheme="light").new_page()
        if args.only != "streamlit":
            github(page, args.run_id or latest_successful_run())
        if args.only != "github":
            if not args.app_url:
                print("ERROR: --app-url is required for the Streamlit screenshots", file=sys.stderr)
                return 1
            streamlit(page, args.app_url)
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
