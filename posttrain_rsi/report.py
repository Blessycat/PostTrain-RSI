"""Offline, numeric-only snapshots for arbitrary recipe objectives."""
from __future__ import annotations

from html import escape
import json
from pathlib import Path
import sys
import tempfile
import zipfile

from .kernel.state import RunStore

_MARK = "<!doctype html>\n<!-- PostTrain-RSI recipe report -->"


def status(run: Path):
    cfg = json.loads((run / "recipe.json").read_bytes())
    state = json.loads((run / "state.json").read_bytes())
    name = cfg["metric"]["name"]
    fields = ("status", "current_phase", "current_step", "max_steps", "measured_candidates",
              "reference_repeats", "workflow_version", "gate_mode")
    return dict({k: state.get(k) for k in fields}, objective=cfg["metric"],
                baseline_value=state.get("baseline_metrics", {}).get(name),
                best_value=state.get("best_metrics", {}).get(name),
                improved=state.get("verified_best_commit") not in (None, state["base"]))


def _num(n):
    return f"{n:.7g}" if type(n) in (int, float) else "—"


def _chart(values):
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    points = []
    for i, v in enumerate(values):
        x = 145 + i * 745 / (len(values) - 1)
        y = 148 - 120 * (v - lo) / (hi - lo) if hi > lo else 88
        points.append(f"{x:.1f},{y:.1f}")
    return (f'<svg viewBox="0 0 904 186" role="img" aria-label="Verified best by round">'
            f'<text x="8" y="33">{_num(hi)}</text><text x="8" y="153">{_num(lo)}</text>'
            '<path d="M145 28H890M145 148H890" stroke="#c9e1db"/>'
            f'<polyline points="{" ".join(points)}" fill="none" stroke="#167563" stroke-width="3"/>'
            f'<text x="145" y="179">Baseline</text><text x="890" y="179" text-anchor="end">'
            f'Round {len(values)-1}</text></svg>')


def render(run, *, live=False):
    data = status(run)
    metric = data["objective"]
    best = data["baseline_value"]
    series = [] if best is None else [best]
    rows = []
    for row in RunStore(run).rows()[:data["current_step"]]:
        raw = row["eval_metrics"].get(metric["name"])
        if row["improved"]:
            best = row["selected_metrics"][metric["name"]]
        series.append(best)
        probes = list(row["probes"].values())
        passed = sum(r["accepted"] is True for r in probes)
        failures = dict.fromkeys(label for ev in [*probes, row["eval_metrics"]]
                                 for label in ev.get("details", {}).get("failed", []))
        reason = " · ".join("gate veto" if k == "accepted" else escape(k) for k in failures)
        if not reason and any("error" in ev.get("details", {}) for ev in probes):
            reason = "measurement error"
        rows.append(f'<tr><td>{int(row["step"])}</td><td>{passed}/{len(probes)}</td>'
                    f'<td>{_num(raw)}</td><td>{escape(row["decision"]["status"])}'
                    f'{" · " + reason if reason else ""}</td>'
                    f'<td>{_num(best)}</td><td>{_num(row["best_speedup"])}×</td></tr>')
    reload = '<meta http-equiv="refresh" content="10">' if live and data["status"] == "running" else ""
    return f"""{_MARK}
<html lang="en"><meta charset="utf-8">{reload}<title>PostTrain-RSI · Recipe</title>
<style>body{{margin:44px auto;max-width:960px;font:16px/1.65 system-ui;color:#17364c}}
h1{{font-size:28px}}h2{{font-size:18px}}header{{color:#176b61;font-weight:650}}
section{{display:flex;justify-content:space-between;background:#e8f6f1;padding:18px}}
table,svg{{width:100%;border-collapse:collapse}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #d3e2e5}}
th{{background:#edf4ff}}text{{fill:#31586a;font:14px system-ui}}</style>
<header>POSTTRAIN-RSI　 /　 {escape(data["status"])}　 ·　 {escape(data["current_phase"])}</header>
<h1>{escape(metric["name"])}　{escape(metric["unit"])}　·　{escape(metric["direction"])}</h1>
<section><b>Baseline　{_num(data["baseline_value"])}</b><b>Verified best　{_num(data["best_value"])}</b>
<span>Rounds　{int(data["current_step"])}/{int(data["max_steps"])}</span></section>
<h2>Verified best by round</h2>{_chart(series)}
<table><thead><tr><th>Round</th><th>Probes passed</th><th>Full trial</th><th>Decision</th>
<th>Verified best</th><th>Best vs baseline</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<p>Ratios above 1 indicate improvement. Only verified changes update the best value.</p></html>"""


def refresh(run):
    path = run / "report.html"
    tmp = None
    try:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            return
        if path.exists():
            with path.open("rb") as fp:
                if fp.read(len(_MARK)) != _MARK.encode():
                    return
        with tempfile.NamedTemporaryFile("w", dir=run, delete=False, encoding="utf-8") as fp:
            tmp = Path(fp.name)
            fp.write(render(run, live=True))
        tmp.replace(path)
    except Exception as exc:
        print(f"Recipe report unavailable ({type(exc).__name__})", file=sys.stderr)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def export(run, out):
    body = render(run)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".html":
        with out.open("x", encoding="utf-8") as fp:
            fp.write(body)
        return {"report": str(out)}
    if out.suffix.lower() != ".zip":
        raise ValueError("use .html or .zip")
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("report.html", body)
        archive.writestr("status.json", json.dumps(status(run), ensure_ascii=False))
    return {"archive": str(out)}
