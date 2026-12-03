"""Chart and export the measured results of a screening run."""

from collections import Counter
from html import escape
from io import BytesIO
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from screening_assessment import ITEM_LABELS


def photo_name(report):
    return report.get("original_photo_name") or Path(
        report.get("input_image") or report.get("image_path") or "Unknown photo"
    ).name


ALERT_LABELS = {
    "potential_missing_ppe": "Protective gear",
    "potential_worker_machinery_interaction": "Worker–machine proximity",
}
GEAR_OUTCOMES = (
    ("present", "Appears present", "#197969"),
    ("potentially_missing", "May be missing", "#b75b26"),
    ("unassessable", "Unclear", "#65758c"),
)


def has_reasoning_result(report):
    assessment = report.get("safety_assessment") or {}
    status = report.get("reasoning_status") or assessment.get("status")
    return ("findings" in assessment and status not in ("AWAITING_REASONING", "RUNNING", "NOT_RUN")
            and not report.get("detection_error"))


def chart_data(report):
    assessment = report.get("safety_assessment")
    findings = (assessment or {}).get("findings") or []
    fall_check = report.get("fall_edge") or {}
    fall_findings = fall_check.get("findings") or []
    descriptions = [finding.get("observation") or "Possible safety concern"
                    for finding in [*findings, *fall_findings]]
    alert_counts = {}
    if report.get("detection_error"):
        descriptions = ["Object detection failed."]
    elif not fall_findings and (not assessment or assessment.get("status") == "AWAITING_REASONING"):
        descriptions = ["No saved safety assessment."]
    else:
        counts = Counter(ALERT_LABELS.get(finding.get("finding_category"), "Other safety alerts")
                         for finding in findings)
        alert_counts = {label: counts[label] for label in dict.fromkeys([*ALERT_LABELS.values(), *counts])}
        if fall_check.get("status") == "COMPLETED" or fall_findings:
            alert_counts["Fall and edge"] = len(fall_findings)
        descriptions = descriptions or ["No alerts recorded."]

    gear = gear_counts(report.get("worker_ppe") or [])
    return alert_counts, gear, descriptions


def gear_counts(ppe):
    counts = Counter((row["item"], row.get("status")) for row in ppe)
    return {
        ITEM_LABELS.get(item, item): [counts[item, status] for status, _, _ in GEAR_OUTCOMES]
        for item in dict.fromkeys(row["item"] for row in ppe)
    }


def render_result_charts(report):
    alerts, gear, descriptions = chart_data(report)
    height = (5.4 if gear else 2.8) + max(0, len(alerts) - 4) * 0.3
    figure = Figure(figsize=(9, height), facecolor="white", layout="constrained")
    alerts_axis, *gear_axes = figure.subplots(2 if gear else 1, 1, squeeze=False).flat
    alerts_axis.set_title("Recorded safety alerts", loc="left", fontweight="bold")
    if alerts:
        bars = alerts_axis.barh(list(alerts), list(alerts.values()), color="#b75b26")
        alerts_axis.bar_label(bars, padding=5)
        alerts_axis.invert_yaxis()
        alerts_axis.set_xlim(0, max(1, max(alerts.values())) * 1.18)
        alerts_axis.set_xlabel("Count")
        alerts_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        alerts_axis.text(0.5, 0.5, descriptions[0], ha="center", va="center",
                         transform=alerts_axis.transAxes)
        alerts_axis.set_axis_off()

    if gear_axes:
        gear_axis = gear_axes[0]
        positions = range(len(gear))
        left = [0] * len(gear)
        for (_, label, color), values in zip(GEAR_OUTCOMES, zip(*gear.values())):
            bars = gear_axis.barh(positions, values, left=left, label=label, color=color)
            gear_axis.bar_label(bars, [str(value) if value else "" for value in values],
                                label_type="center", color="white")
            left = [offset + value for offset, value in zip(left, values)]
        gear_axis.set_title("Protective gear checks", loc="left", fontweight="bold")
        gear_axis.set_yticks(positions, list(gear))
        gear_axis.invert_yaxis()
        gear_axis.set_xlabel("Worker checks")
        gear_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        gear_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=3, frameon=False)

    for axis in figure.axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e0e6ed")

    output = BytesIO()
    FigureCanvasAgg(figure).print_png(output)
    return output.getvalue()


def bar_chart(title, rows, series):
    if not rows:
        return ""
    maximum = max(1, max(sum(values) for values in rows.values()))
    bars = []
    for label, values in rows.items():
        detail = ", ".join(f"{name}: {value}" for (name, _), value in zip(series, values))
        parts = "".join(f'<span style="width:{100 * value / maximum:g}%;background:{color}">{value}</span>'
                        for (_, color), value in zip(series, values) if value)
        bars.append(f'<div class="row" role="img" aria-label="{escape(label)}. {escape(detail)}">'
                    f'<span>{escape(label)}</span><div class="track">{parts or "0"}</div></div>')
    legend = "".join(f'<span style="--color:{color}">{escape(name)}</span>' for name, color in series)
    return f'<section><h2>{escape(title)}</h2>{"".join(bars)}<p class="legend">{legend}</p></section>'


def graph_report_html(report):
    photo = escape(photo_name(report))
    detector = escape(report.get("detection_model") or report.get("model_mode") or "Unknown detector")
    reasoner = escape(report.get("reasoning_model") or "Unknown reasoning method")
    assessment = report.get("safety_assessment") or {}
    status = report.get("reasoning_status") or assessment.get("status")
    if not status:
        status = "ASSESSMENT_RECORDED" if has_reasoning_result(report) else "DETECTION_ONLY"
    status = escape(status.replace("_", " ").capitalize())
    alerts, gear, descriptions = chart_data(report)
    alerts_chart = bar_chart("Recorded safety alerts", {key: [value] for key, value in alerts.items()},
                             [("Count", "#b75b26")])
    gear_chart = bar_chart("Protective gear checks", gear, [(label, color) for _, label, color in GEAR_OUTCOMES])
    results = "".join(f"<li>{escape(description)}</li>" for description in descriptions)
    content = f"{alerts_chart}{gear_chart}<h2>Findings</h2><ul>{results}</ul>"
    return chart_page("Safety report", photo, f"{detector} · {reasoner}", status, content)


def visual_reasoning_html(record):
    analysis = record.get("analysis") or {}
    gear = gear_counts(analysis.get("worker_ppe") or [])
    pairs = analysis.get("machinery_assessments") or {}
    judgments = pairs.values() if isinstance(pairs, dict) else pairs
    counts = Counter(judgment.get("decision") for judgment in judgments if isinstance(judgment, dict))
    gear_chart = bar_chart("Visual protective gear checks", gear,
                           [(label, color) for _, label, color in GEAR_OUTCOMES])
    pairs_chart = bar_chart("Visual worker–machine assessments",
                            {key.replace("_", " ").capitalize(): [value]
                             for key, value in counts.items() if key},
                            [("Assessments", "#65758c")])
    content = gear_chart + pairs_chart or "<p>No chartable visual assessments were recorded for this run.</p>"
    photo = escape(Path(record.get("image_path") or "Unknown photo").name)
    model = escape(record.get("model_label") or record.get("model_name") or "Visual model")
    status = escape((record.get("status") or "Not recorded").replace("_", " ").capitalize())
    return chart_page("Visual reasoning", photo, model, status, content)


def chart_page(title, photo, models, status, content):
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · {photo}</title>
<style>
body {{ max-width: 900px; margin: 2rem auto; padding: 0 1rem; font: 1rem system-ui; color: #172438; }}
section {{ margin-block: 2rem; }}
.row {{ display: grid; grid-template-columns: minmax(8rem, 26%) 1fr; align-items: center; gap: .75rem; margin: .45rem 0; }}
.track {{ display: flex; align-items: center; min-height: 1.75rem; background: #edf3f8; }}
.track span {{ color: white; text-align: center; font-weight: 600; line-height: 1.75rem; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 1rem; }}
.legend span::before {{ content: ""; display: inline-block; background: var(--color); margin-right: .35rem; width: .75rem; height: .75rem; }}
</style>
<h1>{title}</h1>
<p>{photo} · {models}</p>
<p>Reasoning status · {status}</p>
{content}
</html>
"""
