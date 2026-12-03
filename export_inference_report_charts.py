"""Generate browser charts next to saved inference graphs."""

import argparse
from pathlib import Path

from inference_graph import DETECTIONS, SCREENING, read_report
from screening_report_graph import graph_report_html, has_reasoning_result


def export_charts(root):
    count = 0
    for name in (SCREENING, DETECTIONS):
        for source in root.rglob(name):
            report = read_report(source)
            if not has_reasoning_result(report):
                continue
            target = source.with_suffix(".html")
            html = graph_report_html(report)
            staged = target.with_suffix(".html.tmp")
            staged.write_text(html, encoding="utf-8")
            staged.replace(target)
            # Older standalone detector reports used this filename in the app.
            legacy = target.with_name("screening_report.html")
            if name == DETECTIONS and legacy.is_file() and not source.with_name(SCREENING).is_file():
                legacy.write_text(html, encoding="utf-8")
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="+", type=Path)
    for root in parser.parse_args().root:
        print(f"{root}: {export_charts(root):,} browser reports updated", flush=True)
