"""Replace legacy inference files after verifying the GraphML round trip."""

import argparse
import json
from pathlib import Path

from inference_graph import DETECTIONS, SCREENING, VISUAL_REASONING, read_report, save_graph


def replace_legacy_report(source):
    target = source.with_suffix(".graphml")
    report = json.loads(source.read_text(encoding="utf-8-sig"))
    if not target.exists():
        save_graph(target, report)
    restored = read_report(target)
    if json.dumps(restored, sort_keys=True) != json.dumps(report, sort_keys=True):
        raise ValueError("Graph data differs from the original report")
    source.unlink()


def migrate_visual_reasoning(root):
    """Export archived visual reasoning records as standalone graphs."""
    root = root.resolve()
    converted = exported = 0
    for source in root.rglob("visual_reasoning.json"):
        if not source.resolve().is_relative_to(root):
            raise ValueError(f"Visual reasoning path is outside the report directory: {source}")
        if not source.with_suffix(".graphml").resolve().is_relative_to(root):
            raise ValueError(f"GraphML path is outside the report directory: {source}")
        replace_legacy_report(source)
        converted += 1
    for final in root.rglob(SCREENING):
        target = final.with_name(VISUAL_REASONING)
        if target.is_file() or b">visual_reasoning</data>" not in final.read_bytes():
            continue
        if not target.resolve().is_relative_to(root):
            raise ValueError(f"GraphML path is outside the report directory: {target}")
        visual = read_report(final).get("visual_reasoning")
        if isinstance(visual, dict):
            save_graph(target, visual)
            if read_report(target) != visual:
                raise ValueError(f"Visual reasoning graph differs from its source: {target}")
            exported += 1
    return converted, exported


def migrate(root):
    root = root.resolve()
    names = [Path(name).with_suffix(".json").name for name in (DETECTIONS, SCREENING)]
    sources = sorted(path for name in names for path in root.rglob(name))
    converted = failed = 0
    for source in sources:
        target = source.with_suffix(".graphml")
        try:
            if not source.resolve().is_relative_to(root) or not target.resolve().is_relative_to(root):
                raise ValueError("Report path points outside the migration directory")
            replace_legacy_report(source)
        except (OSError, ValueError, TypeError, KeyError) as error:
            failed += 1
            print(f"{source}: {error}", flush=True)
            continue
        converted += 1
        if converted % 500 == 0:
            print(f"Converted {converted:,} of {len(sources):,} reports.", flush=True)
    print(f"Converted {converted:,} reports. {failed:,} could not be converted.", flush=True)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent / "reports")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"Report directory does not exist: {args.root}")
    raise SystemExit(bool(migrate(args.root)))
