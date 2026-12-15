"""Optional photo-based screening for an exposed elevated worker or excavation edge."""
import json

from vision_language_reasoning import call_model, encode_image

RULE_TEXT = {
    "2": "Fall concern: A worker appears to be on an exposed elevated surface without a visible harness.",
    "3": "Edge concern: An excavation edge appears to have no visible barrier or warning.",
}
PROMPT = """Inspect the photo only. Return JSON with one entry for each of rules 2 and 3.
Each entry is an object with status (alert, clear, or unclear), region ([left, top, right, bottom]
as fractions of photo width and height), worker_region (same format, needed for rule 2),
surface (e.g. scaffold deck or excavation lip), evidence (visible details only), and protection
(no_visible_harness for rule 2, no_visible_edge_barrier for rule 3, or uncertain).
For an alert set target_visible to true only if the worker's harness area (rule 2)
or the accessible excavation edge (rule 3) can actually be inspected.
Rule 2 requires a visible worker supported by an elevated surface next to an exposed edge,
with enough of their body visible to see whether a harness is worn. Localize the surface and
worker. Rule 3 requires a visible edge of an excavation or opening with a steep side and an
accessible standing area, with enough of the edge visible to check for barriers or warnings.
For clear use no alert when the relevant concern is visibly absent. Use unclear when the
photo cannot establish the relationship, visibility, or protection. Never estimate real
height, depth, or compliance. Do not report a missing harness from failure to see the body.
The root JSON keys must be exactly "2" and "3".
"""
REGION_SCHEMA = {"type": ["array", "null"], "items": {"type": "number", "minimum": 0, "maximum": 1},
                 "minItems": 4, "maxItems": 4}
FIELDS = {
    "status": {"enum": ["alert", "clear", "unclear"]},
    "region": REGION_SCHEMA,
    "worker_region": REGION_SCHEMA,
    "surface": {"type": "string"},
    "evidence": {"type": "string"},
    "target_visible": {"type": "boolean"},
    "protection": {"enum": ["no_visible_harness", "no_visible_edge_barrier", "uncertain"]},
}
FALL_FORMAT = {"type": "object", "required": ["2", "3"], "additionalProperties": False,
               "properties": {rule: {"type": "object", "properties": FIELDS, "required": list(FIELDS),
                                      "additionalProperties": False} for rule in RULE_TEXT}}


def valid_region(value):
    return (isinstance(value, list) and len(value) == 4
            and all(type(n) in (float, int) and 0 <= n <= 1 for n in value)
            and value[0] < value[2] and value[1] < value[3])


def adjacent(first, second):
    horizontal = max(0, first[0] - second[2], second[0] - first[2])
    vertical = max(0, first[1] - second[3], second[1] - first[3])
    return horizontal ** 2 + vertical ** 2 <= 0.08 ** 2


def assess_fall_response(raw):
    parsed = json.loads(raw)
    findings, states = [], {}
    for key, message in RULE_TEXT.items():
        row = parsed.get(key) if isinstance(parsed, dict) else None
        if not isinstance(row, dict):
            states[key] = "unclear"
            continue
        state = row.get("status")
        if state != "alert":
            states[key] = "clear" if state == "clear" else "unclear"
            continue
        evidence, surface = row.get("evidence"), row.get("surface")
        expected = "no_visible_harness" if key == "2" else "no_visible_edge_barrier"
        if not (valid_region(row.get("region")) and isinstance(evidence, str) and evidence.strip()
                and isinstance(surface, str) and surface.strip() and row.get("protection") == expected
                and row.get("target_visible") is True
                and (key != "2" or (valid_region(row.get("worker_region"))
                                    and adjacent(row["region"], row["worker_region"])))):
            states[key] = "unclear"
            continue
        states[key] = "alert"
        findings.append({"rule": key, "observation": message, "surface": surface.strip(),
                         "evidence": evidence.strip(), "region": row["region"],
                         "worker_region": row.get("worker_region") if key == "2" else None})
    return {"states": states, "findings": findings, "parsed": parsed}


def check_fall_edges(photo, model):
    record = {"status": "ERROR", "model_id": model, "raw_response": None, "findings": [],
              "states": {"2": "unclear", "3": "unclear"}}
    try:
        raw, metadata = call_model(
            model, encode_image(photo), PROMPT, screening=True, response_format=FALL_FORMAT,
            system_prompt="Describe only the visible fall and edge evidence. Return the requested JSON.",
        )
        record.update(raw_response=raw, metadata=metadata)
        record.update(assess_fall_response(raw), status="COMPLETED")
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
    return record
