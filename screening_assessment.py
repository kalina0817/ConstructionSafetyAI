"""Worker-level PPE assessment grounded in scene objects and visual evidence."""

import json
from collections import Counter, defaultdict

from ppe_safety_rules import RECOMMENDATION_RULES

PPE_ITEMS = {
    "helmet": ({"helmet", "safety helmet"}, "no_helmet"),
    "high_visibility_vest": ({"vest", "safety vest"}, "no_vest"),
    "gloves": ({"gloves"}, "no_gloves"),
    "boots": ({"boots"}, "no_boots"),
    "eye_protection": ({"goggles", "safety glass"}, "no_goggle"),
}

ITEM_LABELS = {
    "helmet": "hard hat", "high_visibility_vest": "safety vest",
    "gloves": "gloves", "boots": "boots", "eye_protection": "eye protection",
}
BODY_AREAS = {
    "helmet": "head", "high_visibility_vest": "torso", "gloves": "hands",
    "boots": "feet", "eye_protection": "eyes",
}


def validate_visual_gear(item, status, reason):
    """Validate the observation independently from the detector decision."""
    detail = reason.casefold()
    if status == "unassessable":
        return status, "visibility_unclear"
    if any(word in detail for word in ("obscured", "occluded", "hidden", "outside", "cut off", "too blurry", "pixelated")):
        return "unassessable", "visibility_unclear"
    if status == "present" and item == "helmet" and not any(
        word in detail for word in ("hard hat", "helmet", "rigid", "shell", "chin strap")
    ):
        return "unassessable", "gear_detail_missing"
    if status == "present" and item == "high_visibility_vest":
        vest = "vest" in detail and not any(word in detail for word in (
            "no vest", "not a vest", "only a tank", "no safety vest", "no high-visibility vest",
        ))
        if not vest:
            return "unassessable", "gear_not_identified"
        if not any(word in detail for word in ("reflect", "strip", "neon", "fluorescen", "orange", "lime", "yellow", "panel")):
            return "unassessable", "gear_detail_missing"
    if status == "potentially_missing":
        features = {
            "helmet": ("hair", "scalp", "cloth cap", "soft cap", "fabric", "brimmed cap", "baseball cap"),
            "high_visibility_vest": ("shirt", "tank top", "bare torso", "bare chest"),
            "gloves": ("bare fingers", "bare hands", "bare knuckles", "exposed fingertips", "skin", "fingernails"),
            "boots": ("bare feet", "bare toes", "sneaker", "sandals", "trainers"),
            "eye_protection": ("uncovered eyes", "bare eyes", "exposed eyes", "visible eyes without"),
        }
        if not any(feature in detail for feature in features[item]):
            return "unassessable", "absence_not_shown"
    return status, "usable"


def ambiguous_worker_box(graph, worker):
    """Flag tiny worker candidates whose visible pixels are shared with another candidate."""
    node = next(n for n in graph["nodes"] if n["object_id"] == worker)
    x1, y1, x2, y2 = node["box_xyxy"]
    width, height = x2 - x1, y2 - y1
    if width >= 48 or height >= 80:
        return False
    for other in graph["nodes"]:
        if other["object_category"] != "person" or other["object_id"] == worker:
            continue
        a, b, c, d = other["box_xyxy"]
        shared = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
        if shared >= width * height * 0.4:
            return True
    return False


def subject_labels(graph):
    labels = {}
    for category, prefix in (("person", "Worker"), ("machinery", "Machine")):
        subjects = sorted(
            (n for n in graph.get("nodes", []) if n["object_category"] == category),
            key=lambda n: (*n["box_xyxy"][:2], n["object_id"]),
        )
        for index, node in enumerate(subjects, 1):
            labels[node["object_id"]] = f"{prefix} {index}"
    return labels


def identity_checks(graph, observations, subjects):
    """Resolve identities once, before expanding one machine into multiple pairs."""
    nodes = {n["object_id"]: n for n in graph["nodes"]}
    machines = [n for n in nodes.values() if n["object_category"] == "machinery"]
    corroborated_workers = {edge["target_id"] for edge in graph["relationships"]
                            if edge["predicate"] == "inside_person_bbox"}
    checks = {}
    for machine in machines:
        key = machine["object_id"]
        related = [observations.get(edge["relationship_id"], {}) for edge in graph["relationships"]
                   if edge["predicate"] == "near_machinery_in_image" and edge["target_id"] == key]
        identities = {row.get("machine_identity") for row in related}
        present = bool(identities & {"construction_vehicle", "powered_work_machine"})
        rejected = bool(identities & {"no_machine_visible", "ordinary_surface_or_hand_tool"})
        confidence = machine.get("confidence")
        if present and rejected:
            checks[key] = "machine_identity_conflict"
        elif rejected:
            checks[key] = "visual_check_did_not_find_machine"
        elif present or confidence is None or confidence >= 0.50:
            checks[key] = "identified"
        else:
            checks[key] = "unconfirmed_machine_detection"
    for worker in (n for n in nodes.values() if n["object_category"] == "person"):
        key = worker["object_id"]
        checks[key] = "identified"
        if subjects.get(key) == "not_person" or ambiguous_worker_box(graph, key):
            checks[key] = "uncertain_worker_identity"
            continue
        if key in corroborated_workers:
            continue
        x1, y1, x2, y2 = worker["box_xyxy"]
        for machine in machines:
            a, b, c, d = machine["box_xyxy"]
            if (checks[machine["object_id"]] == "identified"
                    and a <= x1 and y1 >= b and x2 <= c and y2 <= d
                    and y1 < b + (d - b) / 2):
                checks[key] = "worker_box_may_be_part_of_machine"
                break
    return checks


def screen_scene(graph, visual=None):
    """Apply shared screening rules and add independently usable visual checks."""
    from reasoning_engine import evaluate_safety_rules

    nodes = {node["object_id"]: node for node in graph["nodes"]}
    labels = subject_labels(graph)
    rules_ppe = assess_worker_ppe(graph)
    safety = evaluate_safety_rules(graph, worker_ppe=rules_ppe)
    findings = safety["findings"]
    visual = visual or {}
    observations = {(row["worker"], row["item"]): row for row in visual.get("worker_ppe", [])}
    workers = [key for key, label in labels.items() if label.startswith("Worker ")]
    machines = [key for key in labels if key not in workers]
    machine_types = Counter(nodes[machine]["class_name"] for machine in machines)
    near = {(edge["source_id"], edge["target_id"]): edge for edge in graph["relationships"]
            if edge["predicate"] == "near_machinery_in_image"}
    rule_findings = {}
    evidence_items = {obj: row["item"] for row in rules_ppe for obj in row["evidence_object_ids"]}
    for finding in findings:
        if finding["finding_category"] == "potential_missing_ppe":
            worker, detection, *_ = finding["source_object_ids"]
            rule_findings[worker, evidence_items[detection]] = finding
        else:
            worker, machine = finding["source_object_ids"]
            name = nodes[machine]["class_name"].lower().replace("_", " ").replace("-", " ")
            if machine_types[nodes[machine]["class_name"]] > 1:
                name += f" ({labels[machine]})"
            finding["observation"] = f"Danger area alert: {labels[worker]} appears close to the {name}."
    findings[:] = [f for f in findings if f["finding_category"] != "potential_missing_ppe"]
    subjects = {row["worker"]: row["subject"] for row in visual.get("worker_context", [])}
    machinery_observations = visual.get("machinery_assessments", {})
    identities = identity_checks(graph, machinery_observations, subjects)
    findings[:] = [
        f for f in findings if all(identities.get(key) == "identified" for key in f["source_object_ids"][:2])
    ]
    diagnostics = visual.get("ppe_diagnostics", {})

    for row in rules_ppe:
        worker, item = row["worker"], row["item"]
        name, gear = labels[worker], ITEM_LABELS[item]
        detected = row["status"]
        candidate = observations.get((worker, item))
        observed = candidate["status"] if candidate else None
        diagnosis = diagnostics.get(worker, {}).get(item, {})
        row.update(rule_status=detected, visual_observation=candidate, visual_diagnostic=diagnosis)
        status, source = detected, "detector" if detected != "unassessable" else "unclear"
        why = "the photo and detections give too little evidence"
        basis = "The detector linked this check to the worker." if source == "detector" else ""
        if identities[worker] != "identified":
            status, source = "unassessable", "worker_identity_unclear"
            why = ("this small box overlaps another worker box" if ambiguous_worker_box(graph, worker)
                   else "the box may show part of a machine" if identities[worker] == "worker_box_may_be_part_of_machine"
                   else "the visual check did not identify a worker in this box")
        elif candidate and candidate.get("issue") == "gear_not_identified" and detected == "present":
            status, source = "unassessable", "conflicting_evidence"
            why = "the detector marked a vest but the visual check described other clothing"
        elif observed in ("present", "potentially_missing"):
            if detected != "unassessable" and detected != observed:
                status, source = "unassessable", "conflicting_evidence"
                why = "the detector and the visual check disagree"
            else:
                status, source = observed, "visible"
                basis = candidate["visual_basis"]
        elif status == "unassessable":
            if row["shared_object_ids"] or row["evidence_object_ids"]:
                why = "the detections disagree or overlap more than one worker"
            issue = candidate.get("issue") if candidate else diagnosis.get("issue")
            if issue == "gear_not_identified":
                why = "the visible clothing was not identified as a safety vest"
            elif issue in ("absence_not_shown", "gear_detail_missing"):
                why = f"the visual check gave too little detail about their {BODY_AREAS[item]}"
            elif issue == "missing_response":
                why = "the visual check skipped this item"
            elif issue in ("invalid_response", "view_failed", "not_attempted"):
                why = "the visual check did not return a usable result"
            elif issue == "bad_crop" or issue == "outside_crop":
                why = f"their {BODY_AREAS[item]} could not be inspected in the worker crop"
            elif issue == "outside_photo":
                why = f"their {BODY_AREAS[item]} {'is' if item in ('helmet', 'high_visibility_vest') else 'are'} outside the photo"
            elif issue == "too_small":
                why = f"their {BODY_AREAS[item]} are too small to make out in this photo" if item != "helmet" else "their head is too small to make out in this photo"
            elif issue == "worker_identity_unclear":
                why = "the visual check could not identify the worker in this crop"
            elif candidate and issue in ("obscured", "visibility_unclear", "unclear"):
                if candidate.get("visibility") == "obscured" or "obscur" in candidate["visual_basis"].casefold():
                    why = f"the visual check reported difficulty seeing their {BODY_AREAS[item]}"
                else:
                    why = f"the visual check could not make out their {BODY_AREAS[item]}"

        article = "a " if item in ("helmet", "high_visibility_vest") else ""
        if status == "potentially_missing":
            wording = (f"{name} is not wearing {article}{gear}." if source == "visible"
                       else f"{name} may be missing {article}{gear}.")
        elif status == "present":
            wording = f"{name} appears to be wearing {article}{gear}."
        else:
            wording = f"{name}’s {gear} can’t be checked because {why}."
        row.update(status=status, decision_source=source, decision_text=wording,
                   visual_basis_or_uncertainty=basis if status != "unassessable" else why)
        rule = RECOMMENDATION_RULES[PPE_ITEMS[item][1]]
        row["preventive_recommendation"] = rule["recommendation"] if status == "potentially_missing" else ""
        if status == "potentially_missing":
            finding = dict(rule_findings.get((worker, item), {}))
            finding.update(
                finding_category="potential_missing_ppe", item=item,
                rule_id=finding.get("rule_id", "VISIBLE_PPE_ABSENCE"),
                status="potential", alert_generated_automatically=True, review_required=False,
                source_object_ids=[worker, *row["evidence_object_ids"]], observation=wording,
                decision_source=source, recommendation=rule["recommendation"], limitation=rule["limitation"],
                evidence={**finding.get("evidence", {}), "worker_box_xyxy": row["worker_box_xyxy"], "basis": basis},
            )
            findings.append(finding)
    for index, finding in enumerate(findings):
        finding["finding_id"] = f"finding_{index:04d}"

    pairs = []
    for worker in workers:
        for machine in machines:
            edge = near.get((worker, machine))
            relationship_id = edge["relationship_id"] if edge else None
            pair_id = relationship_id or f"{worker}__{machine}"
            pairs.append({
                "worker": worker, "machine": machine, "relationship_id": relationship_id,
                "pair_id": pair_id, "proximity_candidate": edge is not None,
                "photo_proximity_alert": edge is not None and identities[worker] == identities[machine] == "identified",
                "worker_identity": identities[worker], "machine_identity": identities[machine],
                "visual_observation": visual.get("machinery_assessments", {}).get(pair_id),
            })
    safety["summary"].update(
        total_potential_alerts=len(findings),
        potential_missing_ppe=sum(f["finding_category"] == "potential_missing_ppe" for f in findings),
        potential_worker_machinery_interaction=sum(
            f["finding_category"] == "potential_worker_machinery_interaction" for f in findings
        ),
        verification_optional=len(findings),
    )
    outcome = "POTENTIAL" if findings else "NO_SUPPORTED"
    if not findings and (not workers or any(row["status"] == "unassessable" for row in rules_ppe)):
        outcome = "INSUFFICIENT"
    return {
        "subject_labels": labels, "worker_ppe": rules_ppe, "identity_checks": identities,
        "worker_machinery_assessments": pairs, "safety_assessment": safety,
        "screening_outcome": {"outcome": outcome, "finding_count": len(findings)},
    }


def assess_worker_ppe(graph, visual_rows=None):
    nodes = {node["object_id"]: node for node in graph["nodes"]}
    owners = defaultdict(set)
    for relationship in graph["relationships"]:
        if relationship["predicate"] == "inside_person_bbox":
            owners[relationship["source_id"]].add(relationship["target_id"])

    visual = defaultdict(list)
    if isinstance(visual_rows, list):
        for row in visual_rows:
            if isinstance(row, dict) and isinstance(row.get("worker"), str) and isinstance(row.get("item"), str):
                visual[row["worker"], row["item"]].append(row)

    assessments = []
    for worker in nodes.values():
        if worker["object_category"] != "person":
            continue
        worker_id = worker["object_id"]
        for item, (positive_classes, negative_class) in PPE_ITEMS.items():
            labels = positive_classes | {negative_class.replace("_", " ")}
            evidence = [
                nodes[object_id] for object_id, candidates in owners.items()
                if worker_id in candidates
                and nodes[object_id]["class_name"].strip().lower().replace("_", " ") in labels
            ]
            shared_ids = [node["object_id"] for node in evidence if len(owners[node["object_id"]]) > 1]
            evidence = [node for node in evidence if len(owners[node["object_id"]]) == 1]
            predictions = {
                "potentially_missing" if node["class_name"].strip().lower().startswith("no") else "present"
                for node in evidence
            }
            ambiguous = len(predictions) > 1 or (bool(shared_ids) and not evidence)
            status = "unassessable"
            basis = "No worker-linked detection establishes the item's visibility or status."
            if ambiguous:
                basis = "PPE detections conflict or overlap more than one worker."
            elif visual_rows is None and predictions:
                status = predictions.pop()
                basis = "A detector prediction is inside this worker's box. Wear and visibility are uncertain."
            elif visual_rows is not None:
                candidates = visual[worker_id, item]
                basis = "The selected model did not supply a usable visual assessment for this worker and item."
                if len(candidates) == 1:
                    candidate = candidates[0]
                    visual_basis = candidate.get("visual_basis")
                    if isinstance(visual_basis, str) and visual_basis.strip():
                        basis = visual_basis.strip()
                        claimed = candidate.get("status")
                        if claimed in ("present", "potentially_missing"):
                            if not predictions:
                                basis = "No worker-linked PPE detection corroborates the visual claim. Model observation: " + basis
                            elif claimed not in predictions:
                                basis = "Visual reasoning conflicts with the worker-linked detector prediction. " + basis
                            else:
                                status = claimed
            recommendation = ""
            if status == "potentially_missing":
                recommendation = RECOMMENDATION_RULES[negative_class]["recommendation"]
            elif status == "unassessable":
                recommendation = "Verify this item from a clearer view or on site."
            assessments.append({
                "worker": worker_id,
                "worker_box_xyxy": worker["box_xyxy"],
                "shared_object_ids": shared_ids,
                "item": item,
                "status": status,
                "evidence_object_ids": [node["object_id"] for node in evidence],
                "visual_basis_or_uncertainty": basis,
                "preventive_recommendation": recommendation,
            })
    return assessments


def visual_safety_assessment(graph, assessment):
    """Convert only the selected visual model's grounded observations into alerts."""
    from reasoning_engine import MACHINERY_LIMITATION, MACHINERY_RECOMMENDATION

    analysis = assessment.get("visual_reasoning", {})
    findings = []

    def add_finding(category, object_ids, observation, evidence, recommendation, limitation):
        findings.append({
            "finding_id": f"finding_{len(findings):04d}",
            "finding_category": category,
            "status": "potential",
            "alert_generated_automatically": True,
            "source_object_ids": object_ids,
            "observation": observation,
            "evidence": evidence,
            "recommendation": recommendation,
            "limitation": limitation,
            "uncertainty_reasons": [limitation],
        })

    for row in assessment["worker_ppe"]:
        if row["status"] == "potentially_missing":
            add_finding(
                "potential_missing_ppe",
                [row["worker"], *row["evidence_object_ids"]],
                f"Visual reasoning flagged possible missing {row['item'].replace('_', ' ')}.",
                {"worker_box_xyxy": row["worker_box_xyxy"], "visual_basis": row["visual_basis_or_uncertainty"]},
                row["preventive_recommendation"],
                RECOMMENDATION_RULES[PPE_ITEMS[row["item"]][1]]["limitation"],
            )

    machinery = analysis.get("machinery_assessments", {})
    pairs = []
    for edge in graph["relationships"]:
        if edge["predicate"] != "near_machinery_in_image":
            continue
        judgment = machinery.get(edge["relationship_id"])
        if judgment is None:
            continue
        pairs.append({"worker": edge["source_id"], "machine": edge["target_id"],
                      "relationship_id": edge["relationship_id"], **judgment})
        if judgment["decision"] == "supported":
            add_finding(
                "potential_worker_machinery_interaction",
                [edge["source_id"], edge["target_id"]],
                "Visual reasoning flagged a potential worker–machinery interaction.",
                {"relationship": edge, "visual_evidence": judgment["visual_evidence"]},
                MACHINERY_RECOMMENDATION,
                judgment["limitation"] + " " + MACHINERY_LIMITATION,
            )

    paired_workers = {pair["worker"] for pair in pairs}
    unlinked_workers = [
        row["worker"] for row in analysis.get("worker_context", [])
        if row["subject"] == "person" and row["worker"] not in paired_workers
        and row["position"] not in ("no_identifiable_equipment", "unclear")
    ]
    outcome = "INSUFFICIENT"
    explanation = "The selected model did not provide enough object-linked evidence for a safety alert."
    if findings:
        outcome = "POTENTIAL"
        explanation = f"The selected model generated {len(findings)} potential safety alert(s)."

    elif (assessment["reasoning_status"] == "COMPLETED" and assessment["worker_ppe"]
          and all(row["status"] == "present" for row in assessment["worker_ppe"])
          and not unlinked_workers and all(pair["decision"] == "not_supported" for pair in pairs)):
        outcome = "NO_SUPPORTED"
        explanation = "All five PPE items were assessed for each detected worker. No assessed pair supported an interaction alert."
    return {
        "worker_machinery_assessments": pairs,
        "machinery_coverage": {
            "candidate_pairs": sum(edge["predicate"] == "near_machinery_in_image"
                                   for edge in graph["relationships"]),
            "assessed_pairs": len(pairs),
            "workers_with_equipment_observed_without_candidate_pair": unlinked_workers,
            "limitation": "Machinery outside the detector's candidate pairs has no object-linked interaction assessment.",
        },
        "safety_assessment": {"findings": findings, "status": assessment["reasoning_status"]},
        "screening_outcome": {
            "outcome": outcome,
            "explanation": explanation,
            "finding_count": len(findings),
        },
    }


SCREENING_SYSTEM_PROMPT = (
    "Screen one construction photo for potential PPE and worker-machinery concerns. "
    "Use only visible evidence. Detector boxes are approximate and proximity is in pixels. "
    "Return compact JSON matching the user's structure. Use one short phrase for each observation and limitation."
)


MACHINERY_RELATIONS = ("in_same_scene_as", "on_machine", "handling_machine_or_load", "beside_machine",
                       "other_visible_relation", "no_visible_relation", "unclear")


def parse_visual_screening_output(response):
    result = json.loads(response)
    if not isinstance(result, dict):
        raise ValueError("The screening model must return a JSON object.")
    ppe = result.get("ppe")
    machinery = result.get("machinery")
    if not isinstance(ppe, dict) or not isinstance(machinery, dict):
        raise ValueError("The screening model response must contain PPE and machinery objects.")

    statuses = {"p": "present", "m": "potentially_missing", "u": "unassessable"}
    rows = []
    for worker, entries in ppe.items():
        if not isinstance(entries, list) or len(entries) != len(PPE_ITEMS):
            continue
        for item, entry in zip(PPE_ITEMS, entries):
            if (
                isinstance(entry, list) and len(entry) == 2
                and isinstance(entry[0], str) and entry[0] in statuses
                and isinstance(entry[1], str) and entry[1].strip()
            ):
                rows.append({
                    "worker": worker,
                    "item": item,
                    "status": statuses[entry[0]],
                    "visual_basis": entry[1].strip(),
                })
    for pair, judgment in machinery.items():
        if not isinstance(judgment, dict) or judgment.get("visible_relation") not in MACHINERY_RELATIONS or judgment.get("decision") not in (
            "supported", "not_supported", "unassessable"
        ) or any(not isinstance(judgment.get(k), str) or not judgment[k].strip()
                 for k in ("visual_evidence", "limitation")):
            raise ValueError(f"Invalid evidence or decision for machinery pair {pair}.")
        if (judgment["decision"] == "supported"
                and judgment["visible_relation"] in ("in_same_scene_as", "no_visible_relation", "unclear")):
            judgment["decision"] = "unassessable"
            judgment["limitation"] = "The reported relationship does not establish hazardous exposure. " + judgment["limitation"]

    return {"worker_ppe": rows, "machinery_assessments": machinery}
