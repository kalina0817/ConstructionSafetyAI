"""Lossless GraphML storage for inference and screening reports."""

import json
import re
from base64 import b64decode, b64encode
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET


NAMESPACE = "http://graphml.graphdrawing.org/xmlns"
FIELD_TYPES = {dict: "object", list: "list", tuple: "list", str: "string", bool: "boolean",
               int: "integer", float: "number", type(None): "null"}
CONVERTERS = {"string": str, "boolean": lambda value: value == "true",
              "integer": int, "number": float, "null": lambda _: None}
DETECTIONS = "detections.graphml"
SCREENING = "screening_report.graphml"
VISUAL_REASONING = "visual_reasoning.graphml"
UNSAFE_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0d\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
ENCODED = "~base64:"


def xml_text(value):
    if value.startswith(ENCODED) or UNSAFE_XML.search(value):
        return ENCODED + b64encode(value.encode("utf-8", "surrogatepass")).decode("ascii")
    return value


def plain_text(value):
    if value.startswith(ENCODED):
        return b64decode(value[len(ENCODED):]).decode("utf-8", "surrogatepass")
    return value


def graphml_bytes(report):
    document = ET.Element("graphml", xmlns=NAMESPACE)
    for key, target in (("type", "node"), ("value", "node"), ("label", "node"),
                        ("field", "edge"), ("relation", "edge")):
        ET.SubElement(document, "key", id=key, attrib={
            "for": target, "attr.name": key, "attr.type": "string",
        })
    graph = ET.SubElement(document, "graph", id="report", edgedefault="directed")
    nodes = {}

    def edge(source, target, relation, field=None):
        link = ET.SubElement(graph, "edge", source=source, target=target)
        ET.SubElement(link, "data", key="relation").text = xml_text(relation)
        if field is not None:
            ET.SubElement(link, "data", key="field").text = xml_text(str(field))

    def visit(value, path=()):
        node_id = f"n{len(nodes)}"
        nodes[path] = node_id
        node = ET.SubElement(graph, "node", id=node_id)
        ET.SubElement(node, "data", key="type").text = FIELD_TYPES[type(value)]
        if isinstance(value, (dict, list, tuple)):
            if isinstance(value, dict):
                label = value.get("observation") or value.get("class_name")
                if isinstance(label, str):
                    ET.SubElement(node, "data", key="label").text = xml_text(label)
            children = value.items() if isinstance(value, dict) else enumerate(value)
            for field, child in children:
                child_id = visit(child, (*path, field))
                edge(node_id, child_id, "contains", field)
        elif value is not None:
            ET.SubElement(node, "data", key="value").text = (
                str(value).lower() if isinstance(value, bool) else xml_text(str(value))
            )
        return node_id

    visit(report)
    scene = report.get("scene_graph") or {}
    objects = {node["object_id"]: nodes[("scene_graph", "nodes", index)]
               for index, node in enumerate(scene.get("nodes") or [])}
    for relationship in scene.get("relationships") or []:
        source, target = objects.get(relationship.get("source_id")), objects.get(relationship.get("target_id"))
        if source and target:
            edge(source, target, relationship.get("predicate") or "related_to")
    assessment = report.get("safety_assessment") or {}
    for index, finding in enumerate(assessment.get("findings") or []):
        finding_node = nodes[("safety_assessment", "findings", index)]
        for object_id in dict.fromkeys(finding.get("source_object_ids") or []):
            if object_id in objects:
                edge(finding_node, objects[object_id], "supported_by")
    return ET.tostring(document, encoding="utf-8", xml_declaration=True)


def read_report(path):
    path = Path(path)
    if path.suffix == ".json":
        graph = path.with_suffix(".graphml")
        if not graph.is_file():
            return json.loads(path.read_text(encoding="utf-8-sig"))
        path = graph
    elif not path.is_file():
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))

    try:
        graph = ET.parse(path).getroot().find(f"{{{NAMESPACE}}}graph")
        values = {}
        children = {}
        for node in graph.findall(f"{{{NAMESPACE}}}node"):
            values[node.attrib["id"]] = {item.attrib["key"]: plain_text(item.text or "") for item in node}
        for edge in graph.findall(f"{{{NAMESPACE}}}edge"):
            fields = {item.attrib["key"]: plain_text(item.text or "") for item in edge}
            if fields["relation"] == "contains" and "field" in fields:
                children.setdefault(edge.attrib["source"], []).append((fields["field"], edge.attrib["target"]))

        def restore(node_id):
            node = values[node_id]
            kind = node["type"]
            entries = children.get(node_id, ())
            if kind == "object":
                return {field: restore(child) for field, child in entries}
            if kind == "list":
                return [restore(child) for _, child in sorted(entries, key=lambda entry: int(entry[0]))]
            return CONVERTERS[kind](node.get("value", ""))

        return restore("n0")
    except (ET.ParseError, AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid inference graph: {path}") from error


def report_path(folder, name):
    path = folder / name
    graph = path.with_suffix(".graphml")
    return graph if graph.is_file() else path.with_suffix(".json")


def report_paths(root, name, *, recursive=True):
    glob = root.rglob if recursive else root.glob
    graphs = set(glob(str(Path(name).with_suffix(".graphml"))))
    legacy = {path for path in glob(str(Path(name).with_suffix(".json")))
              if path.with_suffix(".graphml") not in graphs}
    return sorted(graphs | legacy)


def save_graph(path, report):
    data = graphml_bytes(report)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
