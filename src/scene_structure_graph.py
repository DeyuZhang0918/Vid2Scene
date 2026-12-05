"""Component-level primary relations and independent physical contacts."""

import json
from collections import Counter
from pathlib import Path

from src.room_wall_segments import bind_wall_segment, wall_node_id, wall_segments


SCENE_STRUCTURE_SCHEMA = 2
SUPPORTED_BY = "supported_by"
ATTACHED_TO = "attached_to"
PRIMARY_TYPES = (SUPPORTED_BY, ATTACHED_TO)
SECONDARY_TYPES = ("touching", "leans_against")
EDGE_TYPES = PRIMARY_TYPES + SECONDARY_TYPES
ROOT_ID = "floor"
ROOM_CEILING_ID = "room/ceiling"


def component_id(instance_id, part_name):
    """Return the stable graph id for one named sand3d component."""
    if not str(instance_id).strip() or not str(part_name).strip():
        raise ValueError("A component needs an owning instance and a part name")
    return f"{instance_id}/{part_name}"


def surface_part(surface_id):
    """Map a surface id such as ``seat_cushion/top#0`` to its component name."""
    if not surface_id:
        return None
    value = str(surface_id).rsplit("#", 1)[0]
    return value or None


def _room_node(node_id, part_name):
    return {"id": node_id, "kind": "room_component", "part_name": part_name}


def _support_target(state, instance_id, record, nodes, warnings, legacy):
    """Resolve one object's primary relation, or return an unresolved record."""
    support = record.get("support") or {}
    relationship = support.get("relationship")
    category = str(record.get("category") or "").lower()
    if record.get("kind") == "structure" and category in {"door", "window"}:
        if legacy and category == "door":
            return {
                "target": ROOT_ID, "type": SUPPORTED_BY, "surface_id": "floor/top#0",
                "resolution": "resolved", "placement_method": "structure_wall_constraint",
            }
        if legacy:
            declared = (record.get("structure") or {}).get("wall_id")
            wall_id = declared if declared in wall_segments({}) else None
        else:
            wall_id = bind_wall_segment({**record, "instance_id": instance_id}, state.get("room"))
        if wall_id is not None:
            return {
                "target": wall_node_id(wall_id), "type": ATTACHED_TO,
                "attachment_kind": "embedded_structure", "resolution": "resolved",
                "placement_method": "structure_wall_constraint",
            }
        if not legacy:
            return {"resolution": "unresolved", "reason": "wall_assignment_missing"}
    if relationship in {"supported_by_floor", "on_floor"}:
        return {
            "target": ROOT_ID, "type": SUPPORTED_BY, "surface_id": "floor/top#0",
            "resolution": "resolved", "placement_method": "floor",
        }
    if relationship in {"attached_to_wall", "embedded_in_wall"}:
        wall_id = bind_wall_segment(record, state.get("room"), legacy=legacy)
        if wall_id is None:
            return {"resolution": "unresolved", "reason": "wall_assignment_missing"}
        return {
            "target": wall_node_id(wall_id), "type": ATTACHED_TO,
            "attachment_kind": "wall_mounted" if relationship == "attached_to_wall" else "wall_embedded",
            "surface_id": f"room/wall_{wall_id}/inner#0", "resolution": "resolved",
            "placement_method": "wall_constraint",
        }
    if relationship == "hanging_from_ceiling":
        return {
            "target": ROOM_CEILING_ID, "type": ATTACHED_TO,
            "attachment_kind": "ceiling_hanging", "resolution": "resolved",
            "placement_method": "ceiling_constraint",
        }
    support_id = support.get("support_instance_id") or (
        (state.get("support_graph") or {}).get("effective_support_of") or {}
    ).get(instance_id)
    if relationship in {"attached_to_other_objects", "attached_to"} and support_id in state.get("objects", {}):
        part = support.get("attachment_part_hint") or support.get("support_surface_part")
        explicit_component = support.get("support_component_id")
        target = explicit_component or (component_id(support_id, part) if part else support_id)
        resolution = "resolved" if target in nodes and target != support_id else "object_fallback"
        if resolution == "object_fallback":
            warnings.append(
                f"{instance_id}: attachment is retained at object level because no resolved component is available"
            )
        return {
            "target": target if legacy or target in nodes else support_id,
            "type": ATTACHED_TO, "attachment_kind": "hanging",
            "support_instance_id": support_id, "resolution": resolution,
            "support_component_id": target if target != support_id else None,
            "placement_method": "attachment_inference",
        }
    if relationship == "supported_by_other_objects" and support_id in state.get("objects", {}):
        placement = support.get("placement") or {}
        surface = placement.get("surface") or {}
        surface_id = support.get("support_surface_id") or surface.get("id")
        part = (
            support.get("support_surface_part") or support.get("surface_part")
            or surface.get("part") or surface_part(surface_id) or support.get("support_part_hint")
        )
        explicit_component = support.get("support_component_id")
        target = explicit_component or (component_id(support_id, part) if part else support_id)
        resolution = "resolved" if target in nodes and target != support_id else "object_fallback"
        if resolution == "object_fallback":
            warnings.append(
                f"{instance_id}: support is retained at object level because no resolved component is available"
            )
        result = {
            "target": target if target in nodes else support_id,
            "type": SUPPORTED_BY, "support_instance_id": support_id,
            "surface_id": surface_id, "resolution": resolution,
            "placement_method": placement.get("method") or support.get("support_placement_method"),
        }
        if target != support_id and target in nodes:
            result["support_component_id"] = target
        return result
    return {
        "resolution": "unresolved",
        "reason": f"relationship_{relationship or 'missing'}",
    }


def build_scene_structure_graph(state, *, legacy=False):
    """Build the component graph from current object/support revision state."""
    nodes = [_room_node(ROOT_ID, "floor")]
    edges = []
    room = state.get("room") or {}
    if legacy:
        room = {"floor_xy_bounds": room.get("floor_xy_bounds")}
    for side in wall_segments(room):
        wall = wall_node_id(side)
        nodes.append(_room_node(wall, f"wall_{side}"))
        edges.append({
            "source": wall, "target": ROOT_ID, "type": ATTACHED_TO,
            "attachment_kind": "room_anchor", "resolution": "resolved",
        })
    nodes.append(_room_node(ROOM_CEILING_ID, "ceiling"))
    edges.append({
        "source": ROOM_CEILING_ID, "target": ROOT_ID, "type": ATTACHED_TO,
        "attachment_kind": "room_anchor", "resolution": "resolved",
    })
    warnings = []
    unresolved = []
    for instance_id, record in (state.get("objects") or {}).items():
        nodes.append({
            "id": instance_id, "kind": record.get("kind") or "object",
            "category": record.get("category"), "resolution": "pending",
        })
        for part in record.get("parts") or []:
            part_name = part.get("name")
            if not part_name:
                continue
            part_id = component_id(instance_id, part_name)
            nodes.append({
                "id": part_id, "kind": "component", "owner_id": instance_id,
                "part_name": part_name, "source_node": part.get("source_node"),
            })
            edges.append({
                "source": part_id, "target": instance_id, "type": ATTACHED_TO,
                "attachment_kind": "assembly", "resolution": "resolved",
                "display_label": False,
            })
    node_ids = {node["id"] for node in nodes}
    for instance_id, record in (state.get("objects") or {}).items():
        relation = _support_target(state, instance_id, record, node_ids, warnings, legacy)
        if relation.get("resolution") == "unresolved":
            unresolved.append(instance_id)
            for node in nodes:
                if node["id"] == instance_id:
                    node["resolution"] = "unresolved"
                    node["unresolved_reason"] = relation.get("reason")
            continue
        target = relation.pop("target")
        if target not in node_ids:
            unresolved.append(instance_id)
            warnings.append(f"{instance_id}: relation target is missing: {target}")
            for node in nodes:
                if node["id"] == instance_id:
                    node["resolution"] = "unresolved"
                    node["unresolved_reason"] = "relation_target_missing"
            continue
        edge_type = relation.pop("type")
        edges.append({"source": instance_id, "target": target, "type": edge_type, **relation})
        for node in nodes:
            if node["id"] == instance_id:
                node["resolution"] = relation.get("resolution", "resolved")
    if not legacy:
        edges.extend({key: value for key, value in edge.items() if key != "geometry"}
                     for edge in state.get("secondary_contacts") or [])
    fallback = [
        edge["source"] for edge in edges
        if edge["type"] == SUPPORTED_BY and edge.get("resolution") == "object_fallback"
    ]
    type_counts = Counter(edge["type"] for edge in edges)
    graph = {
        "schema_version": 1 if legacy else SCENE_STRUCTURE_SCHEMA,
        "scene_id": state.get("scene_id"),
        "revision": state.get("revision"),
        "root_id": ROOT_ID,
        "direction": "child_to_primary_support_or_attachment",
        "edge_types": list(PRIMARY_TYPES if legacy else EDGE_TYPES),
        "nodes": nodes,
        "edges": edges,
        "summary": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "object_count": len(state.get("objects") or {}),
            "component_count": sum(node["kind"] == "component" for node in nodes),
            "supported_by_count": type_counts[SUPPORTED_BY],
            "attached_to_count": type_counts[ATTACHED_TO],
            "component_support_count": sum(
                edge["type"] == SUPPORTED_BY and edge["target"] not in {ROOT_ID}
                and not edge["target"].startswith("room/") and "/" in edge["target"]
                for edge in edges
            ),
            "unresolved_objects": sorted(unresolved),
            "object_fallback_targets": sorted(fallback),
            "warnings": warnings,
        },
    }
    if not legacy:
        graph["summary"].update({f"{kind}_count": type_counts[kind] for kind in SECONDARY_TYPES})
    report = validate_scene_structure_graph(graph)
    if not report["ok"]:
        raise ValueError(f"Constructed invalid scene structure graph: {report['errors']}")
    return graph


def graph_edge_signature(graph):
    return sorted(
        (
            edge.get("source"), edge.get("target"), edge.get("type"),
            edge.get("surface_id"), edge.get("attachment_kind"), edge.get("enforcement"),
            json.dumps(edge.get("evidence"), sort_keys=True),
        )
        for edge in graph.get("edges") or []
    )


def validate_scene_structure_graph(graph, state=None):
    """Validate graph invariants and optionally its agreement with scene state."""
    errors = []
    warnings = list((graph.get("summary") or {}).get("warnings") or [])
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    node_ids = [node.get("id") for node in nodes]
    node_set = set(node_ids)
    if len(node_set) != len(node_ids):
        errors.append("duplicate_node_id")
    if graph.get("root_id") != ROOT_ID or ROOT_ID not in node_set:
        errors.append("floor_root_missing")
    by_id = {node.get("id"): node for node in nodes}
    outgoing = {}
    contact_pairs = set()
    schema = graph.get("schema_version")
    if schema not in (1, SCENE_STRUCTURE_SCHEMA):
        errors.append(f"unsupported_graph_schema:{schema}")
    allowed_types = PRIMARY_TYPES if schema == 1 else EDGE_TYPES
    for edge in edges:
        source = edge.get("source")
        target = edge.get("target")
        kind = edge.get("type")
        if source not in node_set or target not in node_set:
            errors.append(f"unknown_edge_endpoint:{source}->{target}")
        if source == target:
            errors.append(f"self_edge:{source}")
        if kind not in allowed_types:
            errors.append(f"unsupported_edge_type:{kind}")
        if kind in SECONDARY_TYPES:
            pair = frozenset((source, target))
            if pair in contact_pairs:
                errors.append(f"duplicate_secondary_contact:{source}->{target}")
            contact_pairs.add(pair)
            if edge.get("enforcement") not in {"observed", "required"}:
                errors.append(f"invalid_contact_enforcement:{source}->{target}")
            if edge.get("resolution") != "verified":
                errors.append(f"unverified_contact:{source}->{target}")
            if not isinstance(edge.get("evidence"), dict) or not edge["evidence"].get("source"):
                errors.append(f"missing_contact_evidence:{source}->{target}")
            continue
        outgoing.setdefault(source, []).append(edge)
        if kind == SUPPORTED_BY and by_id.get(target, {}).get("kind") in {"object", "furniture", "structure"} \
                and edge.get("resolution") != "object_fallback":
            errors.append(f"object_level_support_requires_fallback:{source}")
        if kind == SUPPORTED_BY and edge.get("resolution") == "object_fallback" \
                and f"{source}: object-level support fallback" not in warnings:
            warnings.append(f"{source}: object-level support fallback")
    if outgoing.get(ROOT_ID):
        errors.append("floor_must_not_have_outgoing_edge")
    for node in nodes:
        node_id = node.get("id")
        count = len(outgoing.get(node_id) or [])
        if node.get("kind") == "component":
            if count != 1 or outgoing[node_id][0].get("type") != ATTACHED_TO \
                    or outgoing[node_id][0].get("target") != node.get("owner_id"):
                errors.append(f"invalid_component_owner:{node_id}")
        elif node_id != ROOT_ID and node.get("resolution") != "unresolved" and count != 1:
            errors.append(f"resolved_node_requires_one_outgoing_edge:{node_id}")
        elif node.get("resolution") == "unresolved" and count:
            errors.append(f"unresolved_node_must_not_have_relation:{node_id}")
    for node_id in node_set:
        seen = set()
        current = node_id
        while current != ROOT_ID:
            if current in seen:
                errors.append(f"cycle:{node_id}")
                break
            seen.add(current)
            parents = outgoing.get(current) or []
            if not parents:
                node = by_id.get(current) or {}
                if node.get("resolution") != "unresolved":
                    errors.append(f"unreachable_from_floor:{node_id}")
                break
            current = parents[0].get("target")
    if state is not None:
        if graph.get("revision") != state.get("revision"):
            errors.append("scene_graph_revision_mismatch")
        expected = build_scene_structure_graph(state, legacy=graph.get("schema_version") == 1)
        if set(node_set) != {node["id"] for node in expected["nodes"]}:
            errors.append("scene_graph_nodes_do_not_match_state")
        if graph_edge_signature(graph) != graph_edge_signature(expected):
            errors.append("scene_graph_edges_do_not_match_state")
    unresolved = sorted((graph.get("summary") or {}).get("unresolved_objects") or [])
    return {
        "ok": not errors,
        "errors": sorted(set(errors)),
        "warnings": sorted(set(warnings)),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "supported_by_count": sum(edge.get("type") == SUPPORTED_BY for edge in edges),
        "attached_to_count": sum(edge.get("type") == ATTACHED_TO for edge in edges),
        "unresolved_objects": unresolved,
        "object_fallback_targets": sorted(
            edge["source"] for edge in edges if edge.get("resolution") == "object_fallback"
        ),
    }


def scene_structure_for_object(graph, instance_id):
    """Return the small relation context supplied to critics and planners."""
    edges = graph.get("edges") or []
    prefix = f"{instance_id}/"
    outgoing = [edge for edge in edges
                if edge.get("source") == instance_id and edge.get("type") in PRIMARY_TYPES]
    children = [
        edge for edge in edges
        if edge.get("target") == instance_id or str(edge.get("target", "")).startswith(prefix)
    ]
    return {
        "primary_relation": outgoing[0] if outgoing else None,
        "component_count": sum(
            node.get("kind") == "component" and node.get("owner_id") == instance_id
            for node in graph.get("nodes") or []
        ),
        "supported_objects": [
            {"instance_id": edge["source"], "surface_id": edge.get("surface_id")}
            for edge in children if edge.get("type") == SUPPORTED_BY
        ],
        "attached_objects": [
            {"instance_id": edge["source"], "attachment_kind": edge.get("attachment_kind")}
            for edge in children
            if edge.get("type") == ATTACHED_TO and edge.get("attachment_kind") != "assembly"
        ],
        "secondary_contacts": [
            edge for edge in edges if edge.get("type") in SECONDARY_TYPES
            and any(node == instance_id or str(node).startswith(prefix)
                    for node in (edge.get("source"), edge.get("target")))
        ],
        "unresolved": instance_id in ((graph.get("summary") or {}).get("unresolved_objects") or []),
    }


def write_scene_structure_graph(scene_dir, graph):
    """Write the topology-only graph atomically without changing scene geometry."""
    import os

    path = Path(scene_dir) / "scene_structure_graph.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(graph, indent=2, ensure_ascii=False))
    os.replace(temporary, path)
    return path
