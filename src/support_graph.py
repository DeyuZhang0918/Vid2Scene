"""Support graph and topological ordering for chained object-support refinement.

Relationships come from Stage 5's relationship inference.  Only
``supported_by_other_objects`` edges with a valid, distinct support target form
the graph; the rest of the objects are roots (already final after the floor /
wall pass).  Cycles are broken deterministically by removing the lowest
confidence edge and are reported so the fallback is auditable.
"""

from collections import defaultdict


def build_support_edges(relationships):
    """Return (edges, support_of, confidence) for valid object-support edges."""
    edges = defaultdict(list)
    support_of = {}
    confidence = {}
    for instance_id, record in relationships.items():
        if not record or record.get("relationship") != "supported_by_other_objects":
            continue
        support_id = record.get("support_instance_id")
        if not support_id or support_id == instance_id or support_id not in relationships:
            continue
        edges[support_id].append(instance_id)
        support_of[instance_id] = support_id
        confidence[instance_id] = float(record.get("confidence", 0.0) or 0.0)
    for support_id in edges:
        edges[support_id] = sorted(set(edges[support_id]))
    return dict(edges), support_of, confidence


def topological_order(instance_ids, support_of, confidence):
    """Kahn ordering over support -> target edges with deterministic cycle breaking.

    Returns:
        order: list of instance ids, supports before targets.
        broken: list of {target, support, confidence, reason}
        cycles: list of node ids that were part of a broken cycle.
    """
    ids = list(instance_ids)
    id_set = set(ids)
    support_of = {target: support for target, support in support_of.items()
                  if target in id_set and support in id_set}
    children = defaultdict(list)
    indegree = {instance_id: 0 for instance_id in ids}
    for target, support in support_of.items():
        children[support].append(target)
        indegree[target] += 1
    for support in children:
        children[support] = sorted(children[support])

    ready = sorted([instance_id for instance_id in ids if indegree[instance_id] == 0])
    order = []
    broken = []
    while len(order) < len(ids):
        if not ready:
            # Cycle: break the lowest-confidence incoming support edge.
            candidates = [
                (confidence.get(target, 0.0), target, support)
                for target, support in support_of.items()
                if indegree[target] > 0
            ]
            if not candidates:
                remaining = sorted(set(ids) - set(order))
                order.extend(remaining)
                break
            candidates.sort(key=lambda item: (item[0], item[1]))
            _, target, support = candidates[0]
            support_of.pop(target, None)
            indegree[target] = max(0, indegree[target] - 1)
            broken.append({"target": target, "support": support,
                           "confidence": confidence.get(target, 0.0),
                           "reason": "cycle"})
            if indegree[target] == 0:
                ready.append(target)
            ready = sorted(set(ready))
            continue
        current = ready.pop(0)
        order.append(current)
        for child in children.get(current, []):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
        ready = sorted(set(ready))
    return order, broken, support_of


def cycle_nodes(broken):
    return [entry["target"] for entry in broken]
