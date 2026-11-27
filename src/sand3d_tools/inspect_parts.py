"""Catalog the named parts of a sand3d program, and its horizontal support surfaces.

Run under the sand3d launcher (bpy is needed):

    cd /tmp/s3d_probe && /mnt/d/sand3d/s3d inspect_parts.py sofa.py --json out/catalog.json

The program module is imported (its `__main__` block does not run), its first
module-level function — or the one named by --function — is called after
`s3d.empty_scene()`, and the object tree is walked:

  * every object (group empty or mesh) with its path, given name, local bounding
    box in the assembly's own frame, parent/children and material;
  * every mesh's named faces and edges (the `s3d_face:*` / `s3d_edge:*` mesh
    attributes that `ob.face(name)` / `ob.edge(name)` read);
  * upward-facing triangles (root-local normal ~ +Z) grouped by height and split
    into XY-connected regions, each with area, bounds and convex-hull footprint.

All coordinates in the JSON are metres in the assembly's frame. The program unit
is recorded and converted with `s3d.units()` (mm -> m by 1/1000).
"""
import argparse
import importlib.util
import inspect as pyinspect
import json
import math
import os
import sys

import bpy

import sand3d as s3d

FACE_PREFIX = "s3d_face:"
EDGE_PREFIX = "s3d_edge:"
UNIT_TO_M = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}


# ---------------------------------------------------------------- loading and building

def load_program(path):
    name = "s3d_program_" + os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pick_function(module, wanted=None):
    if wanted:
        fn = getattr(module, wanted, None)
        if fn is None or not callable(fn):
            raise SystemExit(f"inspect_parts: {module.__name__} has no function {wanted!r}")
        return fn
    found = [(fn.__code__.co_firstlineno, fn.__name__, fn)
             for _, fn in pyinspect.getmembers(module, pyinspect.isfunction)
             if fn.__module__ == module.__name__]
    if not found:
        raise SystemExit(f"inspect_parts: {module.__name__} defines no module-level function")
    found.sort()
    return found[0][2]


def build(fn, kwargs):
    s3d.empty_scene()
    result = fn(**kwargs)
    if isinstance(result, (list, tuple)):
        result = s3d.group("program", *result)
    root = getattr(result, "root", result)
    if not isinstance(root, bpy.types.Object):
        raise SystemExit(f"inspect_parts: {fn.__name__} returned {type(result).__name__}, not a part/assembly")
    bpy.context.view_layer.update()
    return result, root


# ---------------------------------------------------------------- geometry helpers

def placed(root, ob):
    """`ob`'s placement in the root's own frame, after a depsgraph update."""
    return root.matrix_world.inverted() @ ob.matrix_world


def walk(root):
    """Root first, then children by name, depth first."""
    out = []
    stack = [root]
    while stack:
        ob = stack.pop()
        out.append(ob)
        stack.extend(sorted(ob.children, key=lambda c: c.name, reverse=True))
    return out


def parent_path(root, ob):
    names = []
    while ob is not None:
        names.append(ob.name)
        if ob is root:
            break
        ob = ob.parent
    return "/".join(reversed(names))


def round_list(values, digits=6):
    return [round(float(v), digits) for v in values]


def hull2d(points):
    """Convex hull (monotone chain), counter-clockwise, points as (x, y)."""
    pts = sorted(set((round(x, 9), round(y, 9)) for x, y in points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _line_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx == 0 and dy == 0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    return abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / math.hypot(dx, dy)


def _dp(points, eps):
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    far, at = -1.0, 0
    for i in range(1, len(points) - 1):
        d = _line_dist(points[i], a, b)
        if d > far:
            far, at = d, i
    if far <= eps:
        return [a, b]
    return _dp(points[:at + 1], eps)[:-1] + _dp(points[at:], eps)


def simplify_ring(points, eps):
    """Douglas-Peucker on a closed convex ring, split at two far-apart vertices."""
    if len(points) <= 4 or eps <= 0:
        return points
    start = min(range(len(points)), key=lambda i: points[i])
    far = max(range(len(points)), key=lambda i: math.dist(points[start], points[i]))
    if far == start:
        return points
    ring = points[start:] + points[:start]
    first, second = ring[:far + 1], ring[far:] + ring[:1]
    return _dp(first, eps)[:-1] + _dp(second, eps)[:-1]


def tri_records(ob, matrix, scale):
    """`ob`'s triangles in the root frame, in metres: (p0, p1, p2, normal, area)."""
    me = ob.data
    me.calc_loop_triangles()
    det = matrix.to_3x3().determinant()
    flip = det < 0
    co = [matrix @ v.co for v in me.vertices]
    out = []
    for tri in me.loop_triangles:
        a, b, c = (co[i] * scale for i in tri.vertices)
        if flip:
            b, c = c, b
        normal = (b - a).cross(c - a)
        length = normal.length
        if length < 1e-12:
            continue
        out.append({"poly": tri.polygon_index,
                    "pts": (tuple(a), tuple(b), tuple(c)),
                    "normal": tuple(normal / length),
                    "area": 0.5 * length})
    return out


def named_attributes(me, prefix, domain):
    return {a.name[len(prefix):]: a for a in me.attributes
            if a.name.startswith(prefix) and a.domain == domain}


def face_names_by_polygon(me):
    names = named_attributes(me, FACE_PREFIX, "FACE")
    per_poly = {}
    for name, att in names.items():
        flags = [d.value for d in att.data]
        for i, flag in enumerate(flags):
            if flag:
                per_poly.setdefault(i, []).append(name)
    return names, per_poly


def mesh_entry(root, ob, scale, tol_m):
    matrix = placed(root, ob)
    tris = tri_records(ob, matrix, scale)
    face_atts, per_poly = face_names_by_polygon(ob.data)
    edge_atts = named_attributes(ob.data, EDGE_PREFIX, "EDGE")
    named_faces = {}
    for name, att in face_atts.items():
        polys = {i for i, d in enumerate(att.data) if d.value}
        mine = [t for t in tris if t["poly"] in polys]
        if not mine:
            continue
        zs = [p[2] for t in mine for p in t["pts"]]
        named_faces[name] = {
            "polygons": len(polys),
            "triangles": len(mine),
            "area_m2": round(sum(t["area"] for t in mine), 8),
            "normal": round_list([sum(t["normal"][k] * t["area"] for t in mine) / sum(t["area"] for t in mine)
                                  for k in range(3)]),
            "z_min_m": round(min(zs), 6), "z_max_m": round(max(zs), 6),
        }
    named_edges = {name: int(sum(1 for d in att.data if d.value)) for name, att in edge_atts.items()}
    probe = None
    if "top" in face_atts:
        f = ob.face("top")                     # public API: frame of the named face
        probe = {"origin_program_units": round_list(f.origin), "normal": round_list(f.z),
                 "space": "mesh parent frame (sand3d Frame)"}
    return tris, named_faces, named_edges, probe


def support_regions(tris, tol_m=0.0005, hull_tol_m=0.0005, up_cos=math.cos(math.radians(2.0))):
    """Upward triangles grouped by height, then split into edge-connected XY regions."""
    levels = {}
    for t in tris:
        if t["normal"][2] < up_cos:
            continue
        z = sum(p[2] for p in t["pts"]) / 3.0
        key = round(z / tol_m)
        levels.setdefault(key, []).append((t, z))
    regions = []
    for key in sorted(levels):
        group = levels[key]
        parent = list(range(len(group)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i, j):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

        owners = {}
        for i, (t, _) in enumerate(group):
            for k in range(3):
                edge = tuple(sorted((t["pts"][k], t["pts"][(k + 1) % 3])))
                if edge in owners:
                    union(owners[edge], i)
                else:
                    owners[edge] = i
        clusters = {}
        for i, (t, z) in enumerate(group):
            clusters.setdefault(find(i), []).append((t, z))
        for members in clusters.values():
            area = sum(t["area"] for t, _ in members)
            if area <= 0:
                continue
            zs = [p[2] for t, _ in members for p in t["pts"]]
            z = sum(t["area"] * zz for t, zz in members) / area
            pts = [p[:2] for t, _ in members for p in t["pts"]]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            centre = (sum(t["area"] * (t["pts"][0][0] + t["pts"][1][0] + t["pts"][2][0]) / 3.0
                          for t, _ in members) / area,
                      sum(t["area"] * (t["pts"][0][1] + t["pts"][1][1] + t["pts"][2][1]) / 3.0
                          for t, _ in members) / area)
            hull = simplify_ring(hull2d(pts), hull_tol_m)
            regions.append({
                "z_m": round(z, 6),
                "center_xy_m": round_list(centre),
                "z_range_m": [round(min(zs), 6), round(max(zs), 6)],
                "area_m2": round(area, 8),
                "triangles": len(members),
                "bbox_xy_m": [[round(min(xs), 6), round(min(ys), 6)],
                              [round(max(xs), 6), round(max(ys), 6)]],
                "footprint_xy_m": [round_list(p) for p in hull],
                "normal_mean": round_list([sum(t["normal"][k] * t["area"] for t, _ in members) / area
                                           for k in range(3)]),
            })
    regions.sort(key=lambda r: (r["z_m"], -r["area_m2"]))
    return regions


def material_tag(ob):
    while ob is not None:
        tag = ob.get("s3d_material")
        if tag:
            return json.loads(tag)
        ob = ob.parent
    return None


def catalog(result, root, program_path, function_name, tol_m=0.0005, hull_tol_m=0.0005):
    unit = s3d.units()
    scale = UNIT_TO_M[unit]
    objects = walk(root)
    parts, supports = [], []
    by_path = {}
    mesh_bbox = {}

    for ob in objects:
        path = parent_path(root, ob)
        entry = {
            "path": path,
            "name": ob.get("s3d_name", ob.name),        # the program's name, unsuffixed
            "object_name": ob.name,                     # Blender's unique name (copies get .001)
            "type": ob.type,
            "parent": parent_path(root, ob.parent) if ob.parent is not None else None,
            "children": [parent_path(root, c) for c in sorted(ob.children, key=lambda c: c.name)],
        }
        if ob.type == "MESH":
            tris, named_faces, named_edges, probe = mesh_entry(root, ob, scale, tol_m)
            world = [placed(root, ob) @ v.co * scale for v in ob.data.vertices]
            lo = [min(p[k] for p in world) for k in range(3)] if world else [0, 0, 0]
            hi = [max(p[k] for p in world) for k in range(3)] if world else [0, 0, 0]
            mesh_bbox[path] = (lo, hi)
            entry.update({
                "vertices": len(ob.data.vertices),
                "triangles": len(ob.data.loop_triangles),
                "bbox_local_m": {"min": round_list(lo), "max": round_list(hi),
                                 "size": round_list([hi[k] - lo[k] for k in range(3)])},
                "materials": [m.name if m else None for m in ob.data.materials],
                "material_tag": material_tag(ob),
                "named_faces": named_faces,
                "named_edges": named_edges,
                "probe_face_top": probe,
            })
            regions = support_regions(tris, tol_m, hull_tol_m)
            for r in regions:
                r["part"] = path
                supports.append(r)
            entry["supports"] = regions
        else:
            entry.update({"bbox_local_m": None, "material_tag": material_tag(ob)})
        parts.append(entry)
        by_path[path] = ob

    # bounding box and mesh list per object, over its whole subtree
    for entry in parts:
        ob = by_path[entry["path"]]
        meshes = [o for o in walk(ob) if o.type == "MESH"]
        if meshes:
            pts = [placed(root, m) @ v.co * scale for m in meshes for v in m.data.vertices]
            lo = [min(p[k] for p in pts) for k in range(3)]
            hi = [max(p[k] for p in pts) for k in range(3)]
            entry["bbox_local_m"] = {"min": round_list(lo), "max": round_list(hi),
                                     "size": round_list([hi[k] - lo[k] for k in range(3)])}
        entry["subtree_meshes"] = [parent_path(root, m) for m in meshes]

    # A rough "is something else on top of it" test: another mesh whose XY bounding
    # box covers the region's centre and which reaches above the region's height.
    for s in supports:
        cx, cy = s["center_xy_m"]
        occ = []
        for path, (lo, hi) in mesh_bbox.items():
            if path == s["part"]:
                continue
            if lo[0] - 0.001 <= cx <= hi[0] + 0.001 and lo[1] - 0.001 <= cy <= hi[1] + 0.001 \
                    and lo[2] <= s["z_m"] + 0.001 and hi[2] > s["z_m"] + 0.001:
                occ.append(path)
        s["bbox_occluders"] = sorted(occ)

    supports.sort(key=lambda r: (r["z_m"], -r["area_m2"]))
    return {
        "program": program_path,
        "function": function_name,
        "sand3d": {"version": s3d.__version__, "fingerprint": s3d.fingerprint(),
                   "unit": unit, "unit_to_m": scale},
        "root": {"name": root.get("s3d_name", root.name), "object_name": root.name},
        "parts": parts,
        "supports": supports,
        "counts": {"objects": len(parts),
                   "meshes": sum(1 for p in parts if p["type"] == "MESH"),
                   "supports": len(supports)},
    }


# ---------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("program", help="path to a sand3d program (.py)")
    parser.add_argument("--function", default=None, help="head function (default: first module-level one)")
    parser.add_argument("--kwargs", default="{}", help="JSON kwargs for the head function")
    parser.add_argument("--json", default=None, help="write the catalog here (stdout otherwise)")
    parser.add_argument("--export", default=None, help="also export the built object to this path (.glb/.obj)")
    parser.add_argument("--level-tol-mm", type=float, default=0.5, help="height grouping tolerance (mm)")
    parser.add_argument("--hull-tol-mm", type=float, default=0.5, help="footprint simplification tolerance (mm)")
    args = parser.parse_args(argv)

    module = load_program(os.path.abspath(args.program))
    fn = pick_function(module, args.function)
    kwargs = json.loads(args.kwargs)
    result, root = build(fn, kwargs)
    data = catalog(result, root, os.path.abspath(args.program), fn.__name__,
                   tol_m=args.level_tol_mm * 1e-3, hull_tol_m=args.hull_tol_mm * 1e-3)
    text = json.dumps(data, indent=2)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    if args.export:
        s3d.export(result, args.export)
    print(text)


if __name__ == "__main__":
    main()
