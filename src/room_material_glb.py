"""Replace shell materials in a Vid2Scene GLB without re-encoding furniture or geometry."""

from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
import trimesh
from PIL import Image

from src.replacement.sand3d_asset import GLB_TO_ZUP


def linear_color(color):
    srgb = np.asarray(color) / 255.
    return np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)


class ShellGLB:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        magic, version, length = struct.unpack_from("<4sII", raw)
        json_len, json_tag = struct.unpack_from("<I4s", raw, 12)
        bin_len, bin_tag = struct.unpack_from("<I4s", raw, 20 + json_len)
        if (magic, version, length, json_tag, bin_tag, bin_len) != (
            b"glTF", 2, len(raw), b"JSON", b"BIN\0", len(raw) - 28 - json_len
        ):
            raise ValueError("Expected a GLB 2 with one JSON chunk and one embedded binary chunk")
        self.doc = json.loads(raw[20:20 + json_len])
        self.blob = bytearray(raw[28 + json_len:])
        if len(self.doc.get("buffers", [])) != 1 or self.doc["buffers"][0].get("uri"):
            raise ValueError("Expected a single embedded GLB buffer")
        self.scene = trimesh.load(path, force="scene", process=False)
        self.modified_nodes = []

    def _add(self, key, value):
        items = self.doc.setdefault(key, [])
        items.append(value)
        return len(items) - 1

    def _view(self, data, target=None):
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        view = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.blob.extend(data)
        return self._add("bufferViews", view)

    def _texture(self, array, format, sampler):
        with BytesIO() as stream:
            params = {"quality": 94, "subsampling": 0} if format == "JPEG" else {"compress_level": 3}
            Image.fromarray(array).save(stream, format=format, **params)
            view = self._view(stream.getvalue())
        image = self._add("images", {"bufferView": view, "mimeType": "image/jpeg" if format == "JPEG" else "image/png"})
        return {"index": self._add("textures", {"source": image, "sampler": sampler})}

    def _positions(self, index):
        acc = self.doc["accessors"][index]
        if acc["componentType"] != 5126 or acc["type"] != "VEC3" or "sparse" in acc:
            raise ValueError("Expected packed or strided float POSITION data")
        view = self.doc["bufferViews"][acc["bufferView"]]
        offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.ndarray((acc["count"], 3), dtype="<f4", buffer=self.blob, offset=offset,
                          strides=(view.get("byteStride", 12), 4)).copy()

    def apply_surface(self, surface, treatment, map_uv):
        """Append a material and private mesh descriptors for the named shell nodes."""
        if not surface.nodes:
            return
        pbr = {"metallicFactor": 0., "roughnessFactor": float(treatment["roughness"])}
        material = {"name": f"room/{surface.name}/{treatment['asset']}",
                    "pbrMetallicRoughness": pbr, "doubleSided": True}
        if "color" in treatment:
            pbr["baseColorFactor"] = [*linear_color(treatment["color"]).tolist(), 1.]
        else:
            wrap = 33071 if treatment.get("clamp_uv") else 10497
            sampler = self._add("samplers", {"wrapS": wrap, "wrapT": wrap, "minFilter": 9987, "magFilter": 9729})
            pbr["baseColorTexture"] = self._texture(treatment["base_color"], "JPEG", sampler)
            if "rough_map" in treatment:
                rough = treatment["rough_map"]
                packed = np.stack((np.full_like(rough, 255), rough, np.zeros_like(rough)), axis=-1)
                pbr["metallicRoughnessTexture"] = self._texture(packed, "PNG", sampler)
            if "normal" in treatment:
                normal = self._texture(treatment["normal"], "PNG", sampler)
                normal["scale"] = treatment.get("normal_scale", .5)
                material["normalTexture"] = normal
            if "ao" in treatment:
                material["occlusionTexture"] = self._texture(treatment["ao"], "PNG", sampler)
        material_id = self._add("materials", material)

        nodes = {node.get("name"): node for node in self.doc["nodes"] if "mesh" in node}
        for name in surface.nodes:
            node = nodes[name]
            mesh = deepcopy(self.doc["meshes"][node["mesh"]])
            for primitive in mesh["primitives"]:
                primitive["material"] = material_id
                attributes = primitive["attributes"]
                if "color" not in treatment:
                    vertices = self._positions(attributes["POSITION"])
                    transform = self.scene.graph[name][0]
                    world = trimesh.transform_points(vertices, GLB_TO_ZUP @ transform)
                    uv = np.asarray(map_uv(world), dtype="<f4")
                    uv_view = self._view(uv.tobytes(), target=34962)
                    attributes["TEXCOORD_0"] = self._add("accessors", {
                        "bufferView": uv_view, "componentType": 5126,
                        "count": len(uv), "type": "VEC2",
                    })
                    attributes.pop("TANGENT", None)
                # The fitted color is already absolute, independent of any old vertex tint.
                attributes.pop("COLOR_0", None)
            node["mesh"] = self._add("meshes", mesh)
            self.modified_nodes.append(name)

    def write(self, path):
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        self.doc["buffers"][0]["byteLength"] = len(self.blob)
        text = json.dumps(self.doc, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
        text += b" " * (-len(text) % 4)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream:
            stream.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(self.blob), len(text), b"JSON"))
            stream.write(text)
            stream.write(struct.pack("<I4s", len(self.blob), b"BIN\0"))
            stream.write(self.blob)
        temp.replace(path)


def room_texture_postprocessor(original):
    """Keep fitted shell sampler and strength settings through a Trimesh export."""
    with Path(original).open("rb") as stream:
        _, _, _, json_length, _ = struct.unpack("<4sIII4s", stream.read(20))
        source_tree = json.loads(stream.read(json_length))
    source_materials = {m["name"]: m for m in source_tree.get("materials", [])
                        if m.get("name", "").startswith("room/")}

    def restore_texture_controls(tree):
        def restore(old, new, control=None):
            if old is None or new is None:
                return
            if control in old:
                new[control] = old[control]
            source_texture = source_tree["textures"][old["index"]]
            if "sampler" in source_texture:
                sampler = source_tree["samplers"][source_texture["sampler"]]
                samplers = tree.setdefault("samplers", [])
                if sampler not in samplers:
                    samplers.append(sampler)
                tree["textures"][new["index"]]["sampler"] = samplers.index(sampler)

        for material in tree.get("materials", []):
            if (source := source_materials.get(material.get("name"))) is None:
                continue
            for name, control in (("normalTexture", "scale"), ("occlusionTexture", "strength")):
                restore(source.get(name), material.get(name), control)
            old_pbr = source.get("pbrMetallicRoughness", {})
            new_pbr = material.get("pbrMetallicRoughness", {})
            for name in ("baseColorTexture", "metallicRoughnessTexture"):
                restore(old_pbr.get(name), new_pbr.get(name))

    return restore_texture_controls


def validate_and_extract(original, rebuilt, shell_names, output, added_ceiling=None):
    """Check exact graph transforms and mesh arrays, then export the shell on its own."""
    old = trimesh.load(original, force="scene", process=False)
    new = trimesh.load(rebuilt, force="scene", process=False)
    if set(old.graph.nodes_geometry) != set(new.graph.nodes_geometry):
        raise ValueError("Geometry nodes changed during a material-only rebuild")
    shell = trimesh.Scene()
    for name in new.graph.nodes_geometry:
        before, before_geom = old.graph[name]
        after, after_geom = new.graph[name]
        a, b = old.geometry[before_geom], new.geometry[after_geom]
        if (not np.array_equal(before, after) or not np.array_equal(a.vertices, b.vertices)
                or not np.array_equal(a.faces, b.faces)):
            raise ValueError(f"Geometry or transform changed for {name}")
        if name in shell_names:
            shell.add_geometry(b, geom_name=name, node_name=name, transform=after)
    if added_ceiling is not None:
        if "ceiling" in shell_names:
            raise ValueError("Cannot add a ceiling to a shell that already has one")
        shell.add_geometry(added_ceiling, geom_name="ceiling", node_name="ceiling", transform=GLB_TO_ZUP.T)
    restore_texture_controls = room_texture_postprocessor(rebuilt)
    output.write_bytes(trimesh.exchange.gltf.export_glb(shell, tree_postprocessor=restore_texture_controls))
    exported = trimesh.load(output, force="scene", process=False)
    if set(exported.graph.nodes_geometry) != set(shell.graph.nodes_geometry):
        raise ValueError("Shell-only GLB lost a shell node")
    for name in exported.graph.nodes_geometry:
        a, ag = shell.graph[name]
        b, bg = exported.graph[name]
        if not np.allclose(a, b, atol=1e-6) or not np.allclose(shell.geometry[ag].bounds, exported.geometry[bg].bounds, atol=1e-6):
            raise ValueError(f"Shell-only export changed {name} geometry bounds")
    return {"geometry_nodes_verified": len(new.graph.nodes_geometry), "shell_nodes": len(shell.geometry),
            "unchanged_geometry_and_transforms": True}
