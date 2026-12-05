"""Retrieve and normalize PBR texture sets from local files and online material libraries."""

from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import requests
from PIL import Image


AMBIENTCG_ASSETS = "https://ambientcg.com/api/v3/assets"
POLYHAVEN_API = "https://api.polyhaven.com"
POLYHAVEN_HEADERS = {"User-Agent": "Vid2Scene/1.0 (https://github.com/DeyuZhang0918/Vid2Scene)"}
DEFAULT_LIBRARY = "ambientcg"
MAP_KEYS = {"Color": "base_color", "NormalGL": "normal", "Roughness": "rough_map", "AmbientOcclusion": "ao"}
POLYHAVEN_MAPS = {"AO": "AmbientOcclusion", "Rough": "Roughness", "nor_gl": "NormalGL", "Diffuse": "Color"}
LOCAL_POLYHAVEN_SUFFIXES = {"Color": "diff", "NormalGL": "nor_gl", "Roughness": "rough", "AmbientOcclusion": "ao"}
MATERIAL_WORDS = set("carpet fabric rug wood plank planks parquet plaster stucco brick tile stone ceramic "
                     "concrete marble terrazzo laminate vinyl linoleum metal leather paint".split())
PLACEMENTS = {"floor", "wall", "ceiling", "roof", "road", "facade", "ground"}


def _save_cache(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _asset_records(cache, **query):
    params = {"type": "material", "include": "title,dimensions,downloads", **query}
    cache.mkdir(parents=True, exist_ok=True)
    key = sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]
    path = cache / f"catalog_{key}.json"
    if not path.is_file():
        response = requests.get(AMBIENTCG_ASSETS, params=params, timeout=25)
        response.raise_for_status()
        _save_cache(path, json.dumps(response.json()["assets"]).encode())
    return json.loads(path.read_text())


def ambientcg_query(cache, query, limit):
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    assets = _asset_records(cache, q=query, limit=4 * limit)
    matches = sorted(assets, key=lambda item: -len(terms.intersection(
        re.findall(r"[a-z0-9]+", item.get("title", "").lower()),
    )))
    return [item["id"] for item in matches[:limit]]


def _download_ambientcg(asset, cache):
    # Keep the three needed image maps from a small JPG bundle. Never extract archive paths.
    if not re.fullmatch(r"[A-Za-z0-9_-]+", asset):
        raise ValueError(f"Invalid ambientCG asset ID {asset!r}")
    results = _asset_records(cache, id=asset)
    if not results or results[0]["id"] != asset:
        raise ValueError(f"No ambientCG material {asset}")
    metadata = results[0]
    directory = cache / f"{asset}_1K-JPG"
    if not list(directory.glob("*_Color.*")):
        options = {x["attributes"]: x for x in metadata["downloads"] if x["extension"] == "zip"}
        item = options.get("1K-JPG") or options.get("1K-PNG")
        if not item or item["size"] > 35_000_000:
            raise ValueError(f"No small PBR bundle for {asset}")
        response = requests.get(item["url"], timeout=(15, 60))
        response.raise_for_status()
        directory.mkdir(parents=True, exist_ok=True)
        with ZipFile(BytesIO(response.content)) as bundle:
            # Write the base color last so it also acts as the cache's completion marker.
            wanted = []
            for member in bundle.infolist():
                name = Path(member.filename).name
                suffix = Path(name).stem.rsplit("_", 1)[-1]
                if suffix in MAP_KEYS and Path(name).suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    if member.file_size > 24_000_000:
                        raise ValueError(f"Unexpectedly large map in {asset}: {name}")
                    wanted.append((suffix, name, member))
            found = {suffix for suffix, _, _ in wanted}
            if not {"Color", "NormalGL", "Roughness"} <= found:
                raise ValueError(f"Incomplete PBR bundle for {asset}: {found}")
            for _, name, member in sorted(wanted, key=lambda x: x[0] == "Color"):
                _save_cache(directory / name, bundle.read(member))
    dimensions = metadata.get("dimensions") or {}
    size = [float(dimensions.get(axis) or 0) / 100. for axis in ("width", "height")]
    return directory, size if all(size) else None


def _polyhaven_json(path, url, **kwargs):
    if not path.is_file():
        response = requests.get(url, headers=POLYHAVEN_HEADERS, timeout=25, **kwargs)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        _save_cache(path, json.dumps(response.json()).encode())
    return json.loads(path.read_text())


def _polyhaven_catalog(cache):
    return _polyhaven_json(cache / "polyhaven" / "textures.json", f"{POLYHAVEN_API}/assets",
                          params={"type": "textures"})


def _words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _polyhaven_query(cache, query, limit):
    terms = _words(query)
    materials = terms & MATERIAL_WORDS
    placement = terms & PLACEMENTS
    weights = {term: 2 if term in materials else 1 for term in terms}
    ranking = []
    for asset, metadata in _polyhaven_catalog(cache).items():
        name = _words(f"{asset} {metadata.get('name', '')}")
        tags = _words(" ".join((metadata.get("categories") or []) + (metadata.get("tags") or [])))
        if materials and not materials & (name | tags):
            continue
        score = sum(weights[term] * (3 if term in tags else 2 if term in name else 0) for term in terms)
        surface_use = (metadata.get("attributes") or {}).get("surface_use", "")
        uses = (name | tags | _words(str(surface_use))) & PLACEMENTS
        if placement & uses:
            score += 4
        elif placement and uses:
            score *= .25
        if score > 0:
            ranking.append((-score, -len(terms & name), asset))
    return [asset for _, _, asset in sorted(ranking)[:limit]]


def _download_polyhaven(asset, cache):
    provider_cache = cache / "polyhaven"
    metadata = _polyhaven_catalog(cache).get(asset)
    if metadata is None:
        raise ValueError(f"No Poly Haven texture {asset!r}")
    directory = provider_cache / f"{asset}_1k"
    if not all(list(directory.glob(f"*_{suffix}.*")) for suffix in ("Color", "NormalGL", "Roughness")):
        files = _polyhaven_json(provider_cache / f"{asset}_files.json", f"{POLYHAVEN_API}/files/{asset}")
        directory.mkdir(parents=True, exist_ok=True)
        for key, suffix in POLYHAVEN_MAPS.items():
            formats = files.get(key, {}).get("1k", {})
            extension = next((ext for ext in ("jpg", "png") if ext in formats), None)
            if extension is None:
                if key == "AO":
                    continue
                raise ValueError(f"{asset}: no 1K JPG or PNG {key} texture")
            target = directory / f"{asset}_{suffix}.{extension}"
            if target.is_file():
                continue
            entry = formats[extension]
            if entry.get("size", 0) > 20_000_000:
                raise ValueError(f"{asset}: unexpectedly large 1K {key} texture")
            response = requests.get(entry["url"], headers=POLYHAVEN_HEADERS, timeout=(15, 60))
            response.raise_for_status()
            data = response.content
            expected_md5 = entry.get("md5")
            if (len(data) > 20_000_000
                    or (expected_md5 and md5(data, usedforsecurity=False).hexdigest() != expected_md5)):
                raise ValueError(f"{asset}: invalid 1K {key} download")
            _save_cache(target, data)
    # Poly Haven texture dimensions describe the physical tile in millimetres.
    dimensions = metadata.get("dimensions") or []
    size = [float(value) / 1000. for value in dimensions[:2]]
    return directory, size if len(size) == 2 and all(np.isfinite(size)) and min(size) > 0 else None


LIBRARIES = {
    "ambientcg": (ambientcg_query, _download_ambientcg, "https://ambientcg.com/a/"),
    "polyhaven": (_polyhaven_query, _download_polyhaven, "https://polyhaven.com/a/"),
}


def query_materials(library, cache, query, limit):
    search, _, _ = LIBRARIES[library]
    return search(cache, query, limit)


def load_candidate(spec, cache, fallback_size, library=DEFAULT_LIBRARY):
    spec = str(spec)
    directory = Path(spec)
    if directory.is_dir():
        asset = re.sub(r"_\d+k(?:-[A-Z]+)?$", "", directory.name, flags=re.IGNORECASE)
        size = None
        provider = "local"
        source = str(directory)
    else:
        provider, separator, asset = spec.partition(":")
        if not separator:
            provider, asset = library, spec
        if provider not in LIBRARIES:
            raise ValueError(f"Unknown material library {provider!r}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", asset):
            raise ValueError(f"Invalid {provider} asset ID {asset!r}")
        _, download, base_url = LIBRARIES[provider]
        directory, size = download(asset, cache)
        source = base_url + asset
    maps = {}
    for suffix, key in MAP_KEYS.items():
        paths = sorted(p for p in directory.glob(f"*_{suffix}.*")
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not paths and provider == "local":
            alias = LOCAL_POLYHAVEN_SUFFIXES[suffix]
            paths = sorted(p for p in directory.iterdir()
                           if re.search(rf"_{alias}(?:_\d+k)?$", p.stem, re.IGNORECASE)
                           and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if paths:
            with Image.open(paths[0]) as source_image:
                mode = "RGB" if suffix in {"Color", "NormalGL"} else "L"
                image = source_image.convert(mode)
                image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                maps[key] = np.array(image)
    if not {"base_color", "normal", "rough_map"} <= maps.keys():
        raise ValueError(f"Missing color, normal or roughness maps in {directory}")
    return {"asset": asset, "provider": provider, "source": source, "nominal_m": size or [fallback_size] * 2,
            "has_source_dimensions": size is not None, **maps}
