"""Generate canonical front-view candidates with Volcengine Ark Seedream.

The same background-removed cutout and original room-photo crop produce three
independent candidates with one occlusion-completion/canonical-front prompt.
The sand3d modeler inspects all candidates and original evidence, then writes
the selection; this client validates its paths/hashes and exports front_view.png.

Configuration is read from the environment (see .env.example):
    ARK_API_KEY, ARK_BASE_URL, ARK_IMAGE_MODEL
"""

import base64
import hashlib
import io
import json
import os
import time

import numpy as np
import requests
from PIL import Image, ImageDraw

from dotenv import load_dotenv


INPUT_MODE = "cutout_and_reference_crop_three_candidates"
CANDIDATE_SCHEMA = 1
DEFAULT_IMAGE_MODEL = "doubao-seedream-5.5"

PROMPT = (
    "Image 1 is a background-removed cutout of a single {category} from an indoor "
    "room photo. Image 2 shows the same {category} in the original room photo; use "
    "image 2 only to understand the object's real orientation, visible structure and "
    "colours, not to copy the room background or other objects. "
    "Redraw the single {category} as a clean product photograph: centered, canonical "
    "front view at eye level, orthographic-like, full object visible with a small margin, "
    "plain pure-white background, soft even lighting, no cast shadow, no floor, no other "
    "objects, no text, no watermark. Preserve the object's real proportions, structure and "
    "colors. The object must occupy about 85% of the image height. "
    "If the object is partially occluded, cropped, or viewed from an oblique angle, "
    "remove the occluders and reconstruct the complete object in a canonical front view "
    "instead of reproducing the occlusion or only the visible fragment. "
    "Infer missing regions conservatively from visible evidence and, where appropriate, "
    "symmetry, preserving the observed design and appearance without inventing extra details."
)
PROMPT_DIGEST = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()[:16]


def _linear_to_srgb(value):
    value = np.clip(np.asarray(value, dtype=np.float64), 0.0, 1.0)
    return np.where(value <= 0.0031308, value * 12.92, 1.055 * np.power(value, 1.0 / 2.4) - 0.055)


def _mask_bbox(mask, padding=0.18, image_shape=None):
    """Return an (x0, y0, x1, y1) bbox around the mask with relative padding."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        height, width = image_shape[:2]
        return 0, 0, width, height
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad_x = int(round((x1 - x0) * padding)) + 2
    pad_y = int(round((y1 - y0) * padding)) + 2
    if image_shape is not None:
        height, width = image_shape[:2]
        x0, x1 = max(0, x0 - pad_x), min(width, x1 + pad_x)
        y0, y1 = max(0, y0 - pad_y), min(height, y1 + pad_y)
    return x0, y0, x1, y1


def prepare_reference(image_rgb, mask, aspect=None, out_dir=None):
    """Save a background-removed reference cutout on a white canvas.

    Args:
        image_rgb: (H, W, 3) uint8 RGB frame.
        mask: (H, W) boolean instance mask.
        aspect: optional target width/height aspect ratio for the canvas.
        out_dir: directory for the saved images.

    Returns dict with paths and bbox.
    """
    image = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8), mode="RGB")
    m = np.asarray(mask, dtype=bool)
    x0, y0, x1, y1 = _mask_bbox(m, padding=0.22, image_shape=m.shape)
    crop = image.crop((x0, y0, x1, y1))
    crop_mask = m[y0:y1, x0:x1]

    rgba = crop.convert("RGBA")
    alpha = Image.fromarray((crop_mask.astype(np.uint8) * 255), mode="L")
    rgba.putalpha(alpha)

    width, height = rgba.size
    if aspect is None or not np.isfinite(aspect) or aspect <= 0.15 or aspect >= 6.0:
        aspect = width / max(1, height)
    canvas_w = max(width, 64)
    canvas_h = max(int(round(canvas_w / aspect)), 64)
    if canvas_h < height:
        canvas_h = height
        canvas_w = max(int(round(canvas_h * aspect)), 64)
    scale = min((canvas_w * 0.86) / width, (canvas_h * 0.86) / height, 1.0)
    resized = rgba.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS)
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (255, 255, 255, 255))
    offset = ((canvas_w - resized.width) // 2, (canvas_h - resized.height) // 2)
    canvas.alpha_composite(resized, offset)
    cutout = canvas.convert("RGB")

    paths = {}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        cutout_path = os.path.join(out_dir, "reference_cutout.jpg")
        crop_path = os.path.join(out_dir, "reference_crop.jpg")
        cutout.save(cutout_path, quality=94)
        crop.save(crop_path, quality=94)
        paths = {"cutout": cutout_path, "crop": crop_path}
    return {
        "cutout": cutout,
        "crop": crop,
        "bbox_xyxy": [int(x0), int(y0), int(x1), int(y1)],
        "aspect": float(canvas.width) / float(canvas.height),
        "paths": paths,
    }


def _object_bbox_from_white(image_rgb):
    """Detect the object silhouette on a near-white background."""
    array = np.asarray(image_rgb, dtype=np.int16)
    distance = 255 - array.min(axis=2)
    foreground = distance > 28
    # Ignore tiny specks and a few background gradients near the border.
    ys, xs = np.where(foreground)
    if len(xs) < 32:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1, foreground


class SeedreamFrontView:
    """Small client for Ark's OpenAI-compatible image generation endpoint."""

    def __init__(self, api_key=None, base_url=None, model=None, size="2K",
                 watermark=False, timeout=300, max_attempts=3, output_quality=94,
                 candidate_count=3):
        load_dotenv()
        self.api_key = api_key or os.environ.get("ARK_API_KEY")
        self.base_url = (base_url or os.environ.get(
            "ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/plan/v3/images/generations"
        )).rstrip("/")
        self.model = model or os.environ.get("ARK_IMAGE_MODEL", DEFAULT_IMAGE_MODEL)
        self.size = size
        self.watermark = bool(watermark)
        self.timeout = timeout
        self.max_attempts = max(1, int(max_attempts))
        self.candidate_count = max(1, int(candidate_count))
        self.output_quality = output_quality
        if not self.api_key:
            raise RuntimeError("ARK_API_KEY is missing; set it in .env or the environment")

    def _generation_url(self):
        if self.base_url.endswith("/images/generations"):
            return self.base_url
        return f"{self.base_url}/images/generations"

    def _download_image(self, url):
        last_error = None
        for attempt in range(self.max_attempts):
            try:
                response = requests.get(url, timeout=min(self.timeout, 90))
                response.raise_for_status()
                with Image.open(io.BytesIO(response.content)) as decoded:
                    decoded.verify()
                return response.content
            except OSError as error:
                response = getattr(error, "response", None)
                last_error = response.status_code if response is not None else type(error).__name__
                if response is not None and 400 <= response.status_code < 500 and response.status_code != 429:
                    break
                if attempt + 1 < self.max_attempts:
                    time.sleep(2 ** attempt)
        raise OSError(f"Seedream image download failed ({last_error})")

    def _request(self, prompt, images, mime="image/jpeg"):
        """Send one multi-image generation request.

        Args:
            prompt: text prompt describing the desired front view.
            images: list of encoded image byte strings, in prompt order.
        """
        if not images:
            raise ValueError("Seedream request needs at least one input image")
        payload = {
            "model": self.model,
            "prompt": prompt,
            "size": self.size,
            "response_format": "b64_json",
            "watermark": self.watermark,
            "image": [
                f"data:{mime};base64," + base64.b64encode(image_bytes).decode("ascii")
                for image_bytes in images
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_error = None
        for attempt in range(self.max_attempts):
            response = None
            try:
                response = requests.post(
                    self._generation_url(),
                    headers=headers, json=payload, timeout=self.timeout,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:400]}")
                if (response.status_code in (400, 422) and payload["response_format"] == "b64_json"
                        and "response_format" in response.text.lower()):
                    payload["response_format"] = "url"
                    last_error = "Seedream endpoint requested URL output"
                    continue
                response.raise_for_status()
                body = response.json()
                item = body["data"][0]
                image = (base64.b64decode(item.pop("b64_json"), validate=True)
                         if item.get("b64_json") else self._download_image(item["url"]))
                with Image.open(io.BytesIO(image)) as decoded:
                    decoded.verify()
                return image, body
            except (OSError, KeyError, IndexError, TypeError, ValueError, RuntimeError) as exc:
                last_error = exc
                if (isinstance(exc, requests.HTTPError) and response is not None and exc.response is response
                        and 400 <= response.status_code < 500):
                    break
                if attempt + 1 < self.max_attempts:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Seedream front-view request failed: {last_error}")

    @staticmethod
    def _save_image_bytes(image_bytes, path):
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image.save(path, quality=94)
        return image

    @staticmethod
    def _file_sha256(path):
        digest = hashlib.sha256()
        with open(path, "rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _read_json(path):
        try:
            with open(path) as file:
                value = json.load(file)
            return value if isinstance(value, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def _cache_matches(self, metadata, category, input_sha256, *, allow_partial=False):
        if not isinstance(metadata, dict) or metadata.get("candidate_schema") != CANDIDATE_SCHEMA:
            return False
        expected = {
            "category": category, "model": self.model, "input_mode": INPUT_MODE,
            "prompt_digest": PROMPT_DIGEST, "candidate_count": self.candidate_count,
            "input_sha256": input_sha256, "size": self.size, "watermark": self.watermark,
        }
        if any(metadata.get(key) != value for key, value in expected.items()):
            return False
        candidates = metadata.get("candidates") or []
        if not isinstance(candidates, list) or not len(candidates) <= self.candidate_count:
            return False
        if not allow_partial and len(candidates) != self.candidate_count:
            return False
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                return False
            path = candidate.get("path")
            if (
                candidate.get("candidate_id") != f"candidate_{index}"
                or not path or not os.path.isfile(path)
                or self._file_sha256(path) != candidate.get("sha256")
            ):
                return False
            try:
                with Image.open(path) as image:
                    image.verify()
            except (OSError, ValueError):
                return False
        return True

    def generate_candidates(self, category, reference, out_dir):
        """Generate exactly the configured number of candidates without selecting one.

        Every request uses the same two input images and the same occlusion-completion
        prompt. Transport retries belong to ``_request``; appearance and aspect never
        trigger extra aesthetic candidates. The modeler makes the final choice.
        """
        out_dir = os.path.abspath(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        cutout = reference["cutout"]
        cutout_path = os.path.abspath(reference["paths"].get("cutout") or os.path.join(out_dir, "reference_cutout.jpg"))
        reference_crop = reference.get("crop")
        crop_path = os.path.abspath((reference.get("paths") or {}).get("crop") or os.path.join(out_dir, "reference_crop.jpg"))
        if not os.path.isfile(cutout_path):
            cutout.save(cutout_path, quality=94)
        if reference_crop is not None and not os.path.isfile(crop_path):
            reference_crop.save(crop_path, quality=94)
        source_images = [("cutout", cutout)]
        if reference_crop is not None:
            source_images.append(("reference_crop", reference_crop))
        image_bytes_list = []
        input_digest = hashlib.sha256()
        for name, source_image in source_images:
            buffer = io.BytesIO()
            source_image.save(buffer, format="JPEG", quality=94)
            encoded = buffer.getvalue()
            image_bytes_list.append(encoded)
            input_digest.update(name.encode("utf-8"))
            input_digest.update(hashlib.sha256(encoded).digest())
        input_sha256 = input_digest.hexdigest()
        manifest_path = os.path.join(out_dir, "front_view_candidates.json")
        cached = self._read_json(manifest_path)
        if self._cache_matches(cached, category, input_sha256):
            print(f"[FrontView] {category}: reusing {self.candidate_count} candidates")
            return {
                "candidates": cached["candidates"], "metadata": cached,
                "meta_path": manifest_path, "input_mode": INPUT_MODE, "cached": True,
            }

        prompt = PROMPT.format(category=category)
        records = []
        if self._cache_matches(cached, category, input_sha256, allow_partial=True):
            records = list(cached.get("candidates") or [])
        metadata = {
            "candidate_schema": CANDIDATE_SCHEMA,
            "model": self.model, "base_url": self.base_url, "category": category,
            "size": self.size, "watermark": self.watermark,
            "input_mode": INPUT_MODE, "prompt_digest": PROMPT_DIGEST,
            "base_prompt": prompt, "candidate_count": self.candidate_count,
            "input_sha256": input_sha256,
            "input_images": {
                "order": [name for name, _ in source_images],
                "cutout": cutout_path, "reference_crop": crop_path if reference_crop is not None else None,
            },
            "reference_cutout": cutout_path,
            "reference_crop": crop_path if reference_crop is not None else None,
            "candidates": records, "attempts": records,
        }
        for index in range(len(records), self.candidate_count):
            started = time.time()
            image_bytes_out, _ = self._request(prompt, image_bytes_list)
            raw_path = os.path.join(out_dir, f"front_view_candidate_{index}.png")
            image = self._save_image_bytes(image_bytes_out, raw_path)
            bbox = _object_bbox_from_white(image)
            width, height = image.size
            fill = 0.0
            if bbox is not None:
                x0, y0, x1, y1, _ = bbox
                fill = ((x1 - x0) * (y1 - y0)) / float(width * height)
            records.append({
                "candidate_id": f"candidate_{index}", "attempt": index,
                "path": raw_path, "raw_path": raw_path, "prompt": prompt,
                "elapsed_seconds": round(time.time() - started, 2),
                "image_size": [width, height],
                "object_bbox": None if bbox is None else [int(v) for v in bbox[:4]],
                "fill": round(float(fill), 3),
                "sha256": self._file_sha256(raw_path),
            })
            temporary = manifest_path + ".tmp"
            with open(temporary, "w") as file:
                json.dump(metadata, file, indent=2, ensure_ascii=False)
            os.replace(temporary, manifest_path)
        return {
            "candidates": records, "metadata": metadata, "meta_path": manifest_path,
            "input_mode": INPUT_MODE, "cached": False,
        }

    def select_candidate(self, generation, selection, selection_path):
        """Validate the modeler's evidence-backed choice and write the selected view."""
        if not isinstance(selection, dict):
            raise ValueError("front_view_selection.json must contain a JSON object")
        candidates = generation["candidates"]
        by_id = {candidate["candidate_id"]: candidate for candidate in candidates}
        selected_id = selection.get("candidate_id")
        if selected_id not in by_id:
            raise ValueError(f"Unknown front-view candidate: {selected_id}")
        if not isinstance(selection.get("rationale"), str) or not selection["rationale"].strip():
            raise ValueError("Front-view selection needs a visual rationale")
        evidence = selection.get("evidence")
        if not isinstance(evidence, list) or not all(isinstance(path, str) for path in evidence):
            raise ValueError("Front-view selection needs an evidence path list")
        out_dir = os.path.dirname(generation["meta_path"])
        observed = {
            os.path.realpath(path if os.path.isabs(path) else os.path.join(out_dir, path))
            for path in evidence
        }
        inputs = generation["metadata"]["input_images"]
        required = [candidate["path"] for candidate in candidates] + [inputs["cutout"]]
        if inputs.get("reference_crop"):
            required.append(inputs["reference_crop"])
        missing = [path for path in required if os.path.realpath(path) not in observed]
        if missing:
            raise ValueError(f"Selection does not cite every candidate and original reference: {missing}")
        chosen = by_id[selected_id]
        if self._file_sha256(chosen["path"]) != chosen["sha256"]:
            raise ValueError("Selected front-view candidate hash differs from its manifest")
        front_path = os.path.join(out_dir, "front_view.png")
        with Image.open(chosen["path"]) as image:
            image.convert("RGB").save(front_path)
        meta_path = os.path.join(out_dir, "front_view_meta.json")
        metadata = dict(generation["metadata"])
        metadata.update({
            "front_view": front_path, "front_view_raw": chosen["path"],
            "selected_candidate_id": selected_id,
            "chosen_attempt": candidates.index(chosen),
            "selection": selection, "selection_path": os.path.abspath(selection_path),
            "selection_sha256": self._file_sha256(selection_path),
            "candidate_manifest": generation["meta_path"],
            "candidate_manifest_sha256": self._file_sha256(generation["meta_path"]),
        })
        with open(meta_path, "w") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)
        return {
            **generation, "path": front_path, "raw_path": chosen["path"],
            "meta_path": meta_path, "metadata": metadata, "selection": selection,
            "aspect_error": None, "fill": chosen["fill"],
        }

    def selected_from_cache(self, generation):
        """Return a selected view only when all candidate and selection hashes match."""
        meta_path = os.path.join(os.path.dirname(generation["meta_path"]), "front_view_meta.json")
        metadata = self._read_json(meta_path)
        if not self._cache_matches(metadata, generation["metadata"]["category"], generation["metadata"]["input_sha256"]):
            return None
        if metadata.get("candidate_manifest_sha256") != self._file_sha256(generation["meta_path"]):
            return None
        selection_path = metadata.get("selection_path")
        if (
            not selection_path or not os.path.isfile(selection_path)
            or self._file_sha256(selection_path) != metadata.get("selection_sha256")
        ):
            return None
        selected_id = metadata.get("selected_candidate_id")
        selected = next((item for item in generation["candidates"] if item["candidate_id"] == selected_id), None)
        if selected is None or not os.path.isfile(metadata.get("front_view", "")):
            return None
        if self._file_sha256(metadata["front_view"]) != selected["sha256"]:
            return None
        return {
            **generation, "path": metadata["front_view"], "raw_path": selected["path"],
            "meta_path": meta_path, "metadata": metadata,
            "selection": metadata.get("selection"), "aspect_error": None,
            "fill": selected["fill"],
        }
