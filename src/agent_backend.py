"""Provider selection for multimodal JSON calls and local agent jobs."""

import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.deepseek_client import DeepSeekClient
from src.replacement.dsh_runner import DshRunner


CODEX_MODEL = "gpt-6.2-sol"
CODEX_REASONING = "xhigh"
EVIDENCE_SERVER = "vid2scene_evidence"


def _object(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _enum(*values):
    return {"type": "string", "enum": list(values)}


def _array(items):
    return {"type": "array", "items": items}


_STRING = {"type": "string"}
_NULLABLE_STRING = {"type": ["string", "null"]}
_NUM = {"type": "number"}
_BOOL = {"type": "boolean"}
SCHEMAS = {
    "discovery": _object(new_categories=_array(_STRING)),
    "relation": _object(
        instance_id=_STRING,
        relationship=_enum("supported_by_floor", "attached_to_wall", "embedded_in_wall",
                           "supported_by_other_objects", "attached_to_other_objects",
                           "hanging_from_ceiling", "unknown", "none"),
        support_instance_id=_NULLABLE_STRING, support_component_id=_NULLABLE_STRING, confidence=_NUM,
        secondary_contacts=_array(_object(
            type=_enum("touching", "leans_against"), target_instance_id=_STRING,
            target_component_id=_NULLABLE_STRING, reason=_STRING,
        )),
    ),
    "instance_review": _object(
        instance_id=_STRING, category=_STRING,
        finding=_enum("object", "category_mismatch", "uncertain", "false_detection", "object_fragment"),
        observed_category=_NULLABLE_STRING, retained_instance_id=_NULLABLE_STRING,
        observation=_STRING, reason=_STRING, confidence=_NUM, evidence=_array(_STRING),
    ),
    "critic": _object(
        instance_id=_STRING, severity={"type": "integer"},
        issues=_array(_object(code=_STRING, description=_STRING)),
        recommended_action=_enum("none", "rebuild_asset", "rebuild_asset_with_depth",
                                 "segmentation_review", "transform_review"),
        confidence=_NUM, observation=_STRING,
    ),
    "verifier": _object(
        decision=_enum("accept", "reject"), overall=_enum("better", "worse", "unchanged"),
        shape_improved=_BOOL, material_improved=_BOOL, placement_improved=_BOOL, structure_ok=_BOOL,
        observation=_STRING, remaining_issues=_array(_STRING),
    ),
    "room_material_review": _object(choices=_array(_object(
        surface=_STRING, variant={"type": "integer"}, reason=_STRING,
    ))),
}
SCHEMAS["swarm_critic"] = _object(**SCHEMAS["critic"]["properties"],
                                handoff=_object(to=_enum("evidence", "planner", "modeler", "removal", "stop"),
                                                reason=_STRING))


def _event_summary(events_path, job_dir, evidence_manifest):
    info = {"usage": {"inputTokens": 0, "outputTokens": 0, "cacheReadTokens": 0},
            "tool_calls": 0, "tool_errors": 0, "session_id": None, "final_reason": None}
    read_paths = set()
    with events_path.open() as events:
        for line in events:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            if kind == "thread.started":
                info["session_id"] = event.get("thread_id")
            elif kind == "turn.completed":
                usage = event.get("usage") or {}
                for target, source in (("inputTokens", "input_tokens"), ("outputTokens", "output_tokens"),
                                       ("cacheReadTokens", "cached_input_tokens"),
                                       ("reasoningTokens", "reasoning_output_tokens")):
                    info["usage"][target] = int(usage.get(source) or 0)
                info["final_reason"] = {"kind": "completed"}
            elif kind in {"turn.failed", "error"}:
                error = event.get("error") or {"message": event.get("message", "")}
                info["final_reason"] = {"kind": "failed", "error": error}
            elif kind == "item.completed":
                item = event.get("item") or {}
                if item.get("type") in {"command_execution", "mcp_tool_call", "file_change"}:
                    info["tool_calls"] += 1
                    if item.get("status") != "completed" or item.get("exit_code") not in (None, 0) or item.get("error"):
                        info["tool_errors"] += 1
                        continue
                if (item.get("type") == "mcp_tool_call" and item.get("server") == EVIDENCE_SERVER
                        and item.get("tool") == "read_image"):
                    path = (item.get("arguments") or {}).get("file_path")
                    content = (item.get("result") or {}).get("content") or []
                    if isinstance(path, str):
                        resolved = str((job_dir / path).resolve())
                        expected = evidence_manifest.get(resolved)
                        if (expected and any(block.get("type") == "image" for block in content)
                                and any(block.get("text") == f"Evidence image sha256={expected}"
                                        for block in content if block.get("type") == "text")):
                            read_paths.add(resolved)
    info["evidence_reads"] = sorted(read_paths)
    return info


class CodexRunner:
    backend = "codex"
    model = CODEX_MODEL
    reasoning_effort = CODEX_REASONING

    def __init__(self, codex_bin="codex", timeout=900, *, readonly=False):
        executable = shutil.which(codex_bin)
        if not executable:
            raise RuntimeError(f"Codex executable not found: {codex_bin}")
        self.executable = str(Path(executable).absolute())
        self.timeout = float(timeout)
        self.readonly = readonly

    def run(self, job_dir, prompt, tag="codex", *, images=(), schema=None, read_evidence=(), output_dir=None):
        job_dir = Path(job_dir).resolve()
        out_dir = Path(output_dir).resolve() if output_dir is not None else job_dir / f"{tag}_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        final_path = out_dir / "final.txt"
        final_path.unlink(missing_ok=True)
        events_path = out_dir / "events.jsonl"
        stderr_path = out_dir / "stderr.log"
        prompt_path = out_dir / "prompt.txt"
        argv = [
            self.executable, "exec", "-C", str(job_dir), "--skip-git-repo-check",
            "--ignore-user-config", "--ephemeral", "--sandbox",
            "read-only" if self.readonly else "workspace-write",
            "-m", self.model, "-c", f'model_reasoning_effort="{self.reasoning_effort}"',
            "-c", 'approval_policy="never"',
            "-c", 'shell_environment_policy.exclude=["OPENAI_API_KEY", "CODEX_API_KEY"]',
            "--json", "-o", str(final_path),
        ]
        if schema is not None:
            schema_path = out_dir / "schema.json"
            schema_path.write_text(json.dumps(schema))
            argv.extend(["--output-schema", str(schema_path)])
        for image in images:
            argv.extend(["--image", str(Path(image).resolve())])
        evidence_manifest = {}
        if read_evidence:
            for path in read_evidence:
                if path:
                    original = Path(path).resolve()
                    evidence_manifest[str(original)] = hashlib.sha256(original.read_bytes()).hexdigest()
            manifest_path = out_dir / "evidence_manifest.json"
            manifest_path.write_text(json.dumps({"job_dir": str(job_dir), "images": evidence_manifest}, indent=2))
            tool_module = Path(__file__).resolve().parent / "replacement" / "codex_image_evidence.py"
            prefix = f"mcp_servers.{EVIDENCE_SERVER}"
            argv.extend(["-c", f"{prefix}.command={json.dumps(sys.executable)}",
                         "-c", f"{prefix}.args={json.dumps([str(tool_module), str(manifest_path)])}",
                         "-c", f'{prefix}.tools.read_image.approval_mode="writes"',
                         "-c", f"{prefix}.required=true"])
            prompt = prompt.replace("read_image", f"mcp__{EVIDENCE_SERVER}__read_image")
        else:
            prompt = re.sub(r"\bread_image\b", "view_image", prompt)
        argv.append("-")
        prompt_path.write_text(prompt)
        started = time.monotonic()
        timed_out = False
        env = {key: value for key, value in os.environ.items()
               if key not in {"ARK_API_KEY", "DEEPSEEK_API_KEY"}}
        with events_path.open("w") as events, stderr_path.open("w") as stderr:
            process = subprocess.Popen(argv, cwd=job_dir, stdin=subprocess.PIPE, stdout=events, stderr=stderr,
                                       env=env, text=True, start_new_session=True)
            try:
                process.communicate(prompt, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
        result = _event_summary(events_path, job_dir, evidence_manifest)
        if timed_out:
            result["final_reason"] = {"kind": "timed_out"}
        result.update(
            backend=self.backend, model=self.model, reasoning_effort=self.reasoning_effort, argv=argv,
            job_dir=str(job_dir), output_dir=str(out_dir), prompt_path=str(prompt_path),
            events_path=str(events_path), stderr_path=str(stderr_path), final_message_path=str(final_path),
            returncode=process.returncode, timed_out=timed_out,
            elapsed_seconds=round(time.monotonic() - started, 2),
            completed=(not timed_out and process.returncode == 0 and final_path.is_file()
                       and (result["final_reason"] or {}).get("kind") == "completed"),
            final_text=final_path.read_text()[:8000] if final_path.is_file() else "",
        )
        (out_dir / "meta.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"[Codex] {job_dir.name}/{tag}: completed={result['completed']} "
              f"rc={result['returncode']} tools={result['tool_calls']} {result['elapsed_seconds']}s", flush=True)
        return result


class CodexJsonClient:
    backend = "codex"

    def __init__(self, log_dir, codex_bin="codex", timeout=300, max_retries=3):
        self.log_dir = Path(log_dir).resolve()
        self.runner = CodexRunner(codex_bin, timeout, readonly=True)
        self.max_retries = max_retries

    def complete_json(self, system_prompt, user_prompt, images=None, max_tokens=4096, *, task):
        schema = SCHEMAS[task]
        prompt = (f"{system_prompt}\n\n{user_prompt}\n"
                  f"Return one JSON object matching the supplied schema within {max_tokens} tokens.")
        pixels = []
        for image in images or []:
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image.astype(np.uint8))
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=92)
            pixels.append(buffer.getvalue())
        identity = json.dumps([CODEX_MODEL, CODEX_REASONING, schema, prompt,
                               [hashlib.sha256(image).hexdigest() for image in pixels]], sort_keys=True)
        key = hashlib.sha256(identity.encode()).hexdigest()[:24]
        directory = self.log_dir / f"{task}_{key}"
        directory.mkdir(parents=True, exist_ok=True)
        cache = directory / "response.json"
        if cache.is_file():
            return json.loads(cache.read_text())
        paths = []
        for index, image in enumerate(pixels):
            path = directory / f"evidence_{index}.jpg"
            path.write_bytes(image)
            paths.append(path)
        last_error = None
        for attempt in range(self.max_retries):
            result = self.runner.run(directory, prompt, tag=f"attempt{attempt}", images=paths, schema=schema)
            if result["completed"]:
                try:
                    response = json.loads(Path(result["final_message_path"]).read_text())
                    if not isinstance(response, dict):
                        raise ValueError("Expected a JSON object")
                    temporary = cache.with_suffix(".tmp")
                    temporary.write_text(json.dumps(response, ensure_ascii=False))
                    temporary.replace(cache)
                    return response
                except (ValueError, OSError) as error:
                    last_error = error
            else:
                last_error = f"{result['final_reason']} ({result['stderr_path']})"
            if attempt + 1 < self.max_retries:
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Codex {task} failed: {last_error}")


def make_runner(backend, *, dsh_bin="dsh", codex_bin="codex", permission_mode="workspace-write",
                reasoning_effort="low", timeout=900, extra_add_dirs=()):
    if backend == "codex":
        return CodexRunner(codex_bin, timeout)
    if backend != "deepseek":
        raise ValueError(f"Unknown agent backend: {backend}")
    return DshRunner(dsh_bin, permission_mode, reasoning_effort, timeout, extra_add_dirs)


def make_json_client(backend, log_dir, *, codex_bin="codex", timeout=300, max_retries=3):
    if backend == "codex":
        return CodexJsonClient(log_dir, codex_bin, timeout, max_retries)
    if backend != "deepseek":
        raise ValueError(f"Unknown agent backend: {backend}")
    return DeepSeekClient(timeout=timeout, max_retries=max_retries)


def add_backend_arguments(parser):
    parser.add_argument("--agent_backend", "--agent-backend", choices=["deepseek", "codex"], default="deepseek",
                        help="Multimodal JSON and agent backend. Codex uses GPT-6.2 Sol with xhigh reasoning.")
    parser.add_argument("--codex_bin", "--codex-bin", default="codex", help="Codex CLI executable")
