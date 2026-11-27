"""Run one DeepSeek Harness (DSH) headless task for a replacement job.

The harness itself is an external CLI (``dsh``).  This module owns everything
around it: a clean child environment, the per-job permission setup, prompt and
event logs, timeouts, and parsing of the NDJSON event stream.

Important facts verified on this workstation:
* DSH reads the DeepSeek Messages API, so its ``DEEPSEEK_BASE_URL`` must be the
  Anthropic-compatible root ``https://api.deepseek.com/anthropic``.  The
  project ``.env`` value (``https://api.deepseek.com``) is for the OpenAI-style
  client used by ``src/deepseek_client.py`` and would return HTTP 404.
* Headless runs must not have their cwd inside a directory whose ``.env`` sets
  ``DEEPSEEK_BASE_URL``; we therefore run from the per-job directory and inject
  the credentials through the child environment.
* A tool failure inside the agent does not necessarily change the process exit
  code, so callers must validate the produced artifacts themselves.
"""

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from dotenv import load_dotenv


DEFAULT_DSH_BIN = "dsh"
DSH_ANTHROPIC_BASE_URL = "https://api.deepseek.com/anthropic"

REASONING_PATCH = """- id: llm-deepseek
  config:
    reasoningEffort: {effort}
"""


def find_dsh(dsh_bin=None):
    if dsh_bin:
        return dsh_bin
    found = shutil.which("dsh")
    if found:
        return found
    for candidate in (
        os.path.expanduser("~/.local/node/bin/dsh"),
        "/home/deyuzhang/.local/node/bin/dsh",
    ):
        if os.path.isfile(candidate):
            return candidate
    raise RuntimeError("dsh executable not found; pass --dsh_bin")


def _load_secrets():
    load_dotenv()
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key or api_key == "sk-your-key-here":
        raise RuntimeError("DEEPSEEK_API_KEY is missing; set it in .env or the environment")
    return api_key


class DshRunner:
    """One DSH headless invocation inside a prepared job directory."""

    def __init__(self, dsh_bin=None, permission_mode="workspace-write",
                 reasoning_effort="low", timeout=900, extra_add_dirs=()):
        self.dsh_bin = find_dsh(dsh_bin)
        self.permission_mode = permission_mode
        self.reasoning_effort = reasoning_effort
        self.timeout = float(timeout)
        self.extra_add_dirs = [str(Path(p).resolve()) for p in extra_add_dirs]

    def _child_env(self):
        env = dict(os.environ)
        env["DEEPSEEK_API_KEY"] = _load_secrets()
        env["DEEPSEEK_BASE_URL"] = DSH_ANTHROPIC_BASE_URL
        # Do not inherit a DSH profile or session from the supervising process.
        for key in ("DSH_PROFILE", "DSH_SESSION_ID", "DSH_PERMISSION_MODE"):
            env.pop(key, None)
        env.setdefault("DSH_TELEMETRY_DISABLED", "1")
        return env

    def _write_patch(self, job_dir):
        if not self.reasoning_effort:
            return None
        patch = Path(job_dir) / "dsh_reasoning.yml"
        patch.write_text(REASONING_PATCH.format(effort=self.reasoning_effort))
        return patch

    def run(self, job_dir, prompt, tag="dsh", session_id=None, timeout=None):
        """Run one task and return a structured result (never raises on agent failure)."""
        job_dir = Path(job_dir).resolve()
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = job_dir / f"{tag}_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = out_dir / "prompt.txt"
        prompt_path.write_text(prompt)
        events_path = out_dir / "events.jsonl"
        stderr_path = out_dir / "stderr.log"
        meta_path = out_dir / "meta.json"
        patch_path = self._write_patch(out_dir)

        # Launcher flags (--patch) must precede the first app-owned flag;
        # otherwise the launcher passes everything after that flag to the app.
        argv = [self.dsh_bin, "headless"]
        if patch_path is not None:
            argv.extend(["--patch", str(patch_path)])
        argv.extend([
            "--json",
            "--approval-policy", "never",
            "--permission-mode", self.permission_mode,
            "--add-dir", str(job_dir),
            "--add-dir", str(out_dir),
        ])
        for extra in self.extra_add_dirs:
            argv.extend(["--add-dir", extra])
        if session_id:
            argv.extend(["--session-id", session_id])
        argv.append("-")

        started = time.time()
        timed_out = False
        with open(events_path, "w") as events_file, open(stderr_path, "w") as stderr_file:
            process = subprocess.Popen(
                argv,
                cwd=str(job_dir),
                env=self._child_env(),
                stdin=subprocess.PIPE,
                stdout=events_file,
                stderr=stderr_file,
                text=True,
                start_new_session=True,
            )
            try:
                process.communicate(prompt, timeout=timeout or self.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
        elapsed = time.time() - started

        session = None
        final = None
        usage = {"inputTokens": 0, "outputTokens": 0, "cacheReadTokens": 0}
        tool_calls = 0
        tool_errors = 0
        try:
            with open(events_path) as events_file:
                for line in events_file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    kind = event.get("type")
                    if kind == "session":
                        session = event.get("sessionId")
                    elif kind == "tool_call":
                        tool_calls += 1
                    elif kind == "tool_result":
                        if event.get("error") or event.get("status") not in (None, "completed"):
                            tool_errors += 1
                    elif kind == "status":
                        data = event.get("usage")
                        if isinstance(data, dict):
                            for key in usage:
                                usage[key] += int(data.get(key, 0) or 0)
                    elif kind == "final":
                        final = event
        except OSError:
            pass

        final_reason = (final or {}).get("reason")
        completed = bool(
            final_reason
            and final_reason.get("kind") == "completed"
            and process.returncode == 0
            and not timed_out
        )
        result = {
            "argv": argv,
            "job_dir": str(job_dir),
            "output_dir": str(out_dir),
            "prompt_path": str(prompt_path),
            "events_path": str(events_path),
            "stderr_path": str(stderr_path),
            "session_id": session,
            "returncode": process.returncode,
            "timed_out": timed_out,
            "elapsed_seconds": round(elapsed, 2),
            "completed": completed,
            "final_reason": final_reason,
            "final_text": ((final or {}).get("text") or "")[:8000],
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "usage": usage,
        }
        meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(
            f"[DSH] {job_dir.name}/{tag}: rc={result['returncode']} "
            f"completed={completed} timed_out={timed_out} "
            f"tool_calls={tool_calls} elapsed={result['elapsed_seconds']}s"
        )
        return result
