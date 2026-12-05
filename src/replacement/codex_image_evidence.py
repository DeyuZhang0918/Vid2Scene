"""Read-only MCP image tool for one Vid2Scene modeling attempt."""

import base64
import hashlib
import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps


TOOL = {
    "name": "read_image",
    "description": "Inspect one required candidate or captured reference image from this job's evidence list.",
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
    "inputSchema": {
        "type": "object", "properties": {"file_path": {"type": "string"}},
        "required": ["file_path"], "additionalProperties": False,
    },
}


def main():
    manifest_path = Path(sys.argv[1])
    manifest = json.loads(manifest_path.read_text())
    evidence = manifest["images"]
    for line in sys.stdin:
        message = json.loads(line)
        if "id" not in message:
            continue
        method = message.get("method")
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        if method == "initialize":
            result = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "vid2scene_evidence", "version": "1.0"},
            }
        elif method == "tools/list":
            result = {"tools": [TOOL]}
        elif method == "tools/call":
            try:
                params = message["params"]
                if params["name"] != TOOL["name"]:
                    raise ValueError("Unknown tool")
                requested = Path(params["arguments"]["file_path"])
                path = (Path(manifest["job_dir"]) / requested).resolve()
                expected = evidence[str(path)]
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                if digest != expected:
                    raise ValueError("The evidence image changed")
                with Image.open(io.BytesIO(raw)) as original:
                    image = ImageOps.exif_transpose(original).convert("RGB")
                    image.thumbnail((1600, 1600), Image.LANCZOS)
                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG", quality=90)
                result = {"content": [
                    {"type": "text", "text": f"Evidence image sha256={digest}"},
                    {"type": "image", "mimeType": "image/jpeg",
                     "data": base64.b64encode(buffer.getvalue()).decode("ascii")},
                ]}
            except (KeyError, TypeError, ValueError, OSError):
                result = {"isError": True, "content": [
                    {"type": "text", "text": "Use the unchanged path of an image listed in the task."},
                ]}
        elif method == "ping":
            result = {}
        else:
            reply["error"] = {"code": -32601, "message": "Method not found"}
            print(json.dumps(reply), flush=True)
            continue
        reply["result"] = result
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
