"""Versioned binary delivery over RunPod's JSON stream; no geometry processing."""
import base64
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import uuid

try:
    from .job_protocol import sha256_file, identifier
except ImportError:
    from job_protocol import sha256_file, identifier

TRANSPORT = "runpod_queue_stream"
DRIVE_TRANSPORT = "runpod_queue_drive"
CHUNK = 600 * 1024
MAX_INPUT = 7_000_000
MAX_FILE = 2 * 1024**3
FILES = {"mesh.glb", "device-memory.json", "performance-timing.json",
         "diagnostics.zip", "transport-test.bin"}
HEX = re.compile(r"[0-9a-f]{64}")

def digest(data):
    return hashlib.sha256(data).hexdigest()

def file_info(path):
    path = Path(path)
    size = path.stat().st_size
    if path.name not in FILES or not 0 <= size <= MAX_FILE:
        raise ValueError("Unsupported stream file or size")
    return {"name": path.name, "bytes": size, "sha256": sha256_file(path),
            "chunks": (size + CHUNK - 1) // CHUNK}

def validate_info(info):
    if (not isinstance(info, dict) or set(info) != {"name", "bytes", "sha256", "chunks"}
            or info["name"] not in FILES or type(info["bytes"]) is not int
            or not 0 <= info["bytes"] <= MAX_FILE
            or not HEX.fullmatch(str(info["sha256"]))
            or type(info["chunks"]) is not int
            or info["chunks"] != (info["bytes"] + CHUNK - 1) // CHUNK):
        raise ValueError("Invalid stream file metadata")
    return info

def frames(path, info, job_id, attempt):
    with Path(path).open("rb") as stream:
        for index in range(info["chunks"]):
            data = stream.read(CHUNK)
            yield {"v": 1, "kind": "chunk", "job": job_id, "attempt": attempt,
                   "file": info, "index": index, "sha256": digest(data),
                   "data": base64.b64encode(data).decode("ascii")}

def atomic_bytes(path, data):
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

class Receiver:
    """Persist individual verified chunks, tolerate identical repeats, reject mixing attempts."""
    def __init__(self, directory, job_id):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.job = identifier(job_id)
        self.parts = self.root / ".stream-parts"
        self.parts.mkdir(exist_ok=True)
        self.attempt_file = self.parts / "attempt"
        self.final_file = self.parts / "final.json"

    def accept(self, frame):
        import json
        if not isinstance(frame, dict) or frame.get("v") != 1 or frame.get("job") != self.job:
            raise ValueError("Stream frame identity mismatch")
        attempt = identifier(frame.get("attempt"))
        if self.attempt_file.exists():
            if self.attempt_file.read_text() != attempt:
                raise ValueError("Stream attempt changed; refusing to mix different generations")
        else:
            atomic_bytes(self.attempt_file, attempt.encode())
        if frame.get("kind") == "final":
            infos = frame.get("files")
            if not isinstance(infos, list) or len(infos) > len(FILES):
                raise ValueError("Invalid final file list")
            names = [validate_info(x)["name"] for x in infos]
            if len(names) != len(set(names)) or not isinstance(frame.get("result"), dict):
                raise ValueError("Invalid final manifest")
            data = json.dumps(frame, sort_keys=True, allow_nan=False).encode()
            if self.final_file.exists() and self.final_file.read_bytes() != data:
                raise ValueError("Conflicting final frames")
            atomic_bytes(self.final_file, data)
            return
        if frame.get("kind") != "chunk":
            raise ValueError("Unknown stream frame")
        info = validate_info(frame.get("file"))
        index = frame.get("index")
        if type(index) is not int or not 0 <= index < info["chunks"]:
            raise ValueError("Invalid chunk index")
        encoded = frame.get("data")
        if not isinstance(encoded, str) or len(encoded) > 4 * ((CHUNK + 2) // 3):
            raise ValueError("Invalid chunk encoding size")
        data = base64.b64decode(encoded, validate=True)
        if (len(data) != min(CHUNK, info["bytes"] - index * CHUNK)
                or digest(data) != frame.get("sha256")):
            raise ValueError("Corrupt stream chunk")
        folder = self.parts / info["name"]
        folder.mkdir(exist_ok=True)
        meta = folder / "meta.json"
        payload = json.dumps(info, sort_keys=True).encode()
        if meta.exists() and meta.read_bytes() != payload:
            raise ValueError("Conflicting file metadata")
        if not meta.exists():
            atomic_bytes(meta, payload)
        target = folder / str(index)
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError("Conflicting duplicate stream chunk")
        else:
            atomic_bytes(target, data)

    def final(self):
        import json
        if not self.final_file.exists():
            return None
        return json.loads(self.final_file.read_text())

    def ready(self, final):
        for info in final["files"]:
            folder = self.parts / info["name"]
            if any(not (folder / str(i)).is_file() for i in range(info["chunks"])):
                return False
        return True

    def assemble(self, final):
        import json
        if not self.ready(final):
            raise ValueError("Missing stream chunks")
        for info in final["files"]:
            folder = self.parts / info["name"]
            if info["chunks"] and json.loads((folder / "meta.json").read_text()) != info:
                raise ValueError("Final metadata mismatch")
            path = self.root / info["name"]
            partial = path.with_name("." + path.name + ".partial")
            with partial.open("wb") as out:
                for i in range(info["chunks"]):
                    with (folder / str(i)).open("rb") as inp:
                        shutil.copyfileobj(inp, out)
                out.flush()
                os.fsync(out.fileno())
            if partial.stat().st_size != info["bytes"] or sha256_file(partial) != info["sha256"]:
                raise ValueError("Final file checksum mismatch")
            os.replace(partial, path)
        return final["result"]
