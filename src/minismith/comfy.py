"""Minimal ComfyUI client: start a local server, run a graph, fetch the files."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path

from .models import vendor_dir

SUBFOLDER = "minismith"


class ComfyError(RuntimeError):
    pass


def server_command(port: int) -> list[str]:
    root = vendor_dir()
    python = root / "venv-comfyui" / "bin" / "python"
    main = root / "ComfyUI" / "main.py"
    if not python.exists() or not main.exists():
        raise ComfyError("ComfyUI is not installed. Run `make setup`.")
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    return [
        str(python), str(main),
        "--listen", "127.0.0.1", "--port", str(port),
        "--base-directory", str(data),
        "--disable-auto-launch", "--disable-all-custom-nodes",
        "--offline",           # no partner (cloud) nodes; images stay on this machine
        "--disable-cuda-malloc",  # the async CUDA allocator crashed during --refine
        "--disable-metadata",  # keep prompts out of saved images
    ]


class Comfy:
    def __init__(self, port: int):
        self.url = f"http://127.0.0.1:{port}"

    def _request(self, path: str, data: bytes | None = None, content_type: str = "application/json") -> bytes:
        request = urllib.request.Request(f"{self.url}/api{path}", data=data)
        if data is not None:
            request.add_header("Content-Type", content_type)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise ComfyError(f"ComfyUI rejected {path} ({error.code}): {detail[:3000]}") from error

    def is_up(self) -> bool:
        try:
            stats = json.loads(self._request("/system_stats"))
        except (OSError, ValueError, ComfyError):
            return False
        return "comfyui_version" in stats.get("system", {})

    def upload(self, image: Path) -> str:
        """Upload an image and return the name LoadImage expects."""
        boundary = uuid.uuid4().hex
        parts = b""
        for key, value in (("subfolder", SUBFOLDER), ("type", "input"), ("overwrite", "true")):
            parts += f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
        name = f"{uuid.uuid4().hex}{image.suffix}"
        parts += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode()
        parts += image.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        reply = json.loads(self._request("/upload/image", parts, f"multipart/form-data; boundary={boundary}"))
        return f"{reply['subfolder']}/{reply['name']}"

    def run(self, graph: dict, timeout: float = 3600) -> list[dict]:
        """Run a graph to completion and return its saved output files."""
        prompt_id = json.loads(self._request("/prompt", json.dumps({"prompt": graph}).encode()))["prompt_id"]
        try:
            return self._wait(prompt_id, timeout)
        except BaseException:  # including Ctrl-C: do not leave the job running
            self._cancel(prompt_id)
            raise

    def free(self) -> None:
        """Unload models. Leftovers from sculpting make drawing several times slower."""
        self._request("/free", json.dumps({"unload_models": True, "free_memory": True}).encode())

    def _cancel(self, prompt_id: str) -> None:
        try:
            self._request("/queue", json.dumps({"delete": [prompt_id]}).encode())
            self._request("/interrupt", json.dumps({"prompt_id": prompt_id}).encode())
        except (OSError, ComfyError):
            pass  # the server is gone, and the job with it

    def _wait(self, prompt_id: str, timeout: float) -> list[dict]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                history = json.loads(self._request(f"/history/{prompt_id}"))
            except urllib.error.URLError as error:
                raise ComfyError("Lost contact with ComfyUI while it was working; see its log.") from error
            if prompt_id in history:
                return self._outputs(history[prompt_id])
            time.sleep(0.5)
        raise ComfyError(f"Timed out after {timeout:.0f} s")

    @staticmethod
    def _outputs(entry: dict) -> list[dict]:
        status = entry.get("status", {})
        if status.get("status_str") != "success":
            for kind, info in status.get("messages", []):
                if kind == "execution_error":
                    raise ComfyError(f"{info.get('node_type')}: {info.get('exception_message', '').strip()}")
                if kind == "execution_interrupted":
                    raise ComfyError("The job was cancelled in ComfyUI.")
            raise ComfyError("The ComfyUI job did not finish; see its log.")
        return [
            item
            for node in entry.get("outputs", {}).values()
            for items in node.values() if isinstance(items, list)
            for item in items
            if isinstance(item, dict) and item.get("type") == "output" and "filename" in item
        ]

    def download(self, item: dict, target: Path) -> Path:
        query = urllib.parse.urlencode({k: item.get(k, "") for k in ("filename", "subfolder", "type")})
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self._request(f"/view?{query}"))
        return target


@contextmanager
def session(port: int, log=print):
    """Use the running server, or start one and stop it again afterwards."""
    client = Comfy(port)
    if client.is_up():
        yield client
        return

    log_path = vendor_dir() / "comfyui.log"
    log(f"Starting ComfyUI (log: {log_path})")
    with open(log_path, "w") as log_file:
        process = subprocess.Popen(
            server_command(port), stdout=log_file, stderr=subprocess.STDOUT,
            cwd=vendor_dir(), env=os.environ | {"HF_HUB_OFFLINE": "1"},
        )
        try:
            deadline = time.monotonic() + 300
            while not client.is_up():
                if process.poll() is not None:
                    raise ComfyError(f"ComfyUI failed to start; see {log_path} (is port {port} in use?)")
                if time.monotonic() > deadline:
                    raise ComfyError(f"ComfyUI did not start within 5 minutes; see {log_path}")
                time.sleep(0.5)
            yield client
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
