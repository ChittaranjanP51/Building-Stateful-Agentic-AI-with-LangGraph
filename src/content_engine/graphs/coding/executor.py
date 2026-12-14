"""Run generated Python in a separate process with a timeout.

This is process isolation, NOT a security sandbox: the script runs as your user.
Only the timeout, an empty temp working directory and a stripped environment
(no API keys) protect you. Run it in a container (see the Dockerfile) or
set CODE_EXECUTION_ENABLED=false anywhere untrusted users can reach the API.
"""

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

MAX_OUTPUT_CHARS = 10_000
_CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
# Variables the interpreter needs to start; secrets such as GROQ_API_KEY stay behind.
_SAFE_ENV_VARS = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATHEXT", "COMSPEC", "LANG")


@dataclass(frozen=True)
class ExecutionResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool = False

    @property
    def success(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


def extract_code(text: str) -> str:
    """Return the first fenced Python block, or the whole text if there is none."""
    match = _CODE_BLOCK.search(text)
    return (match.group(1) if match else text).strip()


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... [truncated {len(text) - MAX_OUTPUT_CHARS} chars]"


def run_python(code: str, timeout: float = 15) -> ExecutionResult:
    env = {name: os.environ[name] for name in _SAFE_ENV_VARS if name in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"

    with tempfile.TemporaryDirectory(prefix="content-engine-") as workdir:
        script = Path(workdir) / "main.py"
        script.write_text(code, encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(script)],  # -I: isolated mode, ignores user site/env
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout or ""
            if isinstance(partial, bytes):
                partial = partial.decode("utf-8", errors="replace")
            return ExecutionResult(
                stdout=_truncate(partial),
                stderr=f"TimeoutError: script did not finish within {timeout} seconds.",
                exit_code=None,
                timed_out=True,
            )

    return ExecutionResult(
        stdout=_truncate(completed.stdout),
        stderr=_truncate(completed.stderr),
        exit_code=completed.returncode,
    )
