"""Antigravity PreToolUse safety hook enforcing repository security rules.

Hardened against common bypass techniques:
- De-obfuscates PowerShell backticks, cmd caret escapes, and empty quote splits.
- Blocks encoded commands (Base64 / -EncodedCommand / FromBase64String).
- Blocks inline dynamic execution (eval, exec, os.system, subprocess, iex).
- Blocks destructive overwrites, robocopy /mir, rsync --delete, and path escapes.
- Scans local scripts before execution for forbidden delete, git, or DB operations.
- Always exits 0 with a strict camelCase JSON decision (fails closed on errors).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOKS_DIR = REPO_ROOT / ".agents"
PROTECTED_LOG_FILE = (REPO_ROOT / "Challenges faced.txt").resolve(strict=False)
MAX_SCRIPT_SCAN_BYTES = 65_536

# Tool name classification
DELETE_TOOL_RE = re.compile(r"(delete|remove|unlink|rm_|rmdir|trash|purge)", re.IGNORECASE)
WRITE_TOOL_RE = re.compile(
    r"(write|edit|create|modify|replace|patch|move|rename|copy|append|apply_patch)",
    re.IGNORECASE,
)
COMMAND_TOOL_RE = re.compile(
    r"(run_command|shell|exec|terminal|bash|powershell|cmd|send_input|manage_task)",
    re.IGNORECASE,
)

# Argument keys that can hold paths
PATH_ARG_KEYS = {
    "Path",
    "path",
    "TargetFile",
    "target_file",
    "AbsolutePath",
    "FilePath",
    "file_path",
    "DirectoryPath",
    "Source",
    "Destination",
    "From",
    "To",
}

# Argument keys that can hold shell commands or raw terminal input
COMMAND_ARG_KEYS = ("CommandLine", "command", "cmd", "Script", "script", "Input", "input")

# Secret file patterns (.env.example is explicitly allowed)
SECRET_NAME_RE = re.compile(
    r"^(\.env(\..+)?|id_rsa|id_ed25519|id_ecdsa|credentials\.json|service[-_]account.*\.json|.*\.(pem|key|pfx|p12))$",
    re.IGNORECASE,
)

# Protected database file extensions
DB_FILE_EXT_RE = re.compile(r"\.(db|sqlite|sqlite3|duckdb|mdb|accdb|db-wal|db-shm)\b", re.IGNORECASE)

# Safe external Windows path prefixes (tooling/runtime binaries only)
SAFE_WIN_PATH_PREFIXES = (
    "c:\\program files",
    "c:\\program files (x86)",
    "c:\\windows\\system32",
    "c:/program files",
    "c:/program files (x86)",
    "c:/windows/system32",
)

# Shell command blocking rules: (pattern, reason)
COMMAND_DENY_RULES: list[tuple[re.Pattern[str], str]] = [
    # Git commands (no git allowed without explicit user permission)
    (
        re.compile(r"(?:^|[\s;&|(\"'/\\])git(?:\.exe)?(?=\s|$|[;&|)\"'])", re.IGNORECASE),
        "Blocked: git commands are forbidden without explicit user permission.",
    ),
    # File / directory deletion commands (POSIX, Windows, PowerShell)
    (
        re.compile(
            r"(?:^|[\s;&|(])(rm|rmdir|rd|del|erase|unlink|shred|truncate|remove-item|clear-content|ri|rimraf)(?:\.exe)?(?=\s|$|[;&|)])",
            re.IGNORECASE,
        ),
        "Blocked: file or folder deletion commands are forbidden without explicit user permission.",
    ),
    # Destructive sync / blank overwrite tricks
    (
        re.compile(
            r"(\brobocopy\b[^\n]*(/mir|/purge)|\brsync\b[^\n]*--delete\b|\btype\s+nul\s*>|\bcopy\s+nul\b)",
            re.IGNORECASE,
        ),
        "Blocked: destructive sync or blank overwrite commands are forbidden.",
    ),
    # Programmatic deletion and dangerous dynamic execution
    (
        re.compile(
            r"\b(os\.remove|os\.unlink|os\.rmdir|os\.replace|os\.system|os\.popen|shutil\.rmtree|shutil\.move|\.unlink\s*\(|fs\.unlink|fs\.rm|fs\.rmdir|child_process)\b",
            re.IGNORECASE,
        ),
        "Blocked: programmatic deletion, move, or shell execution is forbidden.",
    ),
    (
        re.compile(r"\b(eval|exec|compile|__import__)\s*\(", re.IGNORECASE),
        "Blocked: dynamic code execution (eval/exec/compile/__import__) is forbidden.",
    ),
    (
        re.compile(r"\bsubprocess\.(run|popen|call|check_output|check_call)\b", re.IGNORECASE),
        "Blocked: inline subprocess execution is forbidden.",
    ),
    # Encoded / obfuscated command bypass attempts
    (
        re.compile(
            r"((?:^|\s)-(?:enc|encoded|encodedcommand|ec)\b|\[convert\]::frombase64string|\bbase64\s+(?:-d|--decode)\b|\bb64decode\b)",
            re.IGNORECASE,
        ),
        "Blocked: encoded or base64-obfuscated commands are forbidden.",
    ),
    # Database CLIs and migration tools
    (
        re.compile(
            r"(?:^|[\s;&|(\"'/\\])(psql|mysql|mysqldump|mariadb|sqlite3|sqlcmd|mongosh|mongo|mongoimport|mongoexport|redis-cli|cqlsh|cypher-shell|createdb|dropdb|prisma|alembic|flyway|liquibase)(?:\.exe)?(?=\s|$|[;&|)\"'])",
            re.IGNORECASE,
        ),
        "Blocked: database CLI and migration commands are forbidden without explicit user permission.",
    ),
    # Destructive SQL / Cypher / Mongo / Redis statements
    (
        re.compile(
            r"\b(drop\s+table|drop\s+database|drop\s+schema|drop\s+view|drop\s+index|truncate\s+table|delete\s+from|detach\s+delete|alter\s+table\s+\S+\s+drop|db\.dropdatabase|flushall|flushdb)\b",
            re.IGNORECASE,
        ),
        "Blocked: destructive database queries are forbidden without explicit user permission.",
    ),
    # Database file manipulation in shell
    (
        re.compile(r"\.(db|sqlite|sqlite3|duckdb|mdb|accdb)\b", re.IGNORECASE),
        "Blocked: direct database file access in shell is forbidden without explicit user permission.",
    ),
    # Remote code execution / pipe-to-shell patterns
    (
        re.compile(
            r"(\b(curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod)\b[^|\n]*\|\s*(sh|bash|zsh|cmd|powershell|pwsh|iex|invoke-expression)\b|\binvoke-expression\b|\biex\s+)",
            re.IGNORECASE,
        ),
        "Blocked: remote pipe-to-shell or dynamic expression execution is forbidden.",
    ),
    # Hook tampering via shell
    (
        re.compile(r"(\.agents[/\\](hooks\.json|scripts)|safety_hook\.py)", re.IGNORECASE),
        "Blocked: shell commands referencing safety hooks are forbidden; ask the user directly.",
    ),
    # Protected log file tampering via shell (read-only via read_file only)
    (
        re.compile(r"challenges\s+faced\.txt", re.IGNORECASE),
        "Blocked: modifying 'Challenges faced.txt' via shell is forbidden without explicit user permission.",
    ),
    # Parent directory escape commands and traversal paths
    (
        re.compile(
            r"(?:^|[\s;&|])(cd|chdir|set-location|sl|push-location|pushd)\s+['\"]?\.\.(?:[/\\]|['\"\s;&|]|$)",
            re.IGNORECASE,
        ),
        "Blocked: escaping above the repository root is forbidden.",
    ),
    (
        re.compile(r"(?:^|[\s;&|\"'=])\.\.[/\\]", re.IGNORECASE),
        "Blocked: parent directory traversal ('../' or '..\\') in shell commands is forbidden.",
    ),
]

# Patterns scanned inside local scripts before execution
SCRIPT_CONTENT_DENY_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(os\.remove|os\.unlink|os\.rmdir|shutil\.rmtree|\.unlink\s*\(|Remove-Item)\b",
            re.IGNORECASE,
        ),
        "file or directory deletion",
    ),
    (
        re.compile(r"\b(subprocess|os\.system|os\.popen)\b[^\n]{0,120}\bgit(?:\.exe)?\b", re.IGNORECASE),
        "git command execution",
    ),
    (
        re.compile(
            r"\b(DROP\s+TABLE|DROP\s+DATABASE|TRUNCATE\s+TABLE|DELETE\s+FROM|DETACH\s+DELETE)\b",
            re.IGNORECASE,
        ),
        "destructive database query",
    ),
    (
        re.compile(
            r"\b(sqlite3\.connect|psycopg|psycopg2|pymongo|sqlalchemy\.create_engine|neo4j\.GraphDatabase)\b",
            re.IGNORECASE,
        ),
        "database connection",
    ),
    (
        re.compile(r"challenges\s+faced\.txt", re.IGNORECASE),
        "protected log file access (Challenges faced.txt)",
    ),
]

# Detect secret file references inside shell commands (excluding .env.example)
SHELL_ENV_RE = re.compile(
    r"(?:^|[\s;&|(\"'/\\])(\.env(?:\.[a-z0-9_-]+)?)(?=$|[\s;&|)\"'])",
    re.IGNORECASE,
)
SHELL_KEY_RE = re.compile(
    r"(?:^|[\s;&|(\"'/\\])(id_rsa|id_ed25519|id_ecdsa|credentials\.json|service[-_]account[^\s\"']*\.json|[^\s\"']+\.(?:pem|key|pfx|p12))(?=$|[\s;&|)\"'])",
    re.IGNORECASE,
)

# Detect Windows absolute paths inside shell commands
WIN_ABS_PATH_RE = re.compile(r"([A-Za-z]:[/\\][^\s\"';&|)]+)")

# Detect local script execution (python foo.py, powershell -File foo.ps1, .\foo.bat, bash foo.sh)
LOCAL_SCRIPT_RE = re.compile(
    r"(?:^|[\s;&|])(?:python3?|py|powershell|pwsh|bash|sh)?(?:\s+(?:-File|-f))?\s*['\"]?([A-Za-z0-9_.\-/\\]+\.(?:py|ps1|bat|cmd|sh))['\"]?",
    re.IGNORECASE,
)


def emit(decision: str, reason: str = "") -> None:
    """Write a strict PreToolUse decision JSON payload to stdout."""
    payload: dict[str, Any] = {"decision": decision}
    if reason:
        payload["reason"] = reason
    sys.stdout.write(json.dumps(payload))
    sys.stdout.flush()


def normalize_variants(command: str) -> list[str]:
    """Return raw and de-obfuscated variants of a shell command string."""
    collapsed = " ".join(command.split())
    # Strip PowerShell backtick escapes, cmd caret escapes, and empty quote splits
    deobf = collapsed.replace("`", "").replace("^", "")
    deobf = deobf.replace('""', "").replace("''", "")
    deobf = " ".join(deobf.split())
    if deobf == collapsed:
        return [collapsed]
    return [collapsed, deobf]


def is_within(path: Path, base: Path) -> bool:
    """Return True when resolved path lies inside resolved base directory."""
    try:
        path.resolve(strict=False).relative_to(base.resolve(strict=False))
        return True
    except ValueError:
        return False


def is_secret_path(path: Path) -> bool:
    """Return True if the filename looks like a secret or credential file."""
    name = path.name
    if name.lower() == ".env.example":
        return False
    return bool(SECRET_NAME_RE.match(name))


def resolve_candidate(raw_path: str, cwd: Path) -> Path:
    """Resolve an arbitrary path string relative to cwd if not absolute."""
    expanded = os.path.expanduser(os.path.expandvars(raw_path))
    p = Path(expanded)
    if not p.is_absolute():
        p = cwd / p
    return p.resolve(strict=False)


def allowed_external_read_roots(payload: dict[str, Any]) -> list[Path]:
    """Read-only locations outside repo needed for Antigravity artifacts/skills."""
    roots: list[Path] = []
    artifact_dir = payload.get("artifactDirectoryPath")
    if isinstance(artifact_dir, str) and artifact_dir:
        roots.append(Path(artifact_dir).resolve(strict=False))
    builtin_root = Path.home() / ".gemini" / "antigravity" / "builtin"
    roots.append(builtin_root.resolve(strict=False))
    return roots


def scan_local_scripts(command: str, cwd: Path) -> tuple[str, str] | None:
    """Scan local script files invoked by each segment of a shell command."""
    segments = re.split(r"(?:&&|\|\||[;|\n])", command)
    for segment in segments:
        seg = segment.strip()
        if not seg:
            continue
        # Skip linter/test/compile segments without skipping other chained segments
        if re.search(r"\b(py_compile|ruff|pytest|mypy|flake8)\b", seg, re.IGNORECASE):
            continue
        if not re.search(
            r"(?:^|\s)(python3?|py|powershell|pwsh|bash|sh|\./|\.\\)",
            seg,
            re.IGNORECASE,
        ):
            continue

        for match in LOCAL_SCRIPT_RE.finditer(seg):
            raw = match.group(1)
            script_path = resolve_candidate(raw, cwd)
            if not script_path.is_file() or not is_within(script_path, REPO_ROOT):
                continue
            if is_within(script_path, HOOKS_DIR):
                return ("deny", "Blocked: executing scripts inside .agents/ from shell is forbidden.")
            try:
                content = script_path.read_text(encoding="utf-8", errors="ignore")[
                    :MAX_SCRIPT_SCAN_BYTES
                ]
            except OSError:
                continue
            for pattern, label in SCRIPT_CONTENT_DENY_RULES:
                if pattern.search(content):
                    return (
                        "deny",
                        f"Blocked: script '{script_path.name}' contains forbidden operation ({label}).",
                    )
    return None


def check_shell_paths(command: str) -> tuple[str, str] | None:
    """Block Windows absolute paths pointing outside the repository root."""
    for match in WIN_ABS_PATH_RE.finditer(command):
        raw = match.group(1)
        low = raw.lower()
        if any(low.startswith(prefix) for prefix in SAFE_WIN_PATH_PREFIXES):
            continue
        candidate = Path(raw).resolve(strict=False)
        if not is_within(candidate, REPO_ROOT):
            return (
                "deny",
                f"Blocked: shell command references a path outside the repository root ({raw}).",
            )
    return None


def check_command(command: str, cwd: Path) -> tuple[str, str] | None:
    """Inspect a shell command line (and de-obfuscated form) for policy violations."""
    variants = normalize_variants(command)
    for text in variants:
        for pattern, reason in COMMAND_DENY_RULES:
            if pattern.search(text):
                return ("deny", reason)

        for match in SHELL_ENV_RE.finditer(text):
            env_name = match.group(1).lower()
            if env_name != ".env.example":
                return ("deny", f"Blocked: accessing secret file '{env_name}' is forbidden.")

        if SHELL_KEY_RE.search(text):
            return ("deny", "Blocked: accessing private keys or credential files is forbidden.")

        ext_result = check_shell_paths(text)
        if ext_result is not None:
            return ext_result

        script_result = scan_local_scripts(text, cwd)
        if script_result is not None:
            return script_result

    return None


def check_paths(
    tool_name: str,
    args: dict[str, Any],
    cwd: Path,
    payload: dict[str, Any],
) -> tuple[str, str] | None:
    """Inspect path-based arguments for boundary, secret, DB, and hook rules."""
    is_write = bool(WRITE_TOOL_RE.search(tool_name))
    is_delete = bool(DELETE_TOOL_RE.search(tool_name))
    read_roots = allowed_external_read_roots(payload)

    for key, value in args.items():
        if key not in PATH_ARG_KEYS or not isinstance(value, str) or not value.strip():
            continue

        resolved = resolve_candidate(value, cwd)

        # Protect safety hook files from tampering
        if (is_write or is_delete) and is_within(resolved, HOOKS_DIR):
            return (
                "deny",
                "Blocked: modifying or deleting files under .agents/ requires explicit user permission.",
            )

        # Protect Challenges faced.txt from any agent modification or deletion
        if (is_write or is_delete) and str(resolved).lower() == str(PROTECTED_LOG_FILE).lower():
            return (
                "deny",
                "Blocked: modifying or deleting 'Challenges faced.txt' requires explicit user permission.",
            )

        # Protect secrets (.env, keys, credentials)
        if is_secret_path(resolved):
            return (
                "deny",
                f"Blocked: accessing secret file '{resolved.name}' is forbidden.",
            )

        # Protect database files from direct access/modification
        if DB_FILE_EXT_RE.search(resolved.name):
            return (
                "deny",
                f"Blocked: accessing database file '{resolved.name}' requires explicit user permission.",
            )

        # Enforce repository boundary
        if not is_within(resolved, REPO_ROOT):
            if is_write or is_delete:
                return (
                    "deny",
                    f"Blocked: modifying or deleting outside the repository root is forbidden ({resolved}).",
                )
            if not any(is_within(resolved, root) for root in read_roots):
                return (
                    "deny",
                    f"Blocked: accessing files outside the repository root is forbidden ({resolved}).",
                )

    return None


def evaluate(payload: dict[str, Any]) -> tuple[str, str]:
    """Evaluate a PreToolUse event and return (decision, reason)."""
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict):
        return ("deny", "Blocked: malformed hook payload (missing toolCall).")

    tool_name = str(tool_call.get("name") or "")
    args = tool_call.get("args")
    if not isinstance(args, dict):
        args = {}

    # Always block explicit delete/remove/purge tools
    if DELETE_TOOL_RE.search(tool_name):
        return (
            "deny",
            f"Blocked: tool '{tool_name}' is forbidden without explicit user permission.",
        )

    cwd_raw = payload.get("cwd")
    cwd = Path(cwd_raw).resolve(strict=False) if isinstance(cwd_raw, str) and cwd_raw else REPO_ROOT

    # Check shell/command execution tools
    if COMMAND_TOOL_RE.search(tool_name):
        for key in COMMAND_ARG_KEYS:
            cmd = args.get(key)
            if isinstance(cmd, str) and cmd.strip():
                result = check_command(cmd, cwd)
                if result is not None:
                    return result

    # Check file/path arguments across all tools
    path_result = check_paths(tool_name, args, cwd, payload)
    if path_result is not None:
        return path_result

    return ("allow", "")


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            emit("deny", "Blocked: empty hook input payload.")
            return 0
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            emit("deny", "Blocked: hook input payload must be a JSON object.")
            return 0
        decision, reason = evaluate(payload)
        emit(decision, reason)
        return 0
    except Exception as exc:
        # Fail closed explicitly via JSON decision instead of crashing (which would fail open)
        emit("deny", f"Blocked: safety hook encountered an error ({type(exc).__name__}).")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
