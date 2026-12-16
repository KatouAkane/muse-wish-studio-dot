"""Allowlisted synthetic package manifest proof. Not a release builder."""

from dataclasses import dataclass
from hashlib import sha256
import json
import re


@dataclass(frozen=True, slots=True)
class FixtureMember:
    role: str
    name: str
    data: bytes


_FIXTURES = (
    FixtureMember("frontend_probe", "fixture/app/index.html",
                  b"<!doctype html><title>Synthetic fixture only</title>\n"),
    FixtureMember("runtime_contract_probe", "fixture/app/runtime-contract.json",
                  b'{"artifact":"synthetic","can_launch":false}\n'),
    FixtureMember("documentation_probe", "fixture/README.txt",
                  b"Synthetic manifest proof. Not an installable app.\n"),
)
_BY_ROLE = {member.role: member for member in _FIXTURES}
_SEGMENT = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,47}", re.ASCII)
_RESERVED = frozenset({"con", "prn", "aux", "nul"} |
                      {f"{prefix}{index}" for prefix in ("com", "lpt") for index in range(1, 10)})
_MAX_MEMBER_BYTES = 1024
_MAX_TOTAL_BYTES = 2048


def fixture_members() -> tuple[FixtureMember, ...]:
    """Return only immutable, fixed laboratory files; no caller paths."""
    return _FIXTURES


def _windows_key(name: str) -> str:
    if type(name) is not str or not 0 < len(name) <= 128:
        raise ValueError("invalid logical member name")
    parts = name.split("/")
    if not 1 <= len(parts) <= 5:
        raise ValueError("invalid logical member depth")
    for part in parts:
        if (not _SEGMENT.fullmatch(part) or part.endswith(".")
                or part.split(".", 1)[0].lower() in _RESERVED):
            raise ValueError("invalid Windows member spelling")
    return name.lower()


def plan_fixture_manifest(members: tuple[FixtureMember, ...]) -> bytes:
    """Serialize exactly the known logical fixtures, never an installable app."""
    if type(members) is not tuple or len(members) != len(_FIXTURES):
        raise ValueError("wrong number of fixtures")
    seen_names: set[str] = set()
    seen_roles: set[str] = set()
    total = 0
    entries = []
    for member in members:
        if type(member) is not FixtureMember or type(member.role) is not str:
            raise ValueError("not a declared logical member")
        key = _windows_key(member.name)
        if key in seen_names:
            raise ValueError("Windows member name collision")
        if member.role in seen_roles:
            raise ValueError("duplicate logical role")
        seen_names.add(key)
        seen_roles.add(member.role)

        known = _BY_ROLE.get(member.role)
        if known is None or member.name != known.name:
            raise ValueError("unknown role or noncanonical logical member name")
        if type(member.data) is not bytes or not 0 < len(member.data) <= _MAX_MEMBER_BYTES:
            raise ValueError("invalid fixture byte count or type")
        total += len(member.data)
        if total > _MAX_TOTAL_BYTES or member.data != known.data:
            raise ValueError("fixture bytes differ from the pinned laboratory inputs")
        entries.append({
            "name": member.name,
            "role": member.role,
            "bytes": len(member.data),
            "sha256": sha256(member.data).hexdigest(),
        })
    manifest = {
        "schema": "musewish/portable-manifest-lab/1",
        "artifact_kind": "synthetic-fixture",
        "installable": False,
        "members": sorted(entries, key=lambda entry: entry["name"]),
    }
    return (json.dumps(manifest, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
