"""Deterministic in-memory ZIP proof, never a Windows build or release."""

import binascii
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import stat
import unittest
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from scripts import portable_release_manifest as planner
from scripts.portable_release_manifest import fixture_members, plan_fixture_manifest


_MANIFEST = "manifest.json"
_DATE = (1980, 1, 1, 0, 0, 0)
_EXPECTED = {
    "fixture/app/index.html": ("frontend_probe", b"<!doctype html><title>Synthetic fixture only</title>\n"),
    "fixture/app/runtime-contract.json": ("runtime_contract_probe",
                                          b'{"artifact":"synthetic","can_launch":false}\n'),
    "fixture/README.txt": ("documentation_probe", b"Synthetic manifest proof. Not an installable app.\n"),
}


def _zip_in_memory(members):
    manifest = plan_fixture_manifest(members)
    entries = [(_MANIFEST, manifest), *((item.name, item.data) for item in members)]
    target = BytesIO()
    with ZipFile(target, "w", compression=ZIP_STORED, allowZip64=False) as archive:
        for name, data in sorted(entries):
            info = ZipInfo(name, date_time=_DATE)
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = ZIP_STORED
            archive.writestr(info, data)
    return target.getvalue()


class TestPortableManifestLab(unittest.TestCase):
    def test_manifest_has_only_fixed_relative_roles_and_canonical_order(self):
        members = fixture_members()
        encoded = plan_fixture_manifest(members)
        self.assertEqual(encoded, plan_fixture_manifest(tuple(reversed(members))))
        result = json.loads(encoded)
        self.assertEqual(set(result), {"schema", "artifact_kind", "installable", "members"})
        self.assertEqual(result["schema"], "musewish/portable-manifest-lab/1")
        self.assertEqual(result["artifact_kind"], "synthetic-fixture")
        self.assertIs(result["installable"], False)
        self.assertEqual(result["members"], [
            {"name": name, "role": _EXPECTED[name][0], "bytes": len(_EXPECTED[name][1]),
             "sha256": sha256(_EXPECTED[name][1]).hexdigest()}
            for name in sorted(_EXPECTED)
        ])

    def test_zip_is_byte_stable_and_reopens_as_only_regular_verified_members(self):
        members = fixture_members()
        first = _zip_in_memory(members)
        self.assertEqual(first, _zip_in_memory(tuple(reversed(members))))
        self.assertLess(len(first), 4096)
        with ZipFile(BytesIO(first), "r") as archive:
            self.assertEqual(archive.namelist(), sorted([*_EXPECTED, _MANIFEST]))
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read(_MANIFEST))
            self.assertIs(manifest["installable"], False)
            entries = {item["name"]: item for item in manifest["members"]}
            self.assertEqual(set(entries), set(_EXPECTED))
            for info in archive.infolist():
                data = archive.read(info)
                self.assertEqual(info.date_time, _DATE)
                self.assertEqual(info.compress_type, ZIP_STORED)
                self.assertEqual(info.create_system, 3)
                self.assertEqual(info.external_attr >> 16, stat.S_IFREG | 0o644)
                self.assertFalse(info.is_dir())
                self.assertEqual(info.CRC, binascii.crc32(data))
                self.assertEqual(info.file_size, len(data))
                self.assertEqual(info.compress_size, len(data))
                if info.filename != _MANIFEST:
                    role, expected = _EXPECTED[info.filename]
                    self.assertEqual(data, expected)
                    self.assertEqual(entries[info.filename], {
                        "name": info.filename, "role": role, "bytes": len(data),
                        "sha256": sha256(data).hexdigest(),
                    })

    def test_rejects_noncanonical_invalid_or_reserved_windows_spelling(self):
        first, second, third = fixture_members()
        for name in (
            "/fixture/app/index.html", "C:/fixture/app/index.html", "//sample/fixture/app/index.html",
            r"fixture\app\index.html", "fixture//app/index.html", "fixture/./app/index.html",
            "fixture/../app/index.html", "fixture/app/index.html:stream", "fixture/app/index.html.",
            "fixture/app/index.html ", "fixture/app/index.html\x00", "fixture/app/COM9.bin",
            "fixture/app/nul.txt", "fixture/LpT1/index.html", "fixture/app/index?.html",
            "fixture/app/in\u00e9x.html", "fixture/app/INDEX.HTML", "fixture~1/app/index.html",
            "fixture/app/" + "a" * 150,
        ):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    plan_fixture_manifest((replace(first, name=name), second, third))

    def test_windows_case_collisions_and_duplicate_roles_are_refused(self):
        first, second, third = fixture_members()
        for name in (first.name, first.name.upper()):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "Windows member name collision"):
                    plan_fixture_manifest((first, replace(second, name=name), third))
        with self.assertRaisesRegex(ValueError, "duplicate logical role"):
            plan_fixture_manifest((first, replace(second, role=first.role), third))

    def test_missing_extra_unknown_or_misclassified_members_do_not_enter_the_zip(self):
        first, second, third = fixture_members()
        for members in ((first, second), (first, second, third, first),
                        (replace(first, role="unlisted"), second, third),
                        (replace(first, name="fixture/app/misc.exe"), second, third),
                        (replace(first, name=_MANIFEST), second, third),
                        (replace(first, name=second.name), replace(second, name=first.name), third)):
            with self.subTest(count=len(members), first=members[0].name):
                with self.assertRaises(ValueError):
                    _zip_in_memory(members)

    def test_fixed_byte_identity_types_and_total_size_are_required(self):
        first, second, third = fixture_members()
        same_length_change = b"x" + first.data[1:]
        for data in (b"", b"x" * 1025, same_length_change, bytearray(first.data), memoryview(first.data)):
            with self.subTest(kind=type(data), length=len(data)):
                with self.assertRaises(ValueError):
                    plan_fixture_manifest((replace(first, data=data), second, third))
        with patch.object(planner, "_MAX_TOTAL_BYTES", sum(len(item.data) for item in fixture_members()) - 1):
            with self.assertRaises(ValueError):
                plan_fixture_manifest(fixture_members())
