"""Trusted, stage-local ownership planning for symbolic performance edits."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from typing import Callable

import numpy as np

from ..dry_ownership import (
    OWNER_SCHEMA, active_owner_version, generation_id, index_owner,
    parse_index, read_active_index, validate_transition,
)
from ..safe_fs import sha256_bytes, write_session_file


_ChordProjectIdentity = tuple[str, tuple[int, str], tuple[int, str]]


@dataclass(frozen=True)
class DryEditSource:
    track: str
    source_revision: int
    source_generation: str
    prior_index_sha256: str

    @classmethod
    def capture(cls, project, credential, track, index):
        if (credential != project.render_manifests.get("audio")
            or credential.get("engine_mode") != "symbolic_whitebox"
            or track not in index.tracks or index.generation != index_owner(credential)):
            raise ValueError("Dry edit source changed")
        return cls(track, project.revision, credential["generation_id"], credential["dry_digest"])

    def check(self, current, credential):
        if (current.revision != self.source_revision
            or credential.get("generation_id") != self.source_generation
            or credential.get("dry_digest") != self.prior_index_sha256):
            raise ValueError("Dry edit source changed")

    def witness(self):
        return {
            "track": self.track, "source_revision": self.source_revision,
            "source_generation": self.source_generation, "prior_index_sha256": self.prior_index_sha256,
        }


@dataclass
class DryOwnerRun:
    snapshot: Callable = field(repr=False)
    edit: DryEditSource | None = None
    final: str | None = None
    owner: str | None = None
    dry_vocal: np.ndarray | None = field(default=None, repr=False)
    _chord_cache_project: _ChordProjectIdentity | None = field(default=None, init=False, repr=False)

    @contextmanager
    def verified_source(self, credential, names):
        with self.snapshot() as (current, audio):
            if (credential != current.render_manifests.get("audio")
                or credential.get("engine_mode") != "symbolic_whitebox"):
                raise ValueError("Dry ownership source changed")
            if self.edit is not None:
                self.edit.check(current, credential)
            elif active_owner_version(credential) != OWNER_SCHEMA:
                raise ValueError("Dry alias needs an active owner")
            index = read_active_index(audio, credential, expected_tracks=names)
            if self.edit is None or self.edit.track != "vocal":
                yield audio, index
                return
            instance = getattr(current, "instance_id", "")
            directory = getattr(current, "_directory_identity", None)
            audio_identity = getattr(audio, "identity", None)
            # These are from the already pinned store snapshot, not a request path.
            if instance and directory is not None and audio_identity is not None:
                self._chord_cache_project = (instance, directory, audio_identity)
            try:
                yield audio, index
            finally:
                self._chord_cache_project = None

    def accept_alias(self, credential, owner, dry_vocal=None):
        if (self.edit is not None or self.owner is not None
            or active_owner_version(credential) != OWNER_SCHEMA or owner != index_owner(credential)):
            raise ValueError("Dry alias differs from the verified source")
        self.owner = owner
        self.dry_vocal = dry_vocal

    def write_edit(self, directory, index, meta, track, clip, clip_digest, dry_vocal):
        if self.edit is None or self.edit.track != track or self.owner is not None:
            raise ValueError("Unexpected dry edit")
        final = generation_id(self.final)
        meta["owner_schema"] = OWNER_SCHEMA
        meta["track_owners"] = {name: final if name == track else leaf.owner
                                for name, leaf in index.tracks.items()}
        clips = {digest for row in meta.get("takes", {}).values() for digest in row}
        novel = clips - index.clips.keys()
        if novel - {clip_digest} or (novel and clip is None):
            raise ValueError("Unexpected dry take ownership")
        meta["take_owners"] = {digest: index.clips[digest].owner if digest in index.clips else final
                               for digest in clips}
        raw = json.dumps(meta, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()
        digest = sha256_bytes(raw)
        proposed = parse_index(raw, final, digest, expected_tracks=index.tracks)
        local = validate_transition(index, proposed, final)
        if proposed.tracks[track] != local[0]:
            raise ValueError("Dry index does not own the edited track")
        if novel:
            write_session_file(directory, f"dry/{proposed.clips[clip_digest].filename}", lambda f: f.write(clip))
        write_session_file(directory, "dry/index.json", lambda f: f.write(raw))
        self.owner = final
        self.dry_vocal = dry_vocal
        return digest
