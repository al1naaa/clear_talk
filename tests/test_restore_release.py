"""Exercise the release installer with small, local archives."""
import hashlib
import json
import sys
from zipfile import ZipFile

import pytest

from scripts import restore_release as release


def test_restore_verifies_payload_before_activating_profiles(tmp_path, monkeypatch):
    target = tmp_path / "models/multilingual/whisper-large-v3-turbo/model.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"baseline")
    folder = tmp_path / "deployment/profiles"
    folder.mkdir(parents=True)
    profile = folder / "multilingual_profile.json"
    entry = {"directory": "demo", "files_sha256": {"model.bin": hashlib.sha256(b"trained").hexdigest()}}
    profile.write_text(json.dumps({"recognizers": {"cleartalk": entry}}))
    bundle = tmp_path / "example.zip"
    with ZipFile(bundle, "w") as stream:
        stream.writestr("models/multilingual/demo/model.bin", b"trained")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "PROFILES", {profile.name: "models/multilingual/profile.json"})
    monkeypatch.setattr(release, "ARCHIVES", {bundle.name: "wrong"})
    monkeypatch.setattr(sys, "argv", ["restore_release", "--archives", str(tmp_path)])
    active = target.parent.parent / "profile.json"
    model = active.parent / "demo/model.bin"
    with pytest.raises(SystemExit, match="Checksum mismatch"):
        release.main()
    assert not active.exists() and not model.exists()
    monkeypatch.setattr(release, "ARCHIVES", {bundle.name: release.digest(bundle)})
    release.main()
    release.main()
    assert model.read_bytes() == b"trained" and active.read_bytes() == profile.read_bytes()
    model.write_bytes(b"another training run")
    with pytest.raises(SystemExit, match="Existing file differs"):
        release.main()
    assert model.read_bytes() == b"another training run"
