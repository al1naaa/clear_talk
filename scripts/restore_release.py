"""Restore the three evaluated ClearTalk models after the baseline setup.

Run python scripts/restore_release.py or pass --archives DIR with the three
original release ZIP files. Uses only the Python standard library.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/al1naaa/clear_talk/releases/download/models-v1.0.0"
ARCHIVES = {
    "ClearTalk-english.zip": "61b1f07b088d7fb7c54a7fc87c9be4f6473f51a7b96c75f8d17710957c4a3ebe",
    "ClearTalk-small.zip": "ba9114792db4652d7e47bd5316fbe9dcc9ce5781b8575f3ec5bf822acc7fd682",
    "ClearTalk-large.zip": "47185ec419a0aef4d6482f5f37c2ab3486cf8b37e2732c78aff3c36d88d5b4e5",
}
PROFILES = {
    "english_profile.json": "models/active_profile.json",
    "multilingual_profile.json": "models/multilingual/profile.json",
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def unpack(name, expected, staging, archives):
    path = (archives or staging) / name
    if archives is None:
        print(f"Downloading {name}", flush=True)
        with urlopen(f"{RELEASE}/{name}", timeout=120) as source, path.open("xb") as output:
            shutil.copyfileobj(source, output, 1024 * 1024)
    if digest(path) != expected:
        raise SystemExit(f"Checksum mismatch for {name}. Download it again.")
    with ZipFile(path) as bundle:
        bundle.extractall(staging)
    if archives is None:
        path.unlink()
    print(f"Verified {name}")


def verify_models(staging):
    for name, target in PROFILES.items():
        src = ROOT / "deployment" / "profiles" / name
        profile = json.loads(src.read_text(encoding="utf-8"))
        entries = list(profile["recognizers"].values())
        if "separator" in profile:
            entries.append(profile["separator"])
        for entry in entries:
            for filename, expected in entry["files_sha256"].items():
                relative = Path(target).parent / entry["directory"] / filename
                path = staging / relative
                if not path.is_file():
                    path = ROOT / relative
                if not path.is_file() or digest(path) != expected:
                    raise SystemExit(f"Missing or incompatible {relative}. Check the baseline setup.")
        if "speaker_model" in profile:
            speaker = ROOT / Path(target).parent / profile["speaker_model"]["directory"]
            for file in ("embedding_model.ckpt", "hyperparams.yaml"):
                if not (speaker / file).is_file():
                    raise SystemExit(f"Missing {speaker / file}. Complete the baseline setup.")
        shutil.copyfile(src, staging / target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Local directory containing the three ZIP files")
    args = parser.parse_args()
    if not (ROOT / "models/multilingual/whisper-large-v3-turbo/model.bin").is_file():
        raise SystemExit("Complete the baseline download and conversion in README.md first.")
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".restore-") as temp:
        staging = Path(temp)
        for name, expected in ARCHIVES.items():
            unpack(name, expected, staging, args.archives)
        verify_models(staging)
        pending = []
        for source in (staging / "models").rglob("*"):
            if not source.is_file():
                continue
            target = ROOT / source.relative_to(staging)
            if not target.resolve().is_relative_to(ROOT) or target.is_symlink():
                raise SystemExit(f"Unexpected destination: {target}")
            if target.exists():
                if digest(target) != digest(source):
                    raise SystemExit(f"Existing file differs. Back it up and move it first: {target}")
            else:
                pending.append((source, target))
        # Activate profiles only after installing all recognizers.
        for source, target in sorted(pending, key=lambda pair: pair[1].name.endswith("profile.json")):
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
    print("ClearTalk release models and profiles are ready.")


if __name__ == "__main__":
    main()
