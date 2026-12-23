"""Model-directory entry containment tests (Loader downstream files)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("gsv_model_paths", ROOT / "gsv_tts" / "_paths.py")
assert SPEC is not None and SPEC.loader is not None
_paths = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(_paths)
ModelPathError = _paths.ModelPathError
contained_file = _paths.contained_file


def make_dir(tmp_path: Path, name: str = "model") -> Path:
    root = tmp_path / name
    root.mkdir()
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "hps.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    return root


def test_regular_files_inside_model_dir_are_returned(tmp_path):
    root = make_dir(tmp_path)
    assert contained_file(root, "config.json") == str((root / "config.json").resolve())
    assert contained_file(root, "hps.json") == str((root / "hps.json").resolve())
    assert contained_file(root, "model.safetensors") == str((root / "model.safetensors").resolve())


def test_missing_entry_is_rejected(tmp_path):
    root = make_dir(tmp_path)
    with pytest.raises(ModelPathError):
        contained_file(root, "missing.safetensors")


def test_parent_traversal_is_rejected(tmp_path):
    root = make_dir(tmp_path)
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"secret")
    with pytest.raises(ModelPathError):
        contained_file(root, "..", "outside.safetensors")


def test_file_symlink_escape_is_rejected(tmp_path):
    root = make_dir(tmp_path)
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"secret")
    link = root / "model.safetensors"
    link.unlink()
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")
    with pytest.raises(ModelPathError):
        contained_file(root, "model.safetensors")


def test_directory_symlink_escape_is_rejected(tmp_path):
    root = make_dir(tmp_path)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "model.safetensors").write_bytes(b"secret")
    link = root / "nested"
    try:
        link.symlink_to(outside_dir, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlink creation is unavailable: {exc}")
    with pytest.raises(ModelPathError):
        contained_file(root, "nested", "model.safetensors")


def test_loader_uses_contained_file_for_directory_models():
    source = (ROOT / "gsv_tts" / "Loader.py").read_text(encoding="utf-8")
    for entry in ("hps.json", "config.json", "model.safetensors"):
        assert f'contained_file(' in source
        assert f'"{entry}"' in source
    assert 'os.path.join(sovits_path, "model.safetensors")' not in source
    assert 'os.path.join(gpt_path, "model.safetensors")' not in source
    assert 'os.path.join(gpt_path, "config.json")' not in source
    assert 'os.path.join(sovits_path, "hps.json")' not in source
