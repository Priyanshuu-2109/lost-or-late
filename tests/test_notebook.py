"""Checks on the notebook and the launcher. Skipped on Kaggle, where these files are not present."""
import importlib.util
import json
import zipfile

import pytest

from src.data import ROOT, code_hash, source_files

pytestmark = pytest.mark.skipif(not (ROOT / "make_notebook.py").exists(), reason="only on the author's computer")


@pytest.fixture(scope="module")
def launch():
    spec = importlib.util.spec_from_file_location("launch", ROOT / "kaggle" / "launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_notebook_is_valid_and_matches_the_source(tmp_path):
    import nbformat
    import make_notebook
    saved = nbformat.read(make_notebook.NOTEBOOK, as_version=4)
    nbformat.validate(saved)
    assert saved == make_notebook.build(), "Run: python make_notebook.py"
    files = [c["source"] for c in saved["cells"] if c["source"].startswith("%%writefile ")]
    assert len(files) == len(source_files())
    for cell in files:
        name, text = cell.removeprefix("%%writefile ").split("\n", 1)
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert code_hash(tmp_path) == code_hash()  # the smoke run's hash will match this computer's


def test_a_full_run_needs_a_passed_smoke_run_of_the_same_code(launch):
    assert launch.smoke_problem({}, "a")
    assert launch.smoke_problem({"passed": False, "code_hash": "a"}, "a")
    assert launch.smoke_problem({"passed": True, "code_hash": "b"}, "a")
    assert launch.smoke_problem({"passed": True, "code_hash": "a"}, "a") is None


def test_metadata(launch, tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "BUILD", tmp_path)
    folder = launch.prepare("full", True, "someone")
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["model_sources"] == [json.loads((ROOT / "config/default.json").read_text())["model_handle"]]
    assert meta["id"] == meta["kernel_sources"][0] == "someone/lost-or-late"
    smoke = json.loads((launch.prepare("smoke", False, "someone") / "kernel-metadata.json").read_text())
    assert smoke["id"].endswith("-smoke") and smoke["kernel_sources"] == []


def test_fetch_keeps_the_authors_marks_and_frozen_settings(launch, tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("results/checks.json", "{}")
        z.writestr("results/spelling_check.csv", "sample_id,devanagari,romanized,ok\na,x,y,\n")
        z.writestr("config/frozen.json", "{}")
        z.writestr("src/data.py", "must not be copied")
    root = tmp_path / "project"
    marks = root / "results" / "spelling_check.csv"
    marks.parent.mkdir(parents=True)
    marks.write_text("sample_id,devanagari,romanized,ok\na,x,y,yes\nb,x,y,\n")
    launch.unpack(archive, "full", root)
    assert "yes" in marks.read_text() and (root / "config" / "frozen.json").exists()
    assert not (root / "src").exists()
    (root / "config" / "frozen.json").write_text('{"other": 1}')
    with pytest.raises(SystemExit):
        launch.unpack(archive, "full", root)
