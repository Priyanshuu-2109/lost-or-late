"""Builds the self-contained Kaggle notebook from the source files: python make_notebook.py"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from src.data import ROOT, source_files

NOTEBOOK = ROOT / "notebooks" / "lost_or_late_kaggle.ipynb"

INTRO = """# Lost or late?

Why does Gemma 3 4B answer Hindi questions worse when they are typed in English letters? This notebook runs the whole
study with **Run All**. It needs the **GPU T4 x2** accelerator, internet, and the Gemma 3 model attached.

The notebook writes the source files, runs the tests, and then runs `run.py`. Work is saved after every score, so an
interrupted run can continue: attach the earlier output as an input and run it again."""

SETTINGS = '''import importlib.metadata, importlib.util, os, subprocess, sys, tempfile, time, zipfile
from pathlib import Path

MODE = "{mode}"  # "full": the study. "smoke": a short check. "tiny": random weights, for testing the notebook.
STARTED = time.time()
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(os.environ.get("LOL_WORK") or tempfile.mkdtemp())
os.chdir(WORK)
for folder in ("src", "tests", "config", "results"):
    Path(folder).mkdir(exist_ok=True)
print(MODE, WORK)'''

PACKAGES = '''# Install only what is missing.
needed = {"indic_transliteration": "indic-transliteration", "wordfreq": "wordfreq", "accelerate": "accelerate",
          "transformers": "transformers", "huggingface_hub": "huggingface_hub", "pyarrow": "pyarrow", "pytest": "pytest"}
missing = [package for module, package in needed.items() if importlib.util.find_spec(module) is None]
if "transformers" not in missing:
    version = tuple(int(x) for x in importlib.metadata.version("transformers").split(".")[:2])
    if version < (4, 50):  # Gemma 3 needs 4.50 or later
        missing.append("transformers>=4.50")
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
print("Installed:", missing or "nothing, all present")'''

TESTS = '''# The study does not start unless every test passes.
subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], check=True)'''

RUN = '''def study(*arguments):
    """Run run.py and show its output as it appears."""
    command = [sys.executable, "-u", "run.py", "--started", str(STARTED), *arguments]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
    return process.returncode

if MODE == "full":
    study("--stage", "restore")  # continue from an earlier output, if one is attached
    code, output = study("--stage", "all"), Path("results")
elif MODE == "smoke":
    code, output = study("--stage", "smoke"), Path("smoke")
else:
    code, output = study("--stage", "all", "--tiny", "--out", "tiny"), Path("tiny")
print("Finished" if code == 0 else f"STOPPED with code {code}. The reason is printed above.")'''

SHOW = '''from IPython.display import Image, Markdown, display
if (output / "report.md").exists():
    display(Markdown((output / "report.md").read_text(encoding="utf-8")))
for figure in sorted(output.glob("fig_*.png")):
    display(Image(str(figure)))'''

ZIP = '''# One file to download.
archive = Path(f"lost_or_late_{MODE}.zip")
extra = [p for p in (Path("config/frozen.json"),) if p.exists() and MODE == "full"]
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(p for p in output.rglob("*") if p.is_file()) + extra:
        z.write(path, path.as_posix())
print(archive, archive.stat().st_size, "bytes")
if code != 0:
    print("The run stopped early. Finished work is saved, and a later run can continue from this output.")'''


def file_cell(path):
    text = path.read_text(encoding="utf-8-sig").strip()
    name = path.relative_to(ROOT).as_posix()
    # %%writefile needs at least one line of content.
    return new_code_cell(f"%%writefile {name}\n{text or '# (empty)'}")


def build(mode="full"):
    cells = [new_markdown_cell(INTRO), new_code_cell(SETTINGS.replace("{mode}", mode)), new_code_cell(PACKAGES),
             new_markdown_cell("## Source files")]
    cells += [file_cell(p) for p in source_files()]
    cells += [new_markdown_cell("## Tests"), new_code_cell(TESTS), new_markdown_cell("## The study"),
              new_code_cell(RUN), new_markdown_cell("## Report"), new_code_cell(SHOW), new_code_cell(ZIP)]
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"  # fixed ids, so rebuilding gives the same file
    kernel = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python"}}
    notebook = new_notebook(cells=cells, metadata=kernel)
    nbformat.validate(notebook)
    return notebook


if __name__ == "__main__":
    NOTEBOOK.parent.mkdir(exist_ok=True)
    nbformat.write(build(), NOTEBOOK)
    print(f"Wrote {NOTEBOOK.relative_to(ROOT)}")
