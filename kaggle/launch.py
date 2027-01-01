"""Runs the notebook on Kaggle with the official Kaggle CLI.

python kaggle/launch.py smoke            a short check on 5 tuning questions (at most 1 hour)
python kaggle/launch.py full [--resume]  the whole study; needs a passed smoke run of the same code
python kaggle/launch.py status [smoke|full]
python kaggle/launch.py fetch [smoke|full]

Every push uses GPU quota, so this asks first. It never pushes again by itself.
Sign in to the Kaggle CLI beforehand. This script never reads or prints the credential.
"""
import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from src.data import code_hash, read_json, write_json  # noqa: E402

BUILD, OUTPUT = HERE / "build", HERE / "output"
LIMIT = {"smoke": 3600, "full": 12 * 3600}  # seconds; the study itself stops at its 11-hour budget


def cli(*arguments):
    """Run the Kaggle CLI from the same Python environment and return its output."""
    tool = Path(sys.executable).parent / "kaggle"
    done = subprocess.run([str(tool if tool.exists() else "kaggle"), *arguments], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(arguments[:2])} failed:\n{done.stdout}{done.stderr}")
    return done.stdout


def username():
    for line in cli("config", "view").splitlines():
        if line.strip().startswith("- username:"):
            name = line.split(":", 1)[1].strip()
            if name and name != "None":
                return name
    raise SystemExit("Sign in to the Kaggle CLI first (kaggle auth login).")


def kernel(kind):
    return f"{username()}/lost-or-late" + ("-smoke" if kind == "smoke" else "")


def smoke_problem(smoke=None, current=None):
    """Why a full run is not allowed yet, or None."""
    smoke = smoke if smoke is not None else read_json(ROOT / "smoke" / "smoke.json")
    if not smoke:
        return "No smoke result was found. Run 'smoke', then 'fetch smoke'."
    if not smoke["passed"]:
        return "The last smoke run failed."
    if smoke["code_hash"] != (current or code_hash()):
        return "The code changed after the smoke run. Run 'smoke' again."
    return None


def expected_time(kind):
    if kind == "smoke":
        return "roughly 10 to 30 minutes, limited to 1 hour"
    hours = read_json(ROOT / "smoke" / "smoke.json")["projected_hours"]
    return f"about {hours:.1f} hours of scoring plus loading, projected from the smoke run (budget 11 hours)"


def prepare(kind, resume, owner):
    """Write the notebook and its metadata to kaggle/build/<kind>."""
    import nbformat
    from make_notebook import build
    folder = BUILD / kind
    folder.mkdir(parents=True, exist_ok=True)
    meta = json.loads((HERE / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = f"{owner}/lost-or-late" + ("-smoke" if kind == "smoke" else "")
    meta["title"] = "Lost or late" + (" smoke" if kind == "smoke" else "")
    if resume:
        meta["kernel_sources"] = [f"{owner}/lost-or-late"]
    nbformat.write(build(kind), folder / meta["code_file"])
    write_json(folder / "kernel-metadata.json", meta)
    return folder


def push(kind, resume, yes):
    if kind == "full":
        problem = smoke_problem()
        if problem:
            raise SystemExit(f"The full run is not allowed yet. {problem}")
    print(f"This starts a new private Kaggle run ({kind}) on two T4 GPUs and uses GPU quota.")
    print(f"Expected time: {expected_time(kind)}.")
    if not yes and input("Type yes to start: ").strip().lower() != "yes":
        raise SystemExit("Nothing was started.")
    folder = prepare(kind, resume, username())
    answer = cli("kernels", "push", "-p", str(folder), "-t", str(LIMIT[kind]))
    print(answer)
    if "error" in answer.lower():
        raise SystemExit("Kaggle reported a problem. Nothing will be pushed again automatically.")
    write_json(BUILD / "last.json", {"kind": kind})


def last_kind(kind):
    return kind or read_json(BUILD / "last.json", {"kind": "full"})["kind"]


def unpack(archive, kind, root=ROOT):
    """Copy the results into the project. Local spelling marks and frozen settings are kept."""
    from src.analysis import spelling_status
    folder = "smoke/" if kind == "smoke" else "results/"
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if (n.startswith(folder) or n == "config/frozen.json") and ".." not in n]
        frozen = root / "config" / "frozen.json"
        if "config/frozen.json" in names and frozen.exists() and frozen.read_bytes() != z.read("config/frozen.json"):
            raise SystemExit("config/frozen.json already exists here and differs from the downloaded one. "
                             "Nothing was copied.")
        marks = root / "results" / "spelling_check.csv"
        checked = "not been checked" not in spelling_status(marks) or has_marks(marks)
        for name in names:
            if name == "results/spelling_check.csv" and checked:
                continue
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))
    return names


def has_marks(path):
    import csv
    if not path.exists():
        return False
    with open(path, encoding="utf-8", newline="") as f:
        return any(row["ok"].strip() for row in csv.DictReader(f))


def fetch(kind):
    name, folder = kernel(kind), OUTPUT / kind
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "log.txt"
    log.write_text(cli("kernels", "logs", name), encoding="utf-8")
    print(f"Log: {log.relative_to(ROOT)}")
    archive = folder / f"lost_or_late_{kind}.zip"
    archive.unlink(missing_ok=True)
    cli("kernels", "output", name, "-p", str(folder), "-o", "--file-pattern", rf".*lost_or_late_{kind}\.zip$")
    if not archive.exists():
        raise SystemExit("The run left no zip file. Read the log to find the cause, and fix it before pushing again.")
    names = unpack(archive, kind)
    print(f"Copied {len(names)} files.")
    if kind == "smoke":
        if "smoke/smoke.json" not in names:
            raise SystemExit("The smoke run stopped before writing its result. Read the log to find the cause.")
        print((ROOT / "smoke" / "smoke.json").read_text(encoding="utf-8"))
        print(smoke_problem() or "The smoke run passed. The full run is allowed.")
    else:
        subprocess.run([sys.executable, str(ROOT / "run.py"), "--stage", "report"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["smoke", "full", "status", "fetch"])
    parser.add_argument("kind", nargs="?", choices=["smoke", "full"], help="for status and fetch; default: the last push")
    parser.add_argument("--resume", action="store_true", help="attach the earlier full run's output and continue it")
    parser.add_argument("--yes", action="store_true", help="the author has already agreed to this push")
    args = parser.parse_args()
    if args.command in ("smoke", "full"):
        push(args.command, args.resume, args.yes)
    elif args.command == "status":
        print(cli("kernels", "status", kernel(last_kind(args.kind))))
    else:
        fetch(last_kind(args.kind))


if __name__ == "__main__":
    main()
