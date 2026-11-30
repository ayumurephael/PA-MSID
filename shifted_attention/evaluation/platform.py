"""Run the platform's frozen benchmark dispatcher with PA-MSID source provenance.

Pass the standard evaluate.py options. RESEARCH_PLATFORM names the frozen cloud
platform. --model-api is always enabled for the three paper-extension suites.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .assets import digest, save_json


def source_identity(model_root):
    files = {}
    for package in ("pa_msid", "shifted_attention"):
        src = model_root / package
        if not (src / "__init__.py").is_file():
            raise FileNotFoundError(f"expected source package {src}")
        for path in sorted(src.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".json", ".csv"}:
                files[path.relative_to(model_root).as_posix()] = digest(path)
    payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"source_sha256": hashlib.sha256(payload).hexdigest(), "files": files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-code", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-api", action="store_true")
    parser.add_argument("--suite", choices=("all","tsb","timercd","core","swat-point","wadi-point",
                                             "sparce","slrca","aerca"), required=True)
    opts, rest = parser.parse_known_args(argv)
    if not os.environ.get("RESEARCH_PLATFORM"):
        parser.error("set RESEARCH_PLATFORM to the frozen platform directory")
    base = Path(os.environ["RESEARCH_PLATFORM"]).resolve(strict=True)
    script = base / "evaluation" / "evaluate.py"
    if not script.is_file():
        parser.error(f"missing platform entry point {script}")
    model = opts.model_code.resolve(strict=True)
    if not Path(__file__).resolve().is_relative_to(model):
        parser.error("invoke the installed wrapper from the selected --model-code checkout")
    ckpt = opts.checkpoint.resolve(strict=True)
    out = opts.output.resolve()
    experiments = (base / "experiments").resolve()
    if not out.is_relative_to(experiments) or len(out.relative_to(experiments).parts) < 2:
        parser.error("output must be under experiments/EXPERIMENT/")
    cmd = [sys.executable,str(script),"--suite",opts.suite,"--model-code",str(model),
           "--checkpoint",str(ckpt),"--output",str(out),"--model-api",*rest]
    if "--check-only" not in rest:
        import fcntl  # The frozen platform is Linux-only.
        out.mkdir(parents=True, exist_ok=True)
        note = out / "pa-msid-source.json"
        identity = dict(**source_identity(model), checkpoint_sha256=digest(ckpt),
                        dispatcher_sha256=digest(script), export_sha256=digest(script.with_name("export_scores.py")))
        with (out / ".pa-source.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if note.exists():
                if json.loads(note.read_bytes()) != identity:
                    raise ValueError("existing evaluation uses different PA-MSID code, checkpoint, or protocol")
            else:
                if any(x.name != ".pa-source.lock" for x in out.iterdir()):
                    raise ValueError("existing evaluation is missing its PA-MSID source binding; use a fresh output")
                save_json(note, identity)
    subprocess.run(cmd, check=True, cwd=model)


if __name__ == "__main__":
    main()
