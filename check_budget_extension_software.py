"""Record focused CPU checks for the prospectively defined budget extension."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts/budget_extension_20261106"
MODULES = ("test_budget_extension_sampling", "test_budget_extension_study",
           "test_verify_budget_extension_study", "test_write_budget_extension_report")
SOURCES = ("budget_extension_sampling.py", "budget_extension_study.py", "train_budget_extension.py",
    "verify_budget_extension_study.py", "check_budget_extension_software.py",
    "controlled_sampling.py", "train_multitask.py", "training_callback_state.py",
    "siim_diversity_evaluation.py", "evaluate_siim_diversity_gpu.py",
    *(name + ".py" for name in MODULES))
REPORTING = ("write_budget_extension_report.py", "test_write_budget_extension_report.py",
             "write_source_allocation_report.py")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "status.json").exists() or (OUTPUT / "software_verification.json").exists():
        raise SystemExit("Existing run or software evidence is preserved.")
    hashes = {name: sha(ROOT / name) for name in SOURCES}
    reporting = {name: sha(ROOT / name) for name in REPORTING}
    started = datetime.now(timezone.utc).isoformat()
    log = OUTPUT / "software_checks.log"
    if log.exists():
        raise SystemExit("Existing test log is preserved.")
    command = [sys.executable, "-m", "unittest", "-v", *MODULES]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2",
               TF_NUM_INTEROP_THREADS="1", TF_NUM_INTRAOP_THREADS="2")
    with log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    output = log.read_text(encoding="utf-8")
    count = re.search(r"Ran (\d+) tests? in", output)
    unchanged = all(sha(ROOT / name) == value for name, value in {**hashes, **reporting}.items())
    passed = completed.returncode == 0 and count is not None and unchanged
    evidence = {"recorded_at": datetime.now(timezone.utc).isoformat(), "started_at": started,
        "checks": [{"name": "Pinned WSL prefix, scheduler, trigger, selection, evaluation and reporting guards",
                    "tests": int(count.group(1)) if count else None, "passed": passed,
                    "log": log.name, "runtime": "WSL pinned training environment; CPU tests"}],
        "logs_sha256": {log.name: sha(log)}, "pretraining_source_sha256": hashes,
        "reporting_source_sha256": reporting, "command": command,
        "note": "CUDA disabled for software tests only. Software checks do not establish predictive improvement."}
    (OUTPUT / "software_verification.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "tests": evidence["checks"][0]["tests"], "log": str(log)}))
    if not passed:
        print(output[-12000:])
        raise SystemExit(1)
