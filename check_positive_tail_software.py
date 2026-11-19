"""Record bounded positive-group study checks in the pinned CPU environment."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts/positive_tail_20261106"
MODULES = (
    "test_positive_tail_audit", "test_positive_tail_sampling",
    "test_positive_tail_study", "test_verify_positive_tail_study",
    "test_write_positive_tail_report", "test_controlled_sampling",
    "test_siim_diversity_evaluation", "test_evaluate_siim_diversity_gpu",
)
SOURCES = (
    "positive_tail_audit.py", "positive_tail_sampling.py", "positive_tail_study.py",
    "train_positive_tail.py", "verify_positive_tail_study.py",
    "check_positive_tail_software.py", "controlled_sampling.py", "train_multitask.py",
    "siim_diversity_evaluation.py", "evaluate_siim_diversity_gpu.py",
    *(name + ".py" for name in MODULES),
)
REPORTING = ("write_positive_tail_report.py", "test_write_positive_tail_report.py",
             "write_source_allocation_report.py")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "status.json").exists() or (OUTPUT / "software_verification.json").exists():
        raise SystemExit("Existing run or finalized software evidence is preserved.")
    attempts = OUTPUT / "software_attempts"
    attempts.mkdir(exist_ok=True)
    number = 1
    while (attempts / f"attempt_{number}.log").exists() or (attempts / f"attempt_{number}.json").exists():
        number += 1
    log = attempts / f"attempt_{number}.log"
    hashes = {name: sha(ROOT / name) for name in SOURCES}
    reporting = {name: sha(ROOT / name) for name in REPORTING}
    started = datetime.now(timezone.utc).isoformat()
    command = [sys.executable, "-m", "unittest", "-v", *MODULES]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", TF_NUM_INTEROP_THREADS="1", TF_NUM_INTRAOP_THREADS="2")
    with log.open("x", encoding="utf-8") as handle:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    output = log.read_text(encoding="utf-8")
    count = re.search(r"Ran (\d+) tests? in", output)
    unchanged = all(sha(ROOT / name) == value for name, value in {**hashes, **reporting}.items())
    passed = completed.returncode == 0 and count is not None and unchanged
    log_name = log.relative_to(OUTPUT).as_posix()
    evidence = {"recorded_at": datetime.now(timezone.utc).isoformat(), "started_at": started,
        "attempt": number, "checks": [{
            "name": "Pinned WSL positive-group audit, exact negative schedule, selection, evaluation and reporting guards",
            "tests": int(count.group(1)) if count else None, "passed": passed,
            "log": log_name, "runtime": "WSL pinned training environment; CPU tests"}],
        "logs_sha256": {log_name: sha(log)}, "pretraining_source_sha256": hashes,
        "reporting_source_sha256": reporting, "command": command,
        "note": "Every software attempt is retained. CUDA is disabled for tests only. Software checks do not establish predictive improvement."}
    attempt_path = attempts / f"attempt_{number}.json"
    attempt_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    if passed:
        evidence["attempt_records_sha256"] = {
            path.relative_to(OUTPUT).as_posix(): sha(path)
            for path in sorted(attempts.glob("attempt_*.json"))}
        (OUTPUT / "software_verification.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "tests": evidence["checks"][0]["tests"], "log": str(log)}))
    if not passed:
        print(output[-12000:])
        raise SystemExit(1)
