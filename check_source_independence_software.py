"""Capture the focused CPU software suite in the pinned experiment environment."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "artifacts/source_independence_20261106"
MODULES = (
    "test_source_independence_audit", "test_source_independence_study",
    "test_verify_source_independence_study", "test_write_source_independence_report",
    "test_controlled_sampling", "test_siim_diversity_evaluation", "test_evaluate_siim_diversity_gpu",
)
SOURCES = (
    "source_independence_audit.py", "source_allocation_audit.py", "source_independence_study.py",
    "verify_source_independence_study.py", "controlled_sampling.py", "siim_diversity_evaluation.py",
    "evaluate_siim_diversity_gpu.py", "check_source_independence_software.py",
    *(name + ".py" for name in MODULES),
)
REPORTING = ("write_source_allocation_report.py", "write_source_independence_report.py",
             "test_write_source_independence_report.py")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "status.json").exists() or (OUTPUT / "software_verification.json").exists():
        raise SystemExit("Existing run/software evidence is preserved; do not overwrite it.")
    hashes = {name: sha(ROOT / name) for name in SOURCES}
    reporting = {name: sha(ROOT / name) for name in REPORTING}
    started = datetime.now(timezone.utc).isoformat()
    log = OUTPUT / "software_checks.log"
    if log.exists():
        raise SystemExit("Existing test log is preserved.")
    command = [sys.executable, "-m", "unittest", "-v", *MODULES]
    with log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    output = log.read_text(encoding="utf-8")
    import re
    count = re.search(r"Ran (\d+) tests? in", output)
    unchanged = all(sha(ROOT / name) == value for name, value in {**hashes, **reporting}.items())
    passed = completed.returncode == 0 and count is not None and unchanged
    evidence = {"recorded_at": datetime.now(timezone.utc).isoformat(), "started_at": started,
        "checks": [{"name": "Pinned WSL audit, driver, verifier, report, sampling and evaluation guards",
                    "tests": int(count.group(1)) if count else None, "passed": passed,
                    "log": log.name, "runtime": "WSL pinned training environment"}],
        "logs_sha256": {log.name: sha(log)}, "pretraining_source_sha256": hashes,
        "reporting_source_sha256": reporting, "command": command,
        "note": "CPU guard tests can disable CUDA. Software checks do not establish predictive improvement."}
    (OUTPUT / "software_verification.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "tests": evidence["checks"][0]["tests"], "log": str(log)}))
    if not passed:
        print(output[-12000:])
        raise SystemExit(1)
