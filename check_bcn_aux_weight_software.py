"""Preserve every pinned CPU check attempt before the BCN auxiliary-loss study freezes."""
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import sys

from compare_model_runs import file_hash
from foundation_common import save_json
from bcn_aux_weight_study import CODE, OUTPUT, ROOT

MODULES = ("test_bcn_remaining_aux_audit",
    "test_bcn_aux_weight_study", "test_verify_bcn_aux_weight_study", "test_write_bcn_aux_weight_report",
    "test_controlled_sampling", "test_siim_diversity_evaluation", "test_evaluate_siim_diversity_gpu")
REPORTING = ("write_bcn_aux_weight_report.py", "test_write_bcn_aux_weight_report.py", "write_source_allocation_report.py")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT/"status.json").exists() or (OUTPUT/"software_verification.json").exists():
        raise SystemExit("Existing run or finalized software evidence is preserved.")
    attempts = OUTPUT/"software_attempts"; attempts.mkdir(exist_ok=True)
    number = 1
    while (attempts/f"attempt_{number}.log").exists() or (attempts/f"attempt_{number}.json").exists():
        number += 1
    log = attempts/f"attempt_{number}.log"
    hashes = {name: file_hash(ROOT/name) for name in CODE}
    reporting = {name: file_hash(ROOT/name) for name in REPORTING}
    started = datetime.now(timezone.utc).isoformat()
    command = [sys.executable, "-m", "unittest", "-v", *MODULES]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
        TF_NUM_INTEROP_THREADS="1", TF_NUM_INTRAOP_THREADS="2")
    with log.open("x", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    output = log.read_text(encoding="utf-8"); count = re.search(r"Ran (\d+) tests? in", output)
    unchanged = all(file_hash(ROOT/name) == value for name,value in {**hashes, **reporting}.items())
    passed = result.returncode == 0 and count is not None and unchanged
    name = log.relative_to(OUTPUT).as_posix()
    evidence = {"recorded_at": datetime.now(timezone.utc).isoformat(), "started_at": started,
        "attempt": number, "checks": [{"name": "Pinned CPU fitting-gradient audit, fixed auxiliary-weight increase, exact matching, evaluation and reporting guards",
            "tests": int(count.group(1)) if count else None, "passed": passed, "log": name,
            "runtime": "WSL pinned training environment; CPU tests"}],
        "logs_sha256": {name: file_hash(log)}, "pretraining_source_sha256": hashes,
        "reporting_source_sha256": reporting, "command": command,
        "note": "Every attempt preserved. Software checks establish implementation guards, not predictive improvement."}
    save_json(attempts/f"attempt_{number}.json", evidence)
    if passed:
        evidence["attempt_records_sha256"] = {p.relative_to(OUTPUT).as_posix(): file_hash(p) for p in sorted(attempts.glob("attempt_*.json"))}
        save_json(OUTPUT/"software_verification.json", evidence)
    print({"passed": passed, "tests": evidence["checks"][0]["tests"], "log": str(log)}, flush=True)
    if not passed:
        print(output[-12000:]); raise SystemExit(1)


if __name__ == "__main__":
    main()
