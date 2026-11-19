#!/usr/bin/env bash
set -euo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
output="$project/artifacts/training_error_study_20261104/audit"
cd "$project"
mkdir -p "$output"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=2 TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_GPU_ALLOCATOR=cuda_malloc_async
if [[ "${1:-}" == "--worker" ]]; then
  bash "$project/run_wsl_python.sh" "$project/run_training_only_audit.py" --output "$output"
  bash "$project/run_wsl_python.sh" "$project/audit_training_errors_20261104.py" --audit-root "$output"
  exit 0
fi
nohup setsid bash "$project/launch_training_only_audit.sh" --worker >> "$output/driver.log" 2>&1 < /dev/null &
pid=$!
sleep 3
if ! kill -0 "$pid" 2>/dev/null; then
  wait "$pid"
  exit 0
fi
printf 'Training-only audit launcher PID: %s\nLog: %s\n' "$pid" "$output/driver.log"
