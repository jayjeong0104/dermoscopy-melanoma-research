"""Run and preserve the fixed contrast study's checks before freezing its plan."""
from datetime import datetime, timezone
from importlib.metadata import version
import os
import re
import subprocess
import sys

from compare_model_runs import file_hash
from foundation_common import save_json
from contrast_correction_study import CODE, OUTPUT, ROOT

MODULES = (
    'test_fit_regime_audit', 'test_augmentation_preprocessing_audit',
    'test_train_contrast_correction', 'test_contrast_storage',
    'test_contrast_correction_study', 'test_verify_contrast_correction_study',
    'test_evaluate_contrast_selection_postdecision', 'test_write_fit_contrast_report',
    'test_controlled_sampling', 'test_siim_diversity_evaluation',
    'test_evaluate_siim_diversity_gpu',
)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / 'experiment_plan.json').exists() or (OUTPUT / 'software_verification.json').exists():
        raise SystemExit('Preserve the existing frozen plan or completed software evidence.')
    pins = {'tensorflow': '2.21.0', 'keras': '3.15.1'}
    actual = {name: version(name) for name in pins}
    if actual != pins or sys.platform != 'linux':
        raise SystemExit('Use the original pinned WSL runtime: ' + str(actual))
    attempts = OUTPUT / 'software_attempts'
    attempts.mkdir(exist_ok=True)
    number = 1
    while any((attempts / f'attempt_{number}.{suffix}').exists() for suffix in ('log', 'json')):
        number += 1
    log = attempts / f'attempt_{number}.log'
    hashes = {name: file_hash(ROOT / name) for name in CODE}
    command = [sys.executable, '-m', 'unittest', '-v', *MODULES]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', RUN_PINNED_CONTRAST_TF_TESTS='1',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               TF_NUM_INTEROP_THREADS='1', TF_NUM_INTRAOP_THREADS='2')
    started = datetime.now(timezone.utc).isoformat()
    with log.open('x', encoding='utf-8') as handle:
        run = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    output = log.read_text(encoding='utf-8')
    count = re.search(r'Ran (\d+) tests? in', output)
    stable = all(file_hash(ROOT / name) == value for name, value in hashes.items())
    passed = run.returncode == 0 and count is not None and stable
    name = log.relative_to(OUTPUT).as_posix()
    evidence = dict(recorded_at=datetime.now(timezone.utc).isoformat(), started_at=started,
        attempt=number, runtime_versions=actual, python=sys.version, command=command,
        checks=[dict(name='Pinned CPU fit audit, contrast, storage, protocol, evaluation and reporting checks',
                     tests=int(count.group(1)) if count else None, passed=passed, log=name)],
        logs_sha256={name: file_hash(log)}, pretraining_source_sha256=hashes,
        reporting_source_sha256={name: hashes[name] for name in CODE if 'report' in name or 'postdecision' in name},
        source_stability_passed=stable,
        note='All attempts retained. Software checks do not establish predictive improvement.')
    save_json(attempts / f'attempt_{number}.json', evidence)
    if passed:
        evidence['attempt_records_sha256'] = {
            path.relative_to(OUTPUT).as_posix(): file_hash(path)
            for path in sorted(attempts.glob('attempt_*.json'))}
        save_json(OUTPUT / 'software_verification.json', evidence)
    print(dict(passed=passed, tests=evidence['checks'][0]['tests'], log=str(log)), flush=True)
    if not passed:
        print(output[-12000:])
        raise SystemExit(1)


if __name__ == '__main__':
    main()
