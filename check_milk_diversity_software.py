"""Preserve pinned-runtime software evidence before freezing the MILK pilot."""
from datetime import datetime, timezone
import os
import re
import subprocess
import sys
from compare_model_runs import file_hash
from foundation_common import save_json
from milk_diversity_study import CODE, OUTPUT, ROOT

MODULES = ('test_prepare_milk_quality','test_milk_diversity_sampling','test_milk_diversity_study',
    'test_verify_milk_diversity_study','test_write_milk_diversity_report',
    'test_evaluate_milk_selection_postdecision','test_controlled_sampling',
    'test_siim_diversity_evaluation','test_evaluate_siim_diversity_gpu')
REPORTING = ('write_milk_diversity_report.py','test_write_milk_diversity_report.py',
    'write_source_allocation_report.py','evaluate_milk_selection_postdecision.py',
    'test_evaluate_milk_selection_postdecision.py')


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'experiment_plan.json').exists() or (OUTPUT/'software_verification.json').exists():
        raise SystemExit('Frozen plan or finalized software evidence exists; preserve it.')
    attempts=OUTPUT/'software_attempts'; attempts.mkdir(exist_ok=True)
    number=1
    while (attempts/f'attempt_{number}.log').exists() or (attempts/f'attempt_{number}.json').exists(): number+=1
    log=attempts/f'attempt_{number}.log'
    hashes={n:file_hash(ROOT/n) for n in CODE}; reporting={n:file_hash(ROOT/n) for n in REPORTING}
    command=[sys.executable,'-m','unittest','-v',*MODULES]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
        TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='2')
    started=datetime.now(timezone.utc).isoformat()
    with log.open('x',encoding='utf-8') as handle:
        run=subprocess.run(command,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
    output=log.read_text(encoding='utf-8'); count=re.search(r'Ran (\d+) tests? in',output)
    stable=all(file_hash(ROOT/n)==v for n,v in {**hashes,**reporting}.items())
    passed=run.returncode==0 and count is not None and stable
    name=log.relative_to(OUTPUT).as_posix()
    evidence=dict(recorded_at=datetime.now(timezone.utc).isoformat(),started_at=started,attempt=number,
        checks=[dict(name='Pinned CPU quality, matched replacement, evaluation, reporting and integrity guards',
          tests=int(count.group(1)) if count else None,passed=passed,log=name,runtime='WSL pinned training environment; CPU tests')],
        logs_sha256={name:file_hash(log)},pretraining_source_sha256=hashes,reporting_source_sha256=reporting,
        command=command,source_stability_passed=stable,note='All attempts retained; checks establish software behavior, not predictive improvement.')
    save_json(attempts/f'attempt_{number}.json',evidence)
    if passed:
        evidence['attempt_records_sha256']={p.relative_to(OUTPUT).as_posix():file_hash(p) for p in sorted(attempts.glob('attempt_*.json'))}
        save_json(OUTPUT/'software_verification.json',evidence)
    print(dict(passed=passed,tests=evidence['checks'][0]['tests'],log=str(log)),flush=True)
    if not passed:
        print(output[-10000:]); raise SystemExit(1)


if __name__=='__main__': main()
