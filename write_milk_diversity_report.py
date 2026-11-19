"""Render completed and independently verified MILK diversity evidence only."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from write_source_allocation_report import (ROOT, VerifiedRecords, local_path, file_link,
    file_hash, table, percent, number, interval, fingerprint, eastern)
from write_bcn_aux_weight_report import selection_support, inner_metrics

STUDY=ROOT/'artifacts/milk_diversity_20261107'
REPORT=ROOT/'MILK_DIVERSITY_STUDY_20261107.md'


def metric_table(rows):
    return table(['Arm/cohort','Sensitivity','Specificity','Precision','Accuracy','Balanced accuracy',
        'PR-AUC (AP)','ROC-AUC','[[TN,FP],[FN,TP]]'],
        [[label,*[percent(m[k]) for k in ('sensitivity','specificity','precision','accuracy','balanced_accuracy')],
          number(m['pr_auc']),number(m['roc_auc']),m['confusion_matrix']] for label,m in rows])


def validate_decision(plan,result,pairs):
    seeds=result.get('completed_seeds')
    if seeds not in ([42],[42,137,314]) or set(pairs)!=set(seeds):
        raise ValueError('Unexpected completed seeds.')
    if result.get('independent_confirmation') is not False or result.get('automatic_promotion') is not False:
        raise ValueError('Unexpected independent confirmation/promotion claim.')
    for seed,pair in pairs.items():
        report=pair['report']
        if report['seed']!=seed or report['plan_fingerprint']!=fingerprint(plan):
            raise ValueError('Pair differs from frozen plan.')
        if report.get('outer_evaluation_skipped'):
            if report.get('pilot_success') is not False or pair.get('diagnostic') is None:
                raise ValueError('Rejected inner pair needs descriptive reporting without success claim.')
        else:
            if set(report.get('scoring',{}))!={'control','candidate','natural_reference'}:
                raise ValueError('Scored pair lacks required comparators.')
    if not pairs[42]['report']['pilot_success'] and (seeds!=[42] or result['decision'].get('accepted') is not False):
        raise ValueError('Failed pilot exceeded stopping rule.')
    if pairs[42]['report']['pilot_success'] and seeds!=[42,137,314]:
        raise ValueError('Promising pilot requires both matched repeats.')


def load(study=STUDY):
    study=Path(study).resolve(); reader=VerifiedRecords(study)
    complete=reader.json(study/'study_complete.json')
    if complete.get('status')!='complete': raise ValueError('Study incomplete.')
    plan=reader.json(study/'experiment_plan.json'); result=reader.json(study/'study_result.json')
    support=selection_support(reader.rows(study/'data/model_selection_manifest.csv'))
    pairs={}
    for seed in result['completed_seeds']:
        directory=study/f'seed_{seed}'
        report=reader.json(directory/'report.json'); arms={}
        for arm in ('control','candidate'):
            base=directory/arm; reused=seed==42 and arm=='control'
            if reused:
                external=reader.json(base/'external_control.json')
                base=local_path(external['origin_control_directory'])
            marker=reader.json(base/'training_complete.json'); run=local_path(marker['run_dir'])
            selection=reader.json(base/'selection.json')
            if selection.get('calibration_or_scoring_used') is not False: raise ValueError('Unclean selection.')
            arms[arm]=dict(run=run,reused=reused,selection=selection,history=reader.rows(run/'training_history.csv'),
                attempts=reader.json(base/'training.attempts.json'),
                budgets={s:reader.json(run/f'sampling_budget_{s}.json') for s in ('head','finetune')})
        diagnostic=None
        if report['outer_evaluation_skipped']:
            diagnostic=reader.json(study/f'postdecision_selection/seed_{seed}/descriptive_report.json')
            reader.json(study/f'postdecision_selection/seed_{seed}/diagnostics_complete.json')
            if diagnostic.get('decision_feedback') is not False or diagnostic.get('thresholds_refitted') is not False:
                raise ValueError('Postdecision diagnostics refit/changed operating decisions.')
        pairs[seed]=dict(report=report,arms=arms,diagnostic=diagnostic)
    validate_decision(plan,result,pairs)
    return dict(study=study,complete=complete,plan=plan,result=result,pairs=pairs,support=support,
        evidence_sha256={str(p):v for p,v in reader.used.items()},verification=reader.verification)


def render(bundle):
    study,plan,result,pairs=[bundle[k] for k in ('study','plan','result','pairs')]
    accepted=result['decision'].get('accepted',False)
    lines=['**Bounded MILK10k diversity study — November 7, 2026**',
        'The fixed MILK candidate '+('passed the repeated-seed development criteria.' if accepted else 'was rejected under the predefined rules.'),
        'These are reused development cohorts. No independent clinical confirmation or released-model replacement follows.',
        'Completed '+eastern(bundle['complete'].get('completed_at'))+'. '+file_link('Frozen plan',study/'experiment_plan.json')+'; '+file_link('Decision',study/'study_result.json')+'.',
        '**Hypothesis and controlled change**',plan['hypothesis'],
        'Start from each matched control draw schedule and replace exactly 25% of each binary-class stage budget with eligible MILK images of the same diagnosis. Largest-remainder allocation across supported source/diagnosis strata preserves every binary/diagnosis position; UNKNOWN control draws remain unchanged. No replacement-fraction search was run.',
        'Architecture, preprocessing, losses, augmentation, optimizer, metadata policy and training budget are matched. Both models initialize from fresh ImageNet EfficientNetV2-B1 weights. Seed 42 reuses the verified completed clean control; the natural reference has a longer training budget and serves as an additional absolute comparator. Archived v0.1 is not an initialization or valid confirmation reference.',
        'Quality review excludes overlap flags, altered images, non-histopathology or unresolved binary labels, metastatic melanoma from this primary-lesion pilot, and unsupported auxiliary diagnoses from this diagnosis-matched intervention. Original labels/masks and exclusion reasons remain preserved. Brightness, contrast and blur flags alone are not grounds to discard difficult cases. Missing MILK patient identifiers prevent a complete patient-independence claim.',
        file_link('Quality review and eligibility evidence',study/'quality/quality_complete.json')+'.',
        '**Frozen evaluation and stopping rules**',
        'The selected checkpoint must strictly improve inner specificity at 95% sensitivity before new calibration/scoring inference. Separate calibration groups set a global 97.5%-recall threshold before scoring. Acceptance requires at least 95% scored melanoma sensitivity, no additional total misses, at least 20% fewer false positives versus both matched control and natural reference, higher accuracy and balanced accuracy, source sensitivity/specificity losses no worse than 3 percentage points and at most one extra source miss, and strictly higher BCN specificity. A passing pilot triggers exactly seeds 137 and 314; no other candidate or seed search is allowed.',
        'Completed seeds: '+', '.join(map(str,result['completed_seeds']))+'. Unattempted seeds: '+(', '.join(map(str,result['unattempted_seeds'])) or 'none')+'.',
        'Decision reason: '+result['decision'].get('reason','See the complete repeated-seed gate record.')]
    for seed,pair in pairs.items():
        lines.append(f'**Seed {seed}: matched training and checkpoint selection**')
        lines.append(table(['Arm','New training','Selected checkpoint','Stage/epoch','Consumed image draws','Training attempts'],[
            [arm,not record['reused'],record['selection']['selected']['sha256'],
             f"{record['selection']['selected']['stage']} / {record['selection']['selected']['epoch_one_based']}",
             sum(x['image_draws'] for x in record['budgets'].values()),len(record['attempts']['attempts'])]
            for arm,record in pair['arms'].items()]))
        inner=[(a,inner_metrics(r,bundle['support'])) for a,r in pair['arms'].items()]
        lines += ['Selected-epoch aggregate inner metrics (selection-biased):',metric_table(inner)]
        report=pair['report']
        if report['outer_evaluation_skipped']:
            diag=pair['diagnostic']
            lines += ['The inner gate failed. No new calibration/scoring inference was run for this pair. After the study decision was finalized, the fixed selected models were evaluated only on their existing inner-selection cohort for source-level reporting. These results cannot revise the rejection or establish generalization.',
                'Logged selected-epoch thresholds: '+str(diag['thresholds'])+'.',
                'Postdecision predictions use the logged selected-epoch threshold; no threshold refit. Descriptive intervals use 2,000 paired recorded-group bootstrap samples at those fixed thresholds and are conditional on the selected models. They do not account for checkpoint/operating-point selection bias.']
            for source,values in diag['slices'].items():
                lines += [f'Inner cohort: {source}.',metric_table(list(values['metrics'].items())),
                    table(['Candidate minus control','Descriptive 95% interval'],[[k,interval(v)] for k,v in values['paired_difference_intervals'].items()])]
        else:
            lines += ['Separate scored development cohort at frozen calibration thresholds: '+str(report['thresholds'])+'.',metric_table([(a,v['metrics']) for a,v in report['scoring'].items()])]
            for source in sorted(report['scoring']['control']['by_source']):
                lines += [f'Scored source: {source}.',metric_table([(a,v['by_source'][source]) for a,v in report['scoring'].items()])]
            lines.append(table(['Comparator','FP reduction','Passed','Failed gates'],[[ref,percent(v['false_positive_reduction_fraction']),v['passed'],', '.join(k for k,x in v['gates'].items() if not x) or 'none'] for ref,v in report['comparisons'].items()]))
            lines += [report['bootstrap']['method'],table(['Comparator','Metric','Paired 95% interval'],[[ref,k,interval(v, suffix='%' if k == 'false_positive_reduction_fraction' else 'pp')] for ref,values in report['bootstrap']['comparisons'].items() for k,v in values.items()])]
    lines += ['**Interpretation and limits**',
        ('The repeated comparison supports a development gain under this fixed recipe; independent prospective confirmation remains outstanding.' if accepted else
         'This single fixed diversity intervention did not meet the predefined improvement requirements. The negative result does not establish a technological ceiling or prove that all additional data are useless. The remaining problem is transfer of diagnostically useful separation to difficult BCN lesions while protecting the melanoma score tail. The study does not distinguish limited training budget, unresolved source/patient structure or residual morphology/label ambiguity as a unique cause.'),
        'The finite study is complete. No test/HIBA/protected external outcomes tuned the model or threshold. No unreported fraction, architecture, ensemble, preprocessing, loss or seed search followed failure.',
        file_link('Independent final verification',study/'final_verification.json')+'. '+file_link('Software checks and attempt history',study/'software_verification.json')+'.']
    return '\n\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--study',type=Path,default=STUDY)
    parser.add_argument('--report',type=Path,default=REPORT); args=parser.parse_args()
    bundle=load(args.study); encoded=render(bundle).encode('utf-8')
    if args.report.exists() and args.report.read_bytes()!=encoded: raise ValueError('Existing differing report preserved.')
    args.report.write_bytes(encoded)
    provenance=dict(report_sha256=hashlib.sha256(encoded).hexdigest(),report_path=str(args.report.resolve()),
        renderer_sha256=file_hash(Path(__file__)),evidence_sha256=bundle['evidence_sha256'],
        decision_changed=False,training_started_by_renderer=False,independent_confirmation=False)
    destination=args.study/'report_provenance.json'
    if destination.exists() and json.loads(destination.read_text(encoding='utf-8'))!=provenance: raise ValueError('Existing differing provenance preserved.')
    destination.write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps(dict(report=str(args.report),sha256=provenance['report_sha256'])))


if __name__=='__main__': main()
