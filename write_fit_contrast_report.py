"""Render only completed, independently verified fit/contrast development evidence."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from contrast_storage import ScopedStorage, canonical_relative
from write_source_allocation_report import ROOT, file_hash, file_link, table, percent, number, eastern, fingerprint
from write_bcn_aux_weight_report import inner_metrics, selection_support

STUDY=ROOT/'artifacts/contrast_correction_20261108'
FIT=ROOT/'artifacts/fit_regime_20261108'
REPORT=ROOT/'FIT_CONTRAST_STUDY_20261108.md'
SHORT_CONTROL_SHA='4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f'
LABELS={'control':'Matched control','candidate_018':'Symmetric contrast 0.18','candidate_010':'Symmetric contrast 0.10',
        'candidate':'Frozen winning contrast','natural_reference':'Natural reference'}


class Evidence:
    def __init__(self,study):
        self.scope=ScopedStorage();path=study/'verification.json'
        self.verification=json.loads(path.read_text(encoding='utf-8'))
        if self.verification.get('status')!='passed' or self.verification.get('issues')!=[]:
            raise ValueError('Completed independent verification must pass without issues')
        self.checked={};self.used={str(path):file_hash(path)}
        for name,expected in self.verification.get('checked_sha256',{}).items():
            canonical_relative(name);self.checked[self.scope.resolve({'storage_root':'project','relative_path':name})]=expected
        for binding in self.verification.get('checked_training_bindings',[]):
            if binding.get('storage_root')!='training':raise ValueError('Unexpected external binding root')
            self.checked[self.scope.resolve(binding)]=binding['sha256']
        if not self.checked:raise ValueError('Independent verification lacks evidence hashes')
    def text(self,path):
        path=self.scope.resolve(path,must_exist=True)
        if path.suffix not in ('.json','.csv','.log','.md'):raise ValueError('Renderer accepts only small text evidence')
        expected=self.checked.get(path)
        if expected is None or file_hash(path)!=expected:raise ValueError('Unverified or changed report evidence: '+str(path))
        self.used[str(path)]=expected;return path.read_text(encoding='utf-8-sig')
    def json(self,path):return json.loads(self.text(path))
    def rows(self,path):return list(csv.DictReader(io.StringIO(self.text(path))))


def fit_metric_map(raw):
    """Map recorded diagnostic metrics explicitly; do not confuse AP with ROC-AUC."""
    if not raw.get('rows'):return None
    (tn,fp),(fn,tp)=raw['confusion_matrix'];total=tn+fp+fn+tp
    if total!=raw['rows'] or any(not isinstance(x,int) or x<0 for x in (tn,fp,fn,tp)):
        raise ValueError('Diagnostic confusion matrix/count mismatch')
    sensitivity=tp/(tp+fn) if tp+fn else None;specificity=tn/(tn+fp) if tn+fp else None
    for key,expected in [('sensitivity',sensitivity),('specificity',specificity)]:
        if (expected is None)!=(raw[key] is None) or (expected is not None and not math.isclose(raw[key],expected,abs_tol=1e-12)):
            raise ValueError('Diagnostic rate/count mismatch')
    return dict(sensitivity=sensitivity,specificity=specificity,precision=tp/(tp+fp) if tp+fp else 0.,
        accuracy=(tp+tn)/total,balanced_accuracy=(sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None,
        pr_auc=raw['average_precision'],roc_auc=raw['ROC_AUC'],confusion_matrix=raw['confusion_matrix'])


def metric_table(values):
    return table(['Arm/cohort','Sensitivity','Specificity','Precision','Accuracy','Balanced accuracy','PR-AUC (AP)','ROC-AUC','[[TN,FP],[FN,TP]]'],
        [[label,*[percent(metrics[key]) for key in ('sensitivity','specificity','precision','accuracy','balanced_accuracy')],
          number(metrics['pr_auc']),number(metrics['roc_auc']),metrics['confusion_matrix']] for label,metrics in values if metrics is not None])


def interval_text(value,metric):
    if value.get('lower_95') is None or value.get('upper_95') is None:return 'undefined (insufficient bootstrap support)'
    unit='%' if metric=='false_positive_reduction_fraction' else 'pp'
    return f"{100*value['lower_95']:+.2f} to {100*value['upper_95']:+.2f} {unit}"


def fit_gap_text(metric,value):
    interval=value['percentile_95_interval'];rate=metric.startswith('macro_');scale=100 if rate else 1;unit=' pp' if rate else ''
    point=f"{scale*value['point']:+.4f}{unit}"
    bounds='undefined' if interval is None else f'{scale*interval[0]:+.4f} to {scale*interval[1]:+.4f}{unit}'
    return point,bounds


def validate_bundle(bundle):
    result=bundle['result'];pairs=bundle['pairs'];seeds=result['completed_seeds']
    if seeds not in ([42],[42,137,314]) or set(pairs)!=set(seeds):raise ValueError('Unexpected completed seed set')
    if result.get('independent_confirmation') is not False or result.get('automatic_promotion') is not False or result.get('runner_up_scored') is not False:
        raise ValueError('Unexpected confirmation, promotion, or runner-up fallback')
    if sorted(result.get('candidate_strengths_attempted',[]))!=[.10,.18]:raise ValueError('Both fixed pilot strengths must be reported')
    if set(pairs[42]['arms'])!={'control','candidate_018','candidate_010'}:raise ValueError('Missing pilot arm evidence')
    if bundle['fit']['status']!='complete' or bundle['augmentation'].get('model_predictions') is not False:
        raise ValueError('Diagnostic evidence incomplete or wrong scope')
    for seed,pair in pairs.items():
        report=pair['report'];diagnostic=pair['diagnostic']
        if report['seed']!=seed or report['plan_fingerprint']!=fingerprint(bundle['plan']):raise ValueError('Pair differs from frozen plan')
        if report['winner_arm']!=result['winner_arm'] or report['contrast_strength']!=result['contrast_strength']:
            raise ValueError('Strength changed after pilot selection')
        if diagnostic.get('decision_feedback') is not False or diagnostic.get('thresholds_refitted') is not False:
            raise ValueError('Postdecision reporting changed policy')
        if set(diagnostic['thresholds'])!=set(pair['arms']):raise ValueError('Not every attempted arm received inner reporting')
        if report['outer_evaluation_skipped']:
            if report['pilot_success'] is not False or report.get('scoring'):raise ValueError('Unscored pair cannot succeed or acquire scores')
        elif set(report['scoring'])!={'control','candidate','natural_reference'}:raise ValueError('Missing scored comparators')
    if not pairs[42]['report']['pilot_success'] and (seeds!=[42] or result['decision']['accepted'] is not False):
        raise ValueError('Failed pilot exceeded stopping rule')
    if pairs[42]['report']['pilot_success'] and seeds!=[42,137,314]:raise ValueError('Passing pilot lacks required repeats')


def load(study=STUDY):
    study=Path(study).resolve()
    if study!=STUDY.resolve():raise ValueError('Only the fixed contrast study is supported')
    evidence=Evidence(study);complete=evidence.json(study/'study_complete.json')
    if complete.get('status')!='complete':raise ValueError('Study has not completed')
    plan=evidence.json(study/'experiment_plan.json');result=evidence.json(study/'study_result.json')
    for name,expected in plan['code_sha256'].items():
        canonical_relative(name)
        if file_hash(ROOT/name)!=expected:raise ValueError('Frozen reporting/study source changed: '+name)
    fit=evidence.json(FIT/'analysis.json');evidence.json(FIT/'analysis_complete.json');fit_plan=evidence.json(FIT/'audit_plan.json')
    if fit_plan['model_sha256']!=SHORT_CONTROL_SHA:raise ValueError('Fitting diagnosis does not use the matched short-budget control')
    augmentation=evidence.json(FIT/'augmentation/audit_results.json');evidence.json(FIT/'augmentation/audit_complete.json')
    visual=evidence.json(FIT/'augmentation/visual_review.json')
    support=selection_support(evidence.rows(study/'data/model_selection_manifest.csv'));pairs={}
    for seed in result['completed_seeds']:
        directory=study/f'seed_{seed}';report=evidence.json(directory/'report.json');arms={}
        names=('control','candidate_018','candidate_010') if seed==42 else ('control','candidate')
        for arm in names:
            meta=directory/arm;reused=seed==42 and arm=='control'
            if reused:
                external=evidence.json(meta/'external_control.json');actual=evidence.scope.resolve(external['origin_control_directory'])
                marker=evidence.json(actual/'training_complete.json');run=evidence.scope.resolve(marker['run_dir'])
                selection=evidence.json(actual/'selection.json');attempts=evidence.json(actual/'training.attempts.json')
            else:
                actual=meta
                if arm=='candidate':actual=directory/evidence.json(meta/'selected_treatment.json')['arm']
                external=evidence.json(actual/'external_training_record.json');run=evidence.scope.resolve(external['run_directory'])
                marker=evidence.json(evidence.scope.resolve(external['marker']));selection=evidence.json(meta/'selection.json')
                attempts=evidence.json(actual/'training.attempts.json')
            arms[arm]=dict(run=run,reused=reused,selection=selection,history=evidence.rows(run/'training_history.csv'),
                budgets={stage:evidence.json(run/f'sampling_budget_{stage}.json') for stage in ('head','finetune')},attempts=attempts)
        diagnostic=evidence.json(study/f'postdecision_selection/seed_{seed}/descriptive_report.json')
        evidence.json(study/f'postdecision_selection/seed_{seed}/diagnostics_complete.json')
        pairs[seed]=dict(report=report,arms=arms,diagnostic=diagnostic)
    bundle=dict(study=study,complete=complete,plan=plan,result=result,pairs=pairs,fit=fit,fit_plan=fit_plan,
        augmentation=augmentation,visual=visual,support=support,verification=evidence.verification,evidence_sha256=evidence.used)
    validate_bundle(bundle);return bundle


def render(bundle):
    study,plan,result=[bundle[key] for key in ('study','plan','result')];accepted=result['decision']['accepted']
    lines=['**Fitting diagnostics and bounded contrast study — November 8, 2026**',
        'The fixed study '+('met its repeated-seed development acceptance criteria.' if accepted else 'did not meet the predefined improvement criteria.'),
        'These are development results from repeatedly inspected cohorts. No released checkpoint is replaced, no independent clinical confirmation is claimed, and the runner-up cannot be substituted after the winner fails.',
        'Completed '+eastern(bundle['complete'].get('completed_at'))+'. '+file_link('Frozen plan',study/'experiment_plan.json')+'; '+file_link('Decision',study/'study_result.json')+'.',
        '**Same-inference fitting diagnosis**',
        'This diagnostic concerns the clean matched short-budget control checkpoint '+bundle['fit_plan']['model_sha256']+'. It does not diagnose the best natural-sampling reference or archived v0.1. The natural reference trained on rows now used for inner selection and cannot provide a held-out fitting-gap comparison here.',
        'Original fitting and inner-selection images use the same unaugmented one-view 300px recipe, unknown metadata, saved mixed-float16 checkpoint, and recorded-lesion mean clipped-logit aggregation. The logged selected-epoch threshold is fixed at '+str(bundle['fit']['fixed_threshold'])+'; it was not refitted for this diagnostic.',
        'Training epoch metrics use augmented/dropout-active, oversampled image streams and changing weights. They are not directly comparable with these fixed-checkpoint natural-prevalence metrics. A large fitting gap is compatible with memorization or case-mix shift; it does not identify a unique cause.']
    for unit,values in bundle['fit']['by_unit'].items():
        cohorts=values['cohorts'];lines += [f'Diagnostic unit: {unit}.',metric_table([(name,fit_metric_map(record['overall'])) for name,record in cohorts.items()])]
        lines.append(table(['Cohort','Rows','Melanoma prevalence','BCE','Class-balanced BCE','Brier'],[
            [name,record['overall'].get('rows'),percent(record['overall'].get('prevalence')),number(record['overall'].get('BCE')),
             number(record['overall'].get('class_balanced_BCE')),number(record['overall'].get('Brier'))] for name,record in cohorts.items()]))
        if unit=='recorded_lesion':
            for source in sorted(cohorts['selection']['by_source']):
                lines += [f'Fitting diagnostic source: {source}.',metric_table([(name,fit_metric_map(record['by_source'][source])) for name,record in cohorts.items() if source in record['by_source']])]
            lines += ['Equal source/class mass controls only those observed margins. AP remains prevalence dependent. Descriptive bootstrap resamples known groups independently within each role and source, holds checkpoint/threshold fixed, and excludes training variation, adaptive selection and unidentified patient clustering.',
                table(['Cohort','Source/class-balanced BCE','Source/class-balanced Brier','Macro sensitivity','Macro specificity'],[
                    [name,number(record['standardized']['source_class_balanced_BCE']),number(record['standardized']['source_class_balanced_Brier']),
                     percent(record['standardized']['macro_sensitivity']),percent(record['standardized']['macro_specificity'])]
                    for name,record in cohorts.items() if record['standardized'] is not None])]
            gap_rows=[]
            for name,record in values['bootstrap_selection_minus_fit'].items():
                if record['status']!='descriptive':gap_rows.append([name,'insufficient source/class support','undefined','undefined',0]);continue
                for metric,estimate in record['metrics'].items():
                    point,interval=fit_gap_text(metric,estimate);gap_rows.append([name,metric,point,interval,record['replicates_valid']])
            lines.append(table(['Comparison: selection minus fitting subset','Metric','Point difference','Descriptive 95% interval','Valid replicates'],gap_rows))
    lines.extend(bundle['fit']['limitations'])
    aug=bundle['augmentation'];norm=aug['normalization'];probe=aug['paired_range_probe']['GaussianNoise']
    lines += ['**Normalization and augmentation audit**',
        'Normalization already matches the saved EfficientNetV2-B1 ImageNet affine: decode/resize÷255, scale255, B1÷255, then ImageNet mean/std. Maximum numerical error was '+number(norm['correct_chain_max_absolute_error'])+' from mixed-float16 rounding; an extra÷255 negative control produced error '+number(norm['extra_divide255_negative_control_max_error'])+'. No additional normalization is introduced.',
        'Pinned Keras scalar RandomContrast(0.18) serializes as[0,.18] and samples only 1.0–1.18×, despite its docstring promising a symmetric scalar range. It also declares 0–255 while receiving 0–1. Saturation(.4,.6) means approximately0.667–1.5×; hue.04 means ±0.02 hue cycles; erasing factor.15 has mean application probability 7.5%, with clipped normal noise fill.',
        f"The fixed 48-image, 144-view fitting-only audit matched all {aug['whole_sequential_replay_checks']} full-Sequential replays exactly. Correcting only contrast clipping range changed {probe['views_with_any_difference']}/{probe['total_views']} final views, with mean absolute pixel change {probe['mean_absolute_difference']:.8f}. This is a small measured input effect, not proof that the range mismatch explains the predictive deficit.",
        'All eight fixed first-view contact sheets were inspected. Reflection can create repeated frame/hair context or polygonal border lines; erasing and strong color shifts are visible in some examples. These observations neither certify diagnostic context nor prove a cause of false positives. No geometric, saturation, erasing or noise change is bundled into this study.',
        file_link('Numerical augmentation evidence',FIT/'augmentation/audit_results.json')+'; '+file_link('Bound visual observations',FIT/'augmentation/visual_review.json')+'.',
        '**Fixed experiment and stopping rules**',plan['hypothesis'],
        'Exactly two pilot strengths are attempted: symmetric contrast(.18,.18) and(.10,.10), both with range(0,1). Only the existing contrast layer fields change. Architecture, resize, losses, optimizer/LR policy, dropout, fine-tuning scope, sampling draws, metadata and two-head/four-fine budget remain matched. Full variable/RNG initialization must equal its verified matched control before any optimizer update.',
        'Seed 42 reuses the verified clean control. The inner winner is frozen using specificity at 95% melanoma sensitivity and the declared tie rule; both strengths are reported. The winner must strictly beat control inner specificity before separate calibration/scoring. The two-candidate comparison adds model-selection opportunity and is not independent confirmation.',
        'Separate calibration groups set 97.5% empirical melanoma sensitivity before scoring. Acceptance requires ≥95% scored sensitivity, no extra total melanoma misses, ≥20% fewer false positives versus both matched control and natural reference, higher accuracy and balanced accuracy, source sensitivity/specificity losses ≤3 percentage points, ≤1 extra source miss, and strictly better BCN specificity. A passing pilot triggers exactly matched seeds 137 and 314 using the frozen strength. No runner-up fallback or threshold search follows failure.',
        'The natural reference is an additional absolute comparator with a different longer training budget. It is not the matched experimental control. Known patients/lesions remain grouped; missing identifiers prevent complete patient-independence certification.',
        'Completed seeds: '+str(result['completed_seeds'])+'. Unattempted seeds: '+str(result['unattempted_seeds'])+'. Frozen winner: '+result['winner_arm']+'. Decision reason: '+result['decision'].get('reason','See the repeated-seed gate record.')]
    for seed,pair in bundle['pairs'].items():
        lines.append(f'**Seed {seed}: every attempted arm**')
        lines.append(table(['Arm','New training','Selected stage/epoch','Checkpoint SHA256','Image draws','Training seconds/attempts'],[
            [LABELS[arm],not record['reused'],f"{record['selection']['selected']['stage']}/{record['selection']['selected']['epoch_one_based']}",
             record['selection']['selected']['sha256'],sum(v['image_draws'] for v in record['budgets'].values()),
             f"{sum(a.get('elapsed_seconds',0.) for a in record['attempts']['attempts']):.1f}/{len(record['attempts']['attempts'])}"] for arm,record in pair['arms'].items()]))
        lines += ['Selected-epoch inner aggregate metrics (selection-biased):',metric_table([(LABELS[arm],inner_metrics(record,bundle['support'])) for arm,record in pair['arms'].items()])]
        lines.append(table(['Arm','Stage','Epoch','Training binary loss','Inner PR-AUC(AP)','Inner ROC-AUC','Inner specificity@95%'],[
            [LABELS[arm],row['stage'],int(row['epoch'])+1,number(float(row['high_risk_loss'])),number(float(row['val_lesion_pr_auc'])),
             number(float(row['val_lesion_roc_auc'])),percent(float(row['val_lesion_specificity']))] for arm,record in pair['arms'].items() for row in record['history']]))
        diagnostic=pair['diagnostic']
        lines += ['After the immutable study decision, every attempted selected model receives descriptive inner-source reporting at its own logged threshold. Seed 42 control reuses the verified fit diagnostic cache. These metrics cannot revise the winner or decision; thresholds were not refitted.',
            'Fixed logged thresholds: '+str(diagnostic['thresholds'])+'. '+diagnostic['bootstrap']['interpretation']]
        for source,values in diagnostic['slices'].items():
            lines += [f'Postdecision inner slice: {source}.',metric_table([(LABELS[arm],metric) for arm,metric in values['metrics'].items()]),
                table(['Candidate minus control / relative FP reduction','Metric','Descriptive 95% interval'],[
                    [LABELS[arm],metric,interval_text(interval,metric)] for arm,metrics in values['paired_difference_intervals'].items() for metric,interval in metrics.items()])]
        report=pair['report']
        if report['outer_evaluation_skipped']:
            lines.append('The inner gate failed for this pair. No new calibration/scoring inference was run; inner-source reporting is not substituted for scored performance.')
        else:
            lines += ['Scored development results at frozen calibration thresholds: '+str(report['thresholds'])+'.',
                metric_table([(LABELS[arm],record['metrics']) for arm,record in report['scoring'].items()])]
            for source in sorted(report['scoring']['control']['by_source']):
                lines += [f'Scored source: {source}.',metric_table([(LABELS[arm],record['by_source'][source]) for arm,record in report['scoring'].items()])]
            lines.append(table(['Comparator','False-positive reduction','Passed','Failed gates'],[
                [LABELS[reference],percent(record['false_positive_reduction_fraction']),record['passed'],', '.join(name for name,value in record['gates'].items() if not value) or 'none'] for reference,record in report['comparisons'].items()]))
            lines += [report['bootstrap']['method'],table(['Comparator','Metric','Conditional 95% interval'],[
                [LABELS[reference],metric,interval_text(interval,metric)] for reference,metrics in report['bootstrap']['comparisons'].items() for metric,interval in metrics.items()])]
    lines += ['The finite study is complete. These results support only the recorded development conclusion; they do not prove a technological ceiling or a unique explanation of the remaining BCN errors. No test/HIBA/protected external outcomes guided this study, and no released model was replaced.',
        file_link('Independent verification',study/'verification.json')+'; '+file_link('Software checks',study/'software_verification.json')+'.']
    return '\n\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--study',type=Path,default=STUDY);parser.add_argument('--report',type=Path,default=REPORT);args=parser.parse_args()
    bundle=load(args.study);encoded=render(bundle).encode('utf-8')
    if args.report.exists() and args.report.read_bytes()!=encoded:raise ValueError('Preserving existing differing report')
    args.report.write_bytes(encoded)
    provenance=dict(report_path=str(args.report.resolve()),report_sha256=hashlib.sha256(encoded).hexdigest(),
        renderer_sha256=file_hash(Path(__file__)),evidence_sha256=bundle['evidence_sha256'],
        decision_changed=False,inference_started=False,training_started=False)
    destination=args.study/'report_provenance.json'
    if destination.exists() and json.loads(destination.read_text(encoding='utf-8'))!=provenance:raise ValueError('Preserving differing provenance')
    destination.write_text(json.dumps(provenance,indent=2),encoding='utf-8');print(json.dumps(provenance,indent=2))


if __name__=='__main__':main()
