"""Independent counters, identity exclusions and reporting-boundary verification."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import re

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'artifacts/additional_data_20261107'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def same_binary_target(left,right):
    """Pandas may serialize nullable integer targets as 0.0/1.0 after joins."""
    if left==right:return True
    if not left or not right:return False
    try:
        a,b=float(left),float(right)
    except ValueError:
        return False
    return math.isfinite(a) and math.isfinite(b) and a in (0.,1.) and a==b


def main():
    checks=0;issues=[];hashes={}
    def check(condition,message):
        nonlocal checks
        checks+=1
        if not condition:issues.append(message)
    def bind(path,expected=None):
        value=sha(path);hashes[str(path.relative_to(ROOT))]=value
        if expected is not None:check(value==expected,'Hash mismatch: '+str(path))
        return value
    def load(name):
        path=OUT/name;bind(path);return json.loads(path.read_text(encoding='utf-8'))
    def rows(name):
        path=OUT/name;bind(path);return read_csv(path)
    provenance=load('metadata_provenance.json')
    check(len(provenance['files'])==11,'Expected 11 public metadata tables')
    for entry in provenance['files']:
        path=Path(entry['file']);bind(path,entry['sha256']);data=read_csv(path)
        check(len(data)==entry['rows'] and path.stat().st_size==entry['bytes'],'Public metadata size/row count')
        check(entry['url'].startswith('https://'),'Metadata provenance lacks HTTPS URL')
    summary=load('prioritization_summary.json');labels=rows('label_screening_ledger.csv')
    local=rows('local_inventory/canonical_identity_union.csv')
    overlap=rows('local_inventory/candidate_overlap_ledger.csv')
    ledger=rows('candidate_priority_ledger.csv');milk=rows('milk10k_priority_cases.csv');reserve=rows('prove_ai_reserve_screen.csv')
    for name,value in summary['input_sha256'].items():bind(OUT/Path(name),value)
    for name,value in summary['output_sha256'].items():bind(OUT/name,value)
    check(len(local)==69715 and len({(r['source'],r['image_id']) for r in local})==69715,'Canonical local coverage')
    check(sum(bool(r['sha256']) for r in local)==69369,'Local SHA coverage')
    check(sum(bool(r['dhash']) for r in local)==66663,'Local dHash coverage')
    check(len(ledger)==len(labels)==9127,'Merged dermoscopy coverage')
    check(len({(r['dataset'],r['isic_id']) for r in ledger})==len(ledger),'Duplicate merged candidate identity')
    label_lookup={(r['dataset'],r['isic_id']):r for r in labels}
    overlap_lookup={(r['collection'],r['isic_id']):r for r in overlap}
    for row in ledger:
        key=(row['dataset'],row['isic_id']);original=label_lookup.get(key)
        check(original is not None,'Merged candidate lacks label input')
        if original:
            check(same_binary_target(row['proposed_binary_target'],original['proposed_binary_target'])
                and all(row[k]==original[k] for k in ('label_screening','proposed_auxiliary_diagnosis','proposed_auxiliary_mask','patient_id','lesion_id') if k in original),'Merged label/identity changed')
        identities=overlap_lookup.get((row['collection'],row['isic_id']))
        check(identities is not None,'Merged candidate lacks overlap input')
        if identities:
            check(all(row[k]==identities[k] for k in ('local_image_matched_images','local_lesion_matched_images','local_patient_matched_images','local_unique_matched_images','local_matched_sources','local_matched_roles','global_lesion_ids','global_patient_ids','identity_screen')),'Merged overlap values/roles changed')
        check(row['training_ready']=='False' and row['fresh_independence_certified']=='False','Training readiness or independence overclaimed')
        check(row['hash_comparison_available']=='False' and row['byte_overlap_status']=='not_assessed_no_candidate_image_bytes','Candidate byte clearance overclaimed')
        check(row['image_overlap_audit_status']=='not_run_pending_explicit_download_approval','Pending image-audit status changed')
        known=int(row['local_unique_matched_images'])>0
        check((row['known_local_overlap']=='True')==known,'Known local overlap flag differs')
        if known:check(row['next_action']=='exclude_known_local_patient_lesion_or_image_link','Known link not excluded')
    for dataset,expected in summary['datasets'].items():
        group=[r for r in ledger if r['dataset']==dataset]
        check(len(group)==expected['dermoscopy_images'],'Dataset size: '+dataset)
        check(sum(r['known_local_overlap']=='True' for r in group)==expected['known_overlap_excluded_images'],'Dataset exclusion count: '+dataset)
        check(dict(Counter(r['next_action'] for r in group))==expected['next_actions'],'Dataset actions: '+dataset)
    # Independently derive shared global patient/lesion IDs from the raw local union.
    patients=set();lesions=set()
    for row in local:
        patients.update(v for v in row['patient_ids'].split('|') if re.fullmatch(r'IP_\d+',v))
        lesions.update(v for v in row['lesion_ids'].split('|') if re.fullmatch(r'IL_\d+',v))
    prove=read_csv(OUT/'metadata/prove-ai.csv')
    linked_patients={r['patient_id'] for r in prove if r['patient_id'] in patients}
    excluded={r['isic_id'] for r in prove if r['patient_id'] in linked_patients}
    check(len(linked_patients)==21 and len(excluded)==29,'PROVe patient overlap reconstruction')
    check(sum(r['lesion_id'] in lesions for r in prove)==11,'PROVe shared lesion count')
    kept={r['isic_id'] for r in prove}-excluded
    check({r['isic_id'] for r in reserve}==kept and len(reserve)==574,'PROVe reserve whole-patient exclusions')
    check(len({r['patient_id'] for r in reserve})==414,'PROVe reserve patient count')
    check(not ({r['patient_id'] for r in reserve}&patients),'PROVe reserve retains linked patient')
    check(Counter(r['proposed_binary_target'] for r in reserve)==Counter({'0.0':456,'1.0':87,'':31}),'PROVe reserve label eligibility counts')
    check(all(r['proposed_role']=='reserve_confirmation_candidate_eligibility_unproven' for r in reserve),'PROVe reserve relabeled for training')
    # Derive MILK class counts from the official one-hot lesion ground truth.
    gt=read_csv(OUT/'metadata/milk10k_training_gt.csv');classes={}
    for row in gt:
        hits=[k for k,v in row.items() if k!='lesion_id' and float(v)==1]
        check(len(hits)==1,'MILK one-hot class invalid')
        classes[row['lesion_id']]=hits[0]
    official=[r for r in read_csv(OUT/'metadata/milk10k.csv') if r['image_type']=='dermoscopic']
    check(len(official)==len(milk)==len(classes)==5240,'MILK one dermoscopy image per labeled lesion')
    check({r['isic_id'] for r in milk}=={r['isic_id'] for r in official},'MILK priority list omits metadata cases')
    check(Counter(classes[r['lesion_id']] for r in official)==Counter({'MEL':450,'NV':746,'BKL':544,'BCC':2522,'AKIEC':303,'SCCKA':473,'DF':52,'INF':50,'VASC':47,'BEN_OTH':44,'MAL_OTH':9}),'MILK class counts')
    verified=[r for r in official if r['diagnosis_confirm_type']=='histopathology' and classes[r['lesion_id']]!='MAL_OTH']
    check(len(verified)==5007,'MILK histopathology binary-resolvable priority')
    expected_priority={r['isic_id'] for r in verified}
    check({r['isic_id'] for r in milk if r['next_action']=='priority_image_overlap_and_quality_audit_before_any_fitting'}==expected_priority,'MILK acquisition priorities differ')
    check(sum(r['diagnosis_confirm_type']!='histopathology' for r in official)==224,'MILK clinical-only review count')
    check(sum(classes[r['lesion_id']]=='MAL_OTH' for r in official)==9,'MILK malignant collision count')
    melanoma=[r for r in official if classes[r['lesion_id']]=='MEL']
    check(Counter(r['diagnosis_3'] for r in melanoma)==Counter({'Melanoma Invasive':255,'Melanoma in situ':181,'Melanoma metastasis':14}),'MILK melanoma subtype counts')
    check(all(r['diagnosis_confirm_type']=='histopathology' for r in melanoma if r['diagnosis_3']!='Melanoma metastasis'),'Primary melanoma verification assertion')
    check(sum(r['image_manipulation']=='altered' for r in official)==8,'MILK altered dermoscopy count')
    check(sum(r['next_action']=='quarantine_longitudinal_diagnosis_conflict' for r in ledger)==12,'Longitudinal conflicts not retained')
    check(summary['training_started'] is False and summary['released_model_changed'] is False,'Unrequested training or release claim')
    report_path=ROOT/'ADDITIONAL_DERMOSCOPY_DATA_AUDIT_20261107.md';bind(report_path)
    report=report_path.read_text(encoding='utf-8')
    local_links=re.findall(r'\]\(<([^>]+)>\)',report)
    for link in local_links:check(Path(link).is_file(),'Report local link missing: '+link)
    for required in ('automatic approval review rejected','explicit user approval is pending','image-level duplicate clearance remains incomplete','not training-ready','574 images/414 patients','No candidate image hashes exist yet','Cross-dataset patient independence remains unproven','official test release is absent'):
        check(required in report,'Report omits material boundary: '+required)
    outputs={'status':'passed' if not issues else 'failed','verified_at_utc':datetime.now(timezone.utc).isoformat(),'checks_performed':checks,'issues':issues,
        'verified_claims':{'candidate_dermoscopy_records':9127,'local_records':69715,'MILK_priority_for_image_audit_only':5007,'PROVe_whole_patient_excluded_images':29,'PROVe_excluded_known_patients':21,'PROVe_remaining_images':574,'PROVe_remaining_patients':414,'all_training_ready_false':True,'candidate_image_audit_not_run':True},
        'checked_sha256':hashes,'verification_code_sha256':sha(Path(__file__)),
        'limitations':['Public research-paper facts and access policies were reviewed by other task agents; this check does not reopen external web pages.',
            'No candidate image download, pixel comparison, model inference, protected outcome use, or training occurred in this verifier.',
            'Label taxonomy is checked against preserved screening inputs and selected high-impact primary metadata counts; this is not clinical adjudication.',
            'Identifier-screened reserve is not certified independent; pending image/group eligibility and missing IDs remain material.']}
    path=OUT/'final_metadata_verification.json'
    if path.exists():raise ValueError('Preserve previous verification record before rerun')
    path.write_text(json.dumps(outputs,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:outputs[k] for k in ('status','checks_performed','verified_claims')} | {'issue_count':len(issues),'issues_first_10':issues[:10]},indent=2))
    if issues:raise SystemExit(1)


if __name__=='__main__':main()
