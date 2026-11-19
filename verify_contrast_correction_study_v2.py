"""Post-run verification correction: reconstruct the worker's image row order.

The frozen postdecision worker sorts its manifest by (source,image_id) before
chunking. The original verifier accidentally hashed unsorted manifest slices.
Only that input-order reconstruction is corrected; all chunk, data, model,
selection, threshold and acceptance checks remain in the frozen verifier.
Nothing here runs inference, changes predictions, or changes the study decision.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd
import verify_contrast_correction_study as original


def canonical_postdecision_rows(manifest, images):
    """Require the exact deterministic worker order; never search key variants."""
    identities = original.IDENTITY
    if not set(identities) <= set(manifest) or not set(identities) <= set(images):
        raise ValueError('Missing postdecision image identity fields.')
    if manifest[identities].isna().any().any() or images[identities].isna().any().any():
        raise ValueError('Missing postdecision image identity values.')
    if manifest.duplicated(['source', 'image_id']).any() or images.duplicated(['source', 'image_id']).any():
        raise ValueError('Duplicated postdecision image identity.')
    canonical = manifest.sort_values(['source', 'image_id']).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(images[identities].reset_index(drop=True), canonical[identities],
            check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError('Postdecision image CSV is not in the exact canonical worker identity order.') from error
    return canonical


class ContrastVerifierV2(original.ContrastVerifier):
    def prediction_chunks(self, directory, plan, manifest, images):
        if plan.get('scope') == 'postdecision_inner_selection_only':
            manifest = canonical_postdecision_rows(manifest, images)
        # Reuse every original key/shape/feature-SHA/probability/CSV check.
        return super().prediction_chunks(directory, plan, manifest, images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=original.DEFAULT)
    args = parser.parse_args(); verifier = ContrastVerifierV2(args.output)
    if verifier.output != original.DEFAULT.resolve():
        raise SystemExit('This reporting correction applies only to the completed fixed contrast study.')
    destination = verifier.output / 'verification_v2.json'
    if destination.exists(): raise SystemExit('Existing v2 verification is preserved; do not overwrite it.')
    failed_path = verifier.output / 'verification_attempts/attempt_1.json'; failed = original.read(failed_path)
    if failed.get('status') != 'failed' or failed.get('issues') != ['Prediction chunk identity/bytes differ.'] * 30:
        raise SystemExit('Expected preserved original failure does not match the diagnosed 30-chunk order defect.')
    verifier.digest(failed_path)
    result = {}
    try:
        diagnosis_path = verifier.output / 'postrun_chunk_order_audit.json'
        diagnosis = original.read(diagnosis_path); verifier.digest(diagnosis_path)
        verifier.check(diagnosis.get('status') == 'passed' and diagnosis.get('model_inference_run') is False
            and diagnosis.get('model_training_run') is False and diagnosis.get('predictions_or_decisions_changed') is False,
            'Independent chunk-order diagnosis has unexpected scope/status.')
        for name, sha in diagnosis['inputs_sha256'].items():
            verifier.binding(original.ROOT / original.canonical_relative(name), sha, 'Independent chunk-order diagnosis input changed.')
        log = verifier.output / 'verification_v2_tests.log'; verifier.digest(log)
        log_text = log.read_text(encoding='utf-8-sig')
        verifier.check('Ran 7 tests' in log_text and '\nOK' in log_text and 'FAILED' not in log_text, 'V2 regression tests lack passing durable evidence.')
        result = verifier.run()
    except Exception as error:
        verifier.issues.append(f'Verification stopped: {type(error).__name__}: {error}')
    for name in ('verify_contrast_correction_study.py', 'test_verify_contrast_correction_study.py',
                 'verify_contrast_correction_study_v2.py', 'test_verify_contrast_correction_study_v2.py'):
        verifier.digest(original.ROOT / name)
    project, training = {}, []
    for path, sha in sorted(verifier.hashes.items()):
        reference = verifier.scope.locator(path)
        if reference['storage_root'] == 'project': project[reference['relative_path']] = sha
        else: training.append({**reference, 'sha256': sha})
    result.update(verified_at=datetime.now(timezone.utc).isoformat(), status='passed' if not verifier.issues else 'failed',
        checks_performed=verifier.checks, artifact_hashes_checked=len(verifier.hashes), completion_markers_checked=len(verifier.markers),
        checked_sha256=project, checked_training_bindings=training, issues=verifier.issues,
        postrun_verification_correction={'preserved_failed_verification': verifier.scope.binding(failed_path),
            'frozen_original_verifier': verifier.scope.binding(original.ROOT / 'verify_contrast_correction_study.py'),
            'corrected_verifier': verifier.scope.binding(Path(__file__)),
            'regression_tests': verifier.scope.binding(original.ROOT / 'test_verify_contrast_correction_study_v2.py'),
            'regression_test_log': verifier.scope.binding(verifier.output / 'verification_v2_tests.log'),
            'independent_all_chunk_diagnosis': verifier.scope.binding(verifier.output / 'postrun_chunk_order_audit.json'),
            'cause': 'The postdecision worker sorted source/image_id before chunking; the original verifier used raw manifest row order.',
            'correction': 'Reconstruct exactly the worker sort, require image CSV identities in that exact order, then retain the original key, shape, byte-digest and probability checks.',
            'failed_postdecision_chunk_count': 30, 'hash_key_fallbacks_allowed': False,
            'frozen_sources_changed': False, 'model_or_inference_reexecuted': False,
            'predictions_metrics_thresholds_or_acceptance_rules_changed': False},
        limitations=['Reused development evaluation is not independent clinical confirmation.',
            'Known identities grouped; missing patient identifiers prevent full independence certification.',
            'Bootstrap settings and bound intervals checked; bootstrap intervals are not independently rerun.',
            'Saved initialization/configuration proofs verified; model training is not replayed.',
            'Verifier input-order correction was implemented after the completed study; the original failed verification and all frozen evidence remain preserved.'])
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'checks_performed', 'artifact_hashes_checked', 'issues')}, indent=2))
    if verifier.issues: raise SystemExit(1)


if __name__ == '__main__': main()
