"""MILK substitution of fixed control draws; original V1 sampling is unchanged."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import controlled_sampling as original

VERSION = 3
KIND = 'milk_diagnosis_matched_substitution_v1'
SOURCE = 'MILK10k'
FRACTION = .25
REPLACEMENT_SEED_OFFSET = 2000003


def make_policy(frame, source_weights, *, seed=42, head_epochs=2, fine_tune_epochs=4,
                steps_per_epoch=1000, batch_size=4, metadata_age_median):
    if 'study_role' in frame and not frame.study_role.eq('fit').all():
        raise ValueError('MILK sampling accepts fitting data only.')
    canonical = original.canonical_frame(frame)
    base = canonical.loc[canonical.source.ne(SOURCE)].reset_index(drop=True)
    milk = canonical.loc[canonical.source.eq(SOURCE)]
    if milk.empty or not milk.diagnosis_label_available.eq(1).all() or milk.patient_id.notna().any():
        raise ValueError('MILK must have supported diagnoses and explicitly missing patient IDs.')
    if not set(base.loc[base.diagnosis_label_available.eq(1), 'diagnosis']) <= set(milk.diagnosis):
        raise ValueError('Every supported base diagnosis requires a MILK fitting pool.')
    if source_weights != original.derive_base_source_weights(base):
        raise ValueError('Base source probabilities differ from the original control.')
    control = original.make_policy(base, source_weights, seed=seed, head_epochs=head_epochs,
        fine_tune_epochs=fine_tune_epochs, steps_per_epoch=steps_per_epoch,
        batch_size=batch_size, metadata_age_median=metadata_age_median)
    canonical_keys = pd.MultiIndex.from_frame(canonical[['source', 'image_id']])
    base_locations = canonical_keys.get_indexer(pd.MultiIndex.from_frame(base[['source', 'image_id']]))
    expected_counts = np.zeros(len(canonical), dtype=float)
    stages = copy.deepcopy(control['stages'])
    total_draws = 0
    for stage, spec in stages.items():
        old = np.asarray(spec['draw_indices'], dtype=np.int64)
        old_rows = base.iloc[old].reset_index(drop=True)
        draws = base_locations[old].copy()
        rng = np.random.default_rng(spec['seed'] + REPLACEMENT_SEED_OFFSET)
        quotas = []
        stage_expectation = np.bincount(draws, minlength=len(canonical)).astype(float)
        for target in (0, 1):
            class_positions = np.flatnonzero(old_rows.target.to_numpy() == target)
            if len(class_positions) % 4:
                raise ValueError('Each binary stage budget must permit exactly25% replacement.')
            replacement_count = len(class_positions) // 4
            eligible = old_rows.loc[old_rows.target.eq(target) & old_rows.diagnosis_label_available.eq(1)]
            strata = [(key, group.index.to_numpy()) for key, group in eligible.groupby(['source', 'diagnosis'], sort=True)]
            counts = np.asarray([len(positions) for _, positions in strata], dtype=np.int64)
            if counts.sum() < replacement_count:
                raise ValueError('Too few supported control draws for the fixed replacement budget.')
            allocated = original._quotas(counts / counts.sum(), replacement_count)
            if np.any(allocated > counts):
                raise ValueError('A replacement quota exceeds its original stratum.')
            for ((source, diagnosis), positions), quota in zip(strata, allocated):
                quota = int(quota)
                pool = milk.loc[milk.diagnosis.eq(diagnosis)]
                # Missing patients use recorded lesion units. Canonical validation
                # ensures lesions/labels/groups are coherent; photos remain uniform.
                photos = pool.groupby('lesion_id').image_id.transform('size').to_numpy(float)
                probabilities = 1. / pool.lesion_id.nunique() / photos
                chosen_positions = np.sort(rng.choice(positions, size=quota, replace=False))
                chosen_images = rng.choice(pool.index.to_numpy(), size=quota, replace=True, p=probabilities)
                draws[chosen_positions] = chosen_images
                original_counts = np.bincount(base_locations[old[positions]], minlength=len(canonical))
                stage_expectation -= original_counts * (quota / len(positions))
                stage_expectation[pool.index] += quota * probabilities
                quotas.append({'target': target, 'original_source': source, 'diagnosis': diagnosis,
                    'control_draws': len(positions), 'replacement_draws': quota,
                    'replacement_positions_sha256': original.digest(chosen_positions.tolist()),
                    'supported_class_draws': int(counts.sum()),
                    'unsupported_class_draws': int(len(class_positions) - counts.sum())})
        candidate_rows = canonical.iloc[draws].reset_index(drop=True)
        replaced = candidate_rows.source.eq(SOURCE).to_numpy()
        if (not np.array_equal(candidate_rows.target, old_rows.target)
                or not np.array_equal(candidate_rows.diagnosis, old_rows.diagnosis)
                or not np.array_equal(candidate_rows.diagnosis_label_available, old_rows.diagnosis_label_available)
                or not np.array_equal(draws[~replaced], base_locations[old[~replaced]])):
            raise ValueError('Substitution changed diagnosis/class positions or unreplaced identities.')
        spec.update(draw_indices=draws.tolist(), replacement_seed=spec['seed'] + REPLACEMENT_SEED_OFFSET,
                    control_draw_indices_sha256=original.digest(old.tolist()), replacement_quotas=quotas,
                    replacement_positions_sha256=original.digest(np.flatnonzero(replaced).tolist()),
                    unsupported_draws_unchanged=int(old_rows.diagnosis_label_available.eq(0).sum()))
        expected_counts += stage_expectation
        total_draws += len(draws)
    probability = expected_counts / total_draws
    if np.any(probability < -1e-14) or not np.isclose(probability.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError('Invalid conditional expected exposure.')
    probability = np.maximum(probability, 0.)
    policy = {'version': VERSION, 'kind': KIND, 'positive_fraction': .25,
        'milk_replacement_fraction_each_binary_class': FRACTION,
        'metadata_sha256': original.digest(canonical[list(original.METADATA_COLUMNS)].to_dict('records')),
        'metadata_age_median': float(metadata_age_median),
        'base_source_probabilities_given_class': source_weights,
        'base_policy_content_sha256': control['content_sha256'],
        'base_metadata_sha256': control['metadata_sha256'],
        'images': canonical[['source', 'image_id']].assign(expected_probability=probability).to_dict('records'),
        'stages': stages, 'replacement_seed_offset': REPLACEMENT_SEED_OFFSET,
        'draw_rule': 'Frozen V1 control schedule; exact25% of each binary stage budget substituted. Largest-remainder quotas proportional to supported original(source,diagnosis) draw counts in lexicographic order. Within stratum choose replacement positions without replacement, sort positions, then choose uniform MILK lesion/photo. Unknown-diagnosis positions unchanged. Every binary/diagnosis position and every unreplaced base identity preserved.',
        'expected_probability_interpretation': 'Conditional on the frozen realized control schedules, averaging over the replacement-position and MILK-lesion draws; stage budgets weighted by image count. Not original population prevalence.',
        'unsupported_diagnosis_rule': 'Retain UNKNOWN/mask0 draws exactly; allocate their share of the fixed25% binary budget proportionally among supported strata. Tiny renormalization and rounding disclosed by per-stage quotas.'}
    policy['content_sha256'] = original.digest(policy)
    return policy


def load_policy(path, frame):
    policy = json.loads(Path(path).read_text(encoding='utf-8'))
    if policy.get('version') == 1:
        return original.load_policy(path, frame)
    if (policy.get('version') != VERSION or policy.get('kind') != KIND
            or policy.get('content_sha256') != original.digest({k: v for k, v in policy.items() if k != 'content_sha256'})):
        raise ValueError('Unsupported or modified MILK sampling policy.')
    head, fine = policy['stages']['head'], policy['stages']['finetune']
    expected = make_policy(frame, policy['base_source_probabilities_given_class'], seed=head['seed'],
        head_epochs=head['epochs'], fine_tune_epochs=fine['epochs'], steps_per_epoch=head['steps_per_epoch'],
        batch_size=head['batch_size'], metadata_age_median=policy['metadata_age_median'])
    if policy != expected:
        raise ValueError('MILK metadata, replacement quotas or persisted draws changed.')
    canonical = original.canonical_frame(frame)
    locations = pd.MultiIndex.from_frame(frame[['source', 'image_id']]).get_indexer(
        pd.MultiIndex.from_frame(canonical[['source', 'image_id']]))
    return policy, {stage: locations[np.asarray(spec['draw_indices'], dtype=np.int64)]
                    for stage, spec in policy['stages'].items()}


def exposure_report(frame, policy, completed_epochs=None):
    result = original.exposure_report(frame, policy, completed_epochs)
    if policy.get('kind') == KIND:
        result['milk_substitution'] = {'fraction_each_binary_class': FRACTION,
            'expected_probability_interpretation': policy['expected_probability_interpretation'],
            'unsupported_diagnosis_rule': policy['unsupported_diagnosis_rule'],
            'stage_quotas': {stage: spec['replacement_quotas'] for stage, spec in policy['stages'].items()},
            'stage_quotas_scope': 'Full planned schedules; draws above reflect only requested completed epochs.'}
    return result


def __getattr__(name):
    return getattr(original, name)
