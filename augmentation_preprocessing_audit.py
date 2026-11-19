"""Frozen original-fitting-only input/augmentation audit; no model scoring or fitting."""
from __future__ import annotations
import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/fit_regime_20261108/augmentation'
OLD = ROOT / 'artifacts/training_error_study_20261104/audit'
RUN = ROOT / 'artifacts/training_error_study_20261104/seed_42/control/training/run_20261104_171801'
CHECKPOINT = RUN / 'best_finetune_model.keras'
CHECKPOINT_SHA = '4bee7ba775fa7af22636c90f08a4a64eb0f118c59c6a4c1fa973bc5f5d7be73f'
SEED = 20261108
SOURCES = {'BCN20000', 'DERM12345', 'HAM10000'}
DIAGNOSES = {'AK', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'SCC', 'VASC', 'UNKNOWN'}
RUNTIME_FILES = ['applications/efficientnet_v2.py', 'models/sequential.py',
    'layers/preprocessing/rescaling.py', 'layers/preprocessing/normalization.py',
    'layers/regularization/gaussian_noise.py'] + [
    'layers/preprocessing/image_preprocessing/' + name + '.py' for name in
    ['base_image_preprocessing_layer', 'random_contrast', 'random_saturation',
     'random_erasing', 'random_rotation', 'random_zoom', 'random_brightness', 'random_hue',
     'random_flip', 'random_translation']]


def now(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''): h.update(block)
    return h.hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))
def write(path, obj):
    if path.exists(): raise ValueError(f'Preserving existing artifact: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')
def write_csv(path, records):
    if path.exists(): raise ValueError(f'Preserving existing artifact: {path}')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
def relative(path): return Path(path).relative_to(ROOT).as_posix()
def local(value):
    value = str(value).replace('\\', '/')
    if value.startswith('/mnt/') and ROOT.drive: return Path(value[5].upper()+':/'+value[7:])
    if len(value) > 2 and value[1] == ':' and not ROOT.drive: return Path('/mnt/'+value[0].lower()+'/'+value[3:])
    return Path(value)
def rank(*parts): return hashlib.sha256('|'.join(map(str, (SEED,)+parts)).encode()).hexdigest()
def fixed_seed(image_id, view, layer): return int(rank(image_id, view, layer)[:8], 16) % (2**31-1)
def runtime_dir(): return local('D:/SkinCancerData/venvs/skin-cancer-tf/lib/python3.12/site-packages/keras/src')


def select_sample(fit, per_cell=2):
    """Reject every non-fitting row; select distinct lesions then one image by hash."""
    cells = {}
    identities = set()
    for row in fit:
        if row['study_role'] != 'fit' or int(row['original_fold']) not in (2, 3, 4):
            raise ValueError('Only original fitting folds 2/3/4 are eligible')
        if row['source'] not in SOURCES or row['diagnosis'] not in DIAGNOSES:
            raise ValueError('Unexpected original source/diagnosis')
        key = (row['source'], row['image_id'])
        if key in identities: raise ValueError('Duplicate image identity')
        identities.add(key)
        if row['diagnosis'] != 'UNKNOWN' and int(row['target']) != int(row['diagnosis'] == 'MEL'):
            raise ValueError('Binary melanoma label conflicts with available diagnosis')
        cells.setdefault((row['source'], row['diagnosis']), {}).setdefault(row['lesion_id'], []).append(row)
    chosen, support = [], []
    for (source, diagnosis), lesions in sorted(cells.items()):
        picked = sorted(lesions, key=lambda lesion: rank(source, diagnosis, lesion))[:per_cell]
        support.append(dict(source=source, diagnosis=diagnosis, available_lesions=len(lesions), selected_lesions=len(picked)))
        for lesion in picked:
            chosen.append(min(lesions[lesion], key=lambda row: rank(row['image_id'], row['sha256'])))
    return chosen, support


def serialized_layers():
    with zipfile.ZipFile(CHECKPOINT) as archive: config = json.loads(archive.read('config.json'))
    layers = {layer['config']['name']: layer for layer in config['config']['layers']}
    aug = [deepcopy(layer) for layer in layers['augmentation']['config']['layers'] if layer['class_name'] != 'InputLayer']
    prefix = [deepcopy(layers['backbone_input_scale'])] + deepcopy(layers['backbone']['config']['layers'][1:3])
    if [layer['class_name'] for layer in prefix] != ['Rescaling', 'Rescaling', 'Normalization']:
        raise ValueError('Unexpected serialized preprocessing chain')
    if prefix[0]['config']['scale'] != 255 or prefix[1]['config']['scale'] != 1/255:
        raise ValueError('Unexpected serialized input scaling')
    if prefix[2]['config']['mean'] != [.485, .456, .406]: raise ValueError('Unexpected B1 means')
    expected = ['RandomFlip', 'RandomRotation', 'RandomTranslation', 'RandomZoom', 'RandomContrast',
                'RandomBrightness', 'RandomHue', 'RandomSaturation', 'RandomErasing', 'GaussianNoise']
    if [layer['class_name'] for layer in aug] != expected: raise ValueError('Unexpected augmentation sequence')
    return aug, prefix, deepcopy(layers['augmentation']['config'])


def prepare():
    if (OUT/'audit_plan.json').exists(): raise ValueError('Audit is already frozen')
    marker = read(OLD/'audit_complete.json')
    if marker['status'] != 'complete' or sha(OLD/'fit_manifest.csv') != marker['input_sha256']['fit_manifest.csv']:
        raise ValueError('Original fitting manifest does not match completed audit')
    if sha(CHECKPOINT) != CHECKPOINT_SHA: raise ValueError('Unexpected clean control checkpoint')
    sample, support = select_sample(rows(OLD/'fit_manifest.csv'))
    if not 1 <= len(sample) <= 54: raise ValueError('Sample bound exceeded')
    for row in sample:
        if sha(local(row['image_path'])) != row['sha256']: raise ValueError('Fitting image hash mismatch')
    aug, prefix, sequential = serialized_layers()
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ['source', 'diagnosis', 'target', 'diagnosis_label_available', 'image_id', 'lesion_id',
              'split_group_id', 'patient_id', 'original_fold', 'study_role', 'image_path', 'sha256']
    write_csv(OUT/'sample.csv', [{key: row[key] for key in fields} for row in sample])
    inputs = [OLD/'fit_manifest.csv', OLD/'audit_complete.json', CHECKPOINT, RUN/'run_config.json', ROOT/'train_multitask.py',
              OUT/'precompletion_attempts/attempt_1/amendment.json', OUT/'precompletion_attempts/attempt_1/audit_plan.json']
    plan = dict(prepared_at_utc=now(), training_only=True, model_training=False, model_predictions=False,
        scored_or_calibration_data_used=False, protected_cohort_images_used=False,
        hypothesis='Check actual preprocessing scale and quantify existing augmentation input distortion before proposing any controlled treatment.',
        sample_rule='Two SHA256-ranked distinct lesions per available original-fit source/diagnosis cell, one independent hash-ranked image per lesion; no outcome or image-quality selection.',
        seed=SEED, views_per_image=3, sample_count=len(sample), strata=support,
        sample_sha256=sha(OUT/'sample.csv'), input_sha256={relative(path): sha(path) for path in inputs},
        code_sha256={name: sha(ROOT/name) for name in ['augmentation_preprocessing_audit.py', 'test_augmentation_preprocessing_audit.py']},
        runtime_source_sha256={name: sha(runtime_dir()/name) for name in RUNTIME_FILES},
        serialized_augmentation=aug, serialized_preprocessing=prefix, serialized_sequential=sequential,
        sequential_fidelity='Reconstruct saved outer Sequential under original mixed_float16 policy, respecting its serialized float32 InputLayer. Assert fixed first-view whole-Sequential output equals layer-wise audit for every sampled image; no assumed extra quantization.',
        exact_input_recipe='tf.io.decode_jpeg(channels=3); tf.image.resize([300,300],antialias=True); float32/255; augmentation; saved scale255; saved B1 scale1/255 and ImageNet normalization.',
        paired_probe='Same per-image/view/layer seeds and transformations; solely RandomContrast clipping range changes from(0,255)to(0,1). Record after contrast, brightness and final output. No candidate model fit or selection.',
        numerical_normalization_check='Saved serialized preprocessing layers on known pixels; compare to ImageNet affine with tolerance0.01 for mixed_float16 rounding. Contrast intentionally incorrect extra/255 only as a numerical negative control, never a model candidate.',
        possible_treatment_rule='Only propose a separately preregistered correction if serialized/runtime semantics establish a mismatch and the paired pixel audit measures nonzero change. Geometric/context harm cannot be inferred from pixel distance alone.',
        stopping_rule='One fixed sample, three fixed views; one exact contrast-range probe; no additional augmentation strength or profile search.',
        limits=['Source/diagnosis balanced enriched sample is not population prevalence.', 'No lesion segmentation: clipping, pixel distance and contact sheets do not prove lost diagnostic structure.',
                'No classifier scores, no causal accuracy or specificity claim.', 'Incomplete patient identifiers prevent certification of patient independence.',
                'Fixed diagnostic seeds are reproducible but do not recreate historical training random streams.'],
        compute_estimate='CPU only, no backbone forward pass; expected2–6minutes including TensorFlow import.')
    write(OUT/'audit_plan.json', plan)
    print(json.dumps({'prepared': len(sample), 'plan_sha256': sha(OUT/'audit_plan.json')}, indent=2), flush=True)


def pixel_summary(values):
    import numpy as np
    a = np.asarray(values, dtype=np.float64)
    if not np.isfinite(a).all(): raise ValueError('Nonfinite pixels')
    return dict(min=float(a.min()), max=float(a.max()), below_zero_fraction=float(np.mean(a < 0)),
                above_one_fraction=float(np.mean(a > 1)), zero_fraction=float(np.mean(a == 0)),
                one_fraction=float(np.mean(a == 1)), mean=float(a.mean()), std=float(a.std()))


def run():
    started = time.monotonic(); plan = read(OUT/'audit_plan.json')
    if (OUT/'audit_results.json').exists(): raise ValueError('Preserving completed audit')
    for field in ['input_sha256', 'code_sha256']:
        for name, expected in plan[field].items():
            if sha(ROOT/name) != expected: raise ValueError(f'Frozen input/code changed: {name}')
    if sha(OUT/'sample.csv') != plan['sample_sha256']: raise ValueError('Frozen sample changed')
    for name, expected in plan['runtime_source_sha256'].items():
        if sha(runtime_dir()/name) != expected: raise ValueError(f'Pinned Keras source changed: {name}')
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import tensorflow as tf
    import keras
    import numpy as np
    from PIL import Image, ImageDraw
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    if tf.config.get_visible_devices('GPU'): raise ValueError('CPU-only audit required')
    if tf.__version__ != '2.21.0' or keras.__version__ != '3.15.1': raise ValueError('Unexpected runtime')
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    actual_source = Path(keras.__file__).resolve().parent/'src'
    for name, expected in plan['runtime_source_sha256'].items():
        if sha(actual_source/name) != expected: raise ValueError('Imported runtime differs from frozen source')
    def layer_from(spec, seed=None, correct_range=False):
        config = deepcopy(spec['config'])
        if seed is not None: config['seed'] = seed
        if correct_range and spec['class_name'] == 'RandomContrast': config['value_range'] = (0, 1)
        return getattr(tf.keras.layers, spec['class_name']).from_config(config)
    prefix = [layer_from(spec) for spec in plan['serialized_preprocessing']]
    pixels = np.tile(np.array([0, 64, 128, 192, 255], np.float32)[:, None], (1, 3)).reshape(1, 1, 5, 3)
    normalized = tf.constant(pixels/255.)
    negative = normalized/255.
    for layer in prefix: normalized, negative = layer(normalized), layer(negative)
    expected = (pixels/255.-np.array([.485,.456,.406]))/np.array([.229,.224,.225])
    error = float(np.max(np.abs(normalized.numpy()-expected)))
    if error > .01: raise ValueError('Serialized preprocessing fails expected ImageNet affine')
    norm = dict(correct_chain_max_absolute_error=error, tolerance=.01,
                extra_divide255_negative_control_max_error=float(np.max(np.abs(negative.numpy()-expected))),
                expected_affine='(pixel/255-ImageNet_mean)/ImageNet_std', normalization_correction_needed=False,
                actual_outputs=normalized.numpy().tolist(), expected_outputs=expected.tolist())
    sample = rows(OUT/'sample.csv'); stage_records=[]; paired=[]; display=[]; sequential_errors=[]
    for image_index, row in enumerate(sample):
        if sha(local(row['image_path'])) != row['sha256']: raise ValueError('Image bytes changed')
        image = tf.io.decode_jpeg(tf.io.read_file(str(local(row['image_path']))), channels=3)
        original = tf.cast(tf.image.resize(image, [300,300], antialias=True), tf.float32)[None]/255.
        for view in range(plan['views_per_image']):
            a = original; b = original
            for index, spec in enumerate(plan['serialized_augmentation']):
                seed = fixed_seed(row['image_id'], view, index)
                old = layer_from(spec, seed=seed); corrected = layer_from(spec, seed=seed, correct_range=True)
                a = old(a, training=True); b = corrected(b, training=True)
                if index < 4 and not np.array_equal(a.numpy(), b.numpy()):
                    raise ValueError('Paired seeds failed to preserve pre-contrast transformations')
                item = dict(source=row['source'], diagnosis=row['diagnosis'], image_id=row['image_id'], view=view,
                            layer=spec['class_name'], **pixel_summary(a.numpy()))
                stage_records.append(item)
                if spec['class_name'] in ['RandomContrast','RandomBrightness','GaussianNoise']:
                    delta=np.abs(a.numpy()-b.numpy())
                    paired.append(dict(source=row['source'], diagnosis=row['diagnosis'], image_id=row['image_id'],
                        view=view, stage=spec['class_name'], max_absolute_difference=float(delta.max()),
                        mean_absolute_difference=float(delta.mean()), changed_channel_fraction=float(np.mean(delta > 1e-7))))
            if view == 0:
                sequential_config=deepcopy(plan['serialized_sequential'])
                transform_index=0
                for spec in sequential_config['layers']:
                    if spec['class_name']=='InputLayer': continue
                    spec['config']['seed']=fixed_seed(row['image_id'],view,transform_index);transform_index+=1
                actual_sequential=tf.keras.Sequential.from_config(sequential_config)
                replay=actual_sequential(original,training=True).numpy()
                replay_error=float(np.max(np.abs(replay-a.numpy())))
                if replay_error>1e-6: raise ValueError(f'Whole Sequential and layer-wise augmentation differ: {replay_error}')
                sequential_errors.append(replay_error)
                display.append((row, original.numpy()[0], a.numpy()[0]))
        print(f'Augmentation audit {image_index+1}/{len(sample)}', flush=True)
    # Bound random-transform probes only confirm documented parameter semantics; no model predictions.
    tiny=tf.zeros((4096, 4, 4, 3), tf.float32); semantics={}
    for kind in ['RandomContrast', 'RandomSaturation', 'RandomErasing', 'RandomHue', 'RandomBrightness']:
        spec=next(spec for spec in plan['serialized_augmentation'] if spec['class_name']==kind)
        layer=layer_from(spec, seed=SEED); transform=layer.get_random_transformation(tiny, training=True)
        if kind=='RandomContrast':
            values=transform['contrast_factor'].numpy(); semantics[kind]=dict(serialized_factor=spec['config']['factor'],
                value_range=spec['config']['value_range'], theoretical_multiplier_min=1., theoretical_multiplier_max=1.18,
                observed_multiplier_min=float(values.min()), observed_multiplier_max=float(values.max()), symmetric=False)
            if values.min()<1. or values.max()>1.18: raise ValueError('Contrast semantics differ from source audit')
        elif kind=='RandomSaturation':
            values=transform['factor'].numpy(); semantics[kind]=dict(theoretical_multiplier_min=2/3, theoretical_multiplier_max=1.5,
                observed_multiplier_min=float(values.min()), observed_multiplier_max=float(values.max()))
        elif kind=='RandomErasing':
            semantics[kind]=dict(theoretical_mean_application_probability=.075,
                observed_application_fraction=float(np.mean(transform['apply_erasing'].numpy())),
                fill='standard-normal pixels clipped to[0,1]; not uniform noise', area='sqrt(U(.02,.12)*U(.02,.12)) before integer rounding/clipping')
        elif kind=='RandomHue':
            values=transform['factor'].numpy();semantics[kind]=dict(theoretical_signed_hue_shift_min=-.02,theoretical_signed_hue_shift_max=.02,
                observed_shift_min=float(values.min()),observed_shift_max=float(values.max()))
        else:
            values=transform['rgb_delta'].numpy();semantics[kind]=dict(theoretical_additive_shift_min=-.1,theoretical_additive_shift_max=.1,
                observed_shift_min=float(values.min()),observed_shift_max=float(values.max()),output_clipped_to=[0,1])
    pages=[]
    for start in range(0,len(display),6):
        page=Image.new('RGB',(640,6*234+30),'white'); draw=ImageDraw.Draw(page)
        draw.text((10,6),'ORIGINAL FIT IMAGE                   EXISTING AUGMENTATION / FIXED VIEW 0',fill='black')
        for pos,(row,original,augmented) in enumerate(display[start:start+6]):
            y=30+pos*234
            label=f"{row['source']} / {row['diagnosis']} / {row['image_id']}"
            draw.text((10,y),label,fill='black')
            for column,values in enumerate([original,augmented]):
                tile=Image.fromarray(np.rint(np.clip(values,0,1)*255).astype('uint8')).resize((210,210))
                page.paste(tile,(10+column*320,y+20))
        path=OUT/f'contact_sheet_{start//6+1:02d}.jpg'
        if path.exists(): raise ValueError('Preserving existing contact sheet')
        page.save(path,quality=92); pages.append(relative(path))
    write_csv(OUT/'stage_pixel_metrics.csv',stage_records);write_csv(OUT/'paired_contrast_range_probe.csv',paired)
    summary={}
    for name in [spec['class_name'] for spec in plan['serialized_augmentation']]:
        subset=[row for row in stage_records if row['layer']==name]
        summary[name]={key:float(np.mean([row[key] for row in subset])) for key in
            ['below_zero_fraction','above_one_fraction','zero_fraction','one_fraction','mean','std']}
    pair_summary={}
    for name in ['RandomContrast','RandomBrightness','GaussianNoise']:
        subset=[row for row in paired if row['stage']==name]
        pair_summary[name]=dict(views_with_any_difference=sum(row['max_absolute_difference']>1e-7 for row in subset),
            total_views=len(subset),mean_absolute_difference=float(np.mean([row['mean_absolute_difference'] for row in subset])),
            mean_changed_channel_fraction=float(np.mean([row['changed_channel_fraction'] for row in subset])))
    results=dict(completed_at_utc=now(),runtime_seconds=time.monotonic()-started,training_only=True,
        model_training=False,model_predictions=False,scored_or_calibration_data_used=False,
        tensorflow=tf.__version__,keras=keras.__version__,normalization=norm,semantics=semantics,
        whole_sequential_replay_checks=len(sequential_errors), whole_sequential_max_error=max(sequential_errors),
        stage_mean_metrics=summary,paired_range_probe=pair_summary,contact_sheets=pages,
        correction_relevance_measured=pair_summary['GaussianNoise']['views_with_any_difference']>0,
        interpretation='Input normalization is already present. Contrast has one-sided strengthening and a range declaration mismatch. Pixel differences demonstrate input effects only; no predictive benefit is established.',
        limitations=plan['limits'])
    write(OUT/'audit_results.json',results)
    outputs=[OUT/name for name in ['audit_plan.json','sample.csv','stage_pixel_metrics.csv','paired_contrast_range_probe.csv','audit_results.json']]+[ROOT/name for name in pages]
    write(OUT/'audit_complete.json',dict(status='complete',completed_at_utc=now(),training_only=True,
        scored_or_calibration_data_used=False,model_predictions=False,model_training=False,
        inputs_sha256=plan['input_sha256'],code_sha256=plan['code_sha256'],
        outputs_sha256={relative(path):sha(path) for path in outputs}))
    print(json.dumps({'complete':True,'seconds':results['runtime_seconds'],'normalization':norm,
                      'paired_range_probe':pair_summary,'semantics':semantics},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    prepare() if args.prepare_only else run()
