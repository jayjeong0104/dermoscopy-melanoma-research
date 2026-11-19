"""Original controlled trainer with one explicit, serializable contrast correction.

No architecture, optimizer, sampler, resize, loss, or inference changes. The
existing contrast layer and its RNG are retained; only factor/value_range change.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import re
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
STRENGTHS=(.10,.18)
TREATMENT_KEYS=('contrast_strength','contrast_correction','contrast_adapter_sha256','contrast_original_trainer_sha256',
                'expected_initialization_sha256')
FIXED_RECIPE={
    'backbone':'efficientnetv2b1','image_size':300,'batch_size':4,'steps_per_epoch':1000,
    'head_epochs':2,'fine_tune_epochs':4,'fine_tune_layers':100,'learning_rate':3e-4,
    'fine_tune_learning_rate':1e-5,'weight_decay':1e-5,'dropout_rate':.35,
    'head_normalization':'layernorm','training_metadata_policy':'unknown',
    'metadata_modality_dropout':0.,'risk_features':'image_only','risk_loss':'bce',
    'binary_target':'melanoma','label_smoothing':0.,'diagnosis_loss_weight':.25,
    'sampling_alpha':.5,'positive_sampling_fraction':.25,'sampling_unit':'image',
    'sampling_mass_unit':'image','sample_fraction':1.,'gradient_accumulation_steps':4,
    'checkpoint_metric':'lesion_operating','skip_keras_validation':True,'selection_score':'direct',
    'minimum_operating_recall':.95,'tta_transforms':1,'tta_scheme':'d4_v2',
    'finalization_mode':'none','weights':'imagenet','warm_start_model':None,
    'reset_risk_head':False,'hard_negative_weights':None,'archive_epoch_checkpoints':False,
    'freeze_batch_norm':False,'mixed_precision':'auto','data_workers':2,'prefetch_batches':1,
    'test_fold':0,'validation_fold':5,'require_gpu':True,
}


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()
def recipe(strength):
    if strength not in STRENGTHS:raise ValueError('Only preregistered contrast strengths0.10/0.18 are supported')
    return {'version':1,'layer':'augmentation/random_contrast','factor':[strength,strength],
            'value_range':[0.,1.],'original_factor':[0.,.18],'original_value_range':[0.,255.],
            'construction':'Mutate the existing layer after unchanged original build_model; preserve every variable and RNG state.',
            'changed_fields':['factor','value_range'],'inference_changed':False}


def extract_options(argv):
    parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--contrast-strength',type=float,choices=STRENGTHS,required=True)
    parser.add_argument('--expected-initialization-sha256',required=True)
    if sum(item=='--contrast-strength' or item.startswith('--contrast-strength=') for item in argv)!=1:
        raise ValueError('Supply exactly one explicit --contrast-strength')
    options,remaining=parser.parse_known_args(argv)
    if not re.fullmatch('[0-9a-f]{64}',options.expected_initialization_sha256):raise ValueError('Expected initializer must be a SHA256')
    if sum(item=='--expected-initialization-sha256' or item.startswith('--expected-initialization-sha256=') for item in argv)!=1:
        raise ValueError('Supply exactly one expected initializer')
    return options.contrast_strength,options.expected_initialization_sha256,remaining


def validate_recipe(args):
    values=vars(args) if not isinstance(args,dict) else args
    mismatches={key:{'expected':expected,'actual':values.get(key)} for key,expected in FIXED_RECIPE.items()
                if key not in values or values[key]!=expected}
    if mismatches:raise ValueError('Contrast adapter requires the unchanged matched controlled recipe: '+canonical(mismatches))
    if values.get('seed') not in (42,137,314):raise ValueError('Unexpected controlled seed')
    if not values.get('sampling_policy_file') or not values.get('fold_assignments'):
        raise ValueError('Explicit controlled policy and fixed folds are required')


def treatment_config(strength,expected_initialization_sha256):
    if not re.fullmatch('[0-9a-f]{64}',expected_initialization_sha256):raise ValueError('Invalid expected initializer SHA256')
    return dict(contrast_strength=strength,contrast_correction=recipe(strength),
        contrast_adapter_sha256=sha(Path(__file__)),contrast_original_trainer_sha256=sha(ROOT/'train_multitask.py'),
        expected_initialization_sha256=expected_initialization_sha256)


def validate_resume_treatment(saved,current):
    mismatches={key:{'saved':saved.get(key),'current':current[key]} for key in TREATMENT_KEYS
                if key not in saved or saved[key]!=current[key]}
    if mismatches:raise ValueError('Cannot resume a different or unbound contrast treatment: '+canonical(mismatches))


def contrast_layer(model):
    augmentation=model.get_layer('augmentation')
    layers=[layer for layer in augmentation.layers if layer.__class__.__name__=='RandomContrast']
    if len(layers)!=1 or layers[0].name!='random_contrast':raise ValueError('Expected exactly the original named contrast layer')
    return layers[0]


def assert_corrected_model(model,strength):
    layer=contrast_layer(model);expected=recipe(strength)
    config=layer.get_config()
    if list(config['factor'])!=expected['factor'] or list(config['value_range'])!=expected['value_range']:
        raise ValueError('Loaded model does not carry the bound contrast correction')


def expected_config_after(original,strength):
    expected=deepcopy(original)
    augmentation=next(layer for layer in expected['layers'] if layer['config']['name']=='augmentation')
    contrast=next(layer for layer in augmentation['config']['layers'] if layer['config']['name']=='random_contrast')
    contrast['config']['factor']=[strength,strength];contrast['config']['value_range']=[0.,1.]
    return expected


def apply_correction(model,strength,expected_initialization_sha256):
    """Return a stable audit, proving the in-place edit changes no model variable."""
    from controlled_sampling import initial_model_fingerprint
    layer=contrast_layer(model);before_layer=deepcopy(layer.get_config())
    if list(before_layer['factor'])!=[0.,.18] or list(before_layer['value_range'])!=[0.,255.]:
        raise ValueError('Only the untouched historical controlled contrast configuration may be corrected')
    before_config=deepcopy(model.get_config());before=initial_model_fingerprint(model);generator=layer.generator
    if before['sha256']!=expected_initialization_sha256:
        raise ValueError('Fresh candidate initialization differs from the verified matched control before any optimizer creation/update')
    recipe(strength)
    layer.factor=(strength,strength);layer.value_range=(0.,1.)
    assert_corrected_model(model,strength)
    after=initial_model_fingerprint(model);after_config=model.get_config()
    if generator is not layer.generator or before!=after:raise ValueError('Contrast correction changed model variables or RNG')
    if canonical(after_config)!=canonical(expected_config_after(before_config,strength)):
        raise ValueError('An undeclared model configuration changed')
    return dict(version=1,recipe=recipe(strength),expected_initialization_sha256=expected_initialization_sha256,
        initial_fingerprint_before=before['sha256'],
        initial_fingerprint_after=after['sha256'],all_variable_bytes_and_rng_preserved=True,
        only_declared_model_config_fields_changed=True,original_model_config_sha256=digest(before_config),
        corrected_model_config_sha256=digest(after_config),original_contrast_config=before_layer,
        corrected_contrast_config=deepcopy(layer.get_config()))


def main(argv=None):
    strength,expected_initialization,remaining=extract_options(list(sys.argv[1:] if argv is None else argv))
    import train_multitask as trainer
    originals={name:getattr(trainer,name) for name in ['parse_args','validate_args','build_model','create_run_dir']}
    original_resume_keys=trainer.RESUME_CONFIG_KEYS
    original_load_model=trainer.tf.keras.models.load_model
    old_argv=sys.argv;state={};treatment=treatment_config(strength,expected_initialization)
    def parse_args():
        args=originals['parse_args']()
        for key,value in treatment.items():setattr(args,key,value)
        return args
    def validate_args(args):
        originals['validate_args'](args);validate_recipe(args)
        if args.resume_run_dir is not None:
            saved=json.loads((args.resume_run_dir/'run_config.json').read_text(encoding='utf-8'))
            validate_resume_treatment(saved,treatment)
    def create_run_dir(*args,**kwargs):
        directory=originals['create_run_dir'](*args,**kwargs);state['run_dir']=directory;return directory
    def build_model(*args,**kwargs):
        model=originals['build_model'](*args,**kwargs);proof=apply_correction(model,strength,expected_initialization)
        path=state['run_dir']/'contrast_treatment_audit.json'
        if path.exists():
            if json.loads(path.read_text(encoding='utf-8'))!=proof:raise ValueError('Contrast initialization audit changed on resume')
        else:trainer.save_json(path,proof)
        return model
    def load_model(*args,**kwargs):
        model=original_load_model(*args,**kwargs);assert_corrected_model(model,strength);return model
    try:
        sys.argv=[old_argv[0]]+remaining
        trainer.parse_args=parse_args;trainer.validate_args=validate_args
        trainer.create_run_dir=create_run_dir;trainer.build_model=build_model
        trainer.RESUME_CONFIG_KEYS=original_resume_keys+TREATMENT_KEYS
        trainer.tf.keras.models.load_model=load_model
        trainer.main()
    finally:
        sys.argv=old_argv
        for name,value in originals.items():setattr(trainer,name,value)
        trainer.RESUME_CONFIG_KEYS=original_resume_keys;trainer.tf.keras.models.load_model=original_load_model


if __name__=='__main__':main()
