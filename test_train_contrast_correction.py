"""Fixed recipe/resume guards and real Keras model/RNG/inference equivalence."""
from argparse import Namespace
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import train_contrast_correction as adapter


class ContrastAdapterGuards(unittest.TestCase):
    def test_explicit_only_two_strengths(self):
        for strength in [.10,.18]:
            value,expected,rest=adapter.extract_options(['--contrast-strength',str(strength),
                '--expected-initialization-sha256','a'*64,'--seed','42'])
            self.assertEqual(value,strength);self.assertEqual(expected,'a'*64);self.assertEqual(rest,['--seed','42'])
        with self.assertRaises(ValueError):adapter.extract_options([])
        with self.assertRaises(ValueError):adapter.extract_options(['--contrast-strength=.1','--contrast-strength=.18'])
        with self.assertRaises(SystemExit):adapter.extract_options(['--contrast-strength','.15'])

    def test_strict_controlled_recipe(self):
        good={**adapter.FIXED_RECIPE,'seed':42,'sampling_policy_file':'policy.json','fold_assignments':'folds.csv'}
        adapter.validate_recipe(Namespace(**good))
        for key,value in [('dropout_rate',.2),('risk_loss','focal'),('image_size',384),('head_epochs',3),
                          ('warm_start_model','old.keras'),('finalization_mode','all'),('seed',123),('sampling_policy_file',None)]:
            with self.subTest(key=key),self.assertRaises(ValueError):adapter.validate_recipe({**good,key:value})

    def test_resume_must_bind_strength_recipe_and_both_sources(self):
        config=adapter.treatment_config(.18,'a'*64)
        adapter.validate_resume_treatment(config,config)
        for key in adapter.TREATMENT_KEYS:
            bad=deepcopy(config);bad.pop(key)
            with self.assertRaises(ValueError):adapter.validate_resume_treatment(bad,config)
        with self.assertRaises(ValueError):adapter.validate_resume_treatment(adapter.treatment_config(.10,'a'*64),config)
        with self.assertRaises(ValueError):adapter.validate_resume_treatment(adapter.treatment_config(.18,'b'*64),config)

    def test_recipe_does_not_change_inference_or_any_other_layer(self):
        for strength in adapter.STRENGTHS:
            spec=adapter.recipe(strength)
            self.assertEqual(spec['changed_fields'],['factor','value_range'])
            self.assertFalse(spec['inference_changed']);self.assertEqual(spec['factor'],[strength,strength])


@unittest.skipUnless(os.environ.get('RUN_PINNED_CONTRAST_TF_TESTS')=='1' and importlib.util.find_spec('tensorflow') is not None,
                     'Set RUN_PINNED_CONTRAST_TF_TESTS=1 only in the pinned WSL runtime')
class ContrastAdapterTensorFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['CUDA_VISIBLE_DEVICES']='-1'
        import tensorflow as tf
        import keras
        if tf.__version__!='2.21.0' or keras.__version__!='3.15.1':
            raise RuntimeError('Pinned TensorFlow2.21.0/Keras3.15.1 required')
        tf.config.set_visible_devices([],'GPU')
        tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.threading.set_intra_op_parallelism_threads(2)
        cls.tf=tf

    def test_real_original_b1_initialization_rng_and_inference_survive_edit_and_reload(self):
        # Actual original B1 architecture/heads, random weights and32px synthetic
        # input avoid downloads and costly training. Study separately must match
        # the actual ImageNet300px full initial fingerprint before any update.
        import numpy as np
        import train_multitask as trainer
        from controlled_sampling import initial_model_fingerprint
        tf=self.tf
        for strength in adapter.STRENGTHS:
            with self.subTest(strength=strength):
                tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(42)
                tf.keras.mixed_precision.set_global_policy('mixed_float16')
                model=trainer.build_model(32,12,.35,0.,'image_only','efficientnetv2b1',None,'layernorm')
                data={'image':np.linspace(0,1,32*32*3,dtype='float32').reshape(1,32,32,3),
                      'metadata':np.zeros((1,12),dtype='float32')}
                before=model(data,training=False)
                variables_before=initial_model_fingerprint(model)
                with self.assertRaisesRegex(ValueError,'before any optimizer'):
                    adapter.apply_correction(model,strength,'0'*64)
                self.assertEqual(variables_before,initial_model_fingerprint(model))
                self.assertEqual(list(adapter.contrast_layer(model).factor),[0.,.18])
                proof=adapter.apply_correction(model,strength,variables_before['sha256'])
                self.assertEqual(variables_before,initial_model_fingerprint(model))
                self.assertEqual(proof['initial_fingerprint_before'],proof['initial_fingerprint_after'])
                after=model(data,training=False)
                for key in before:np.testing.assert_array_equal(before[key].numpy(),after[key].numpy())
                with TemporaryDirectory(prefix='contrast_adapter_test_') as directory:
                    target=Path(directory).resolve()/'model.keras'
                    self.assertEqual(target.parent,Path(directory).resolve())
                    model.save(target)
                    loaded=tf.keras.models.load_model(target,compile=False)
                    adapter.assert_corrected_model(loaded,strength)
                    predictions=loaded(data,training=False)
                    for key in after:np.testing.assert_array_equal(after[key].numpy(),predictions[key].numpy())
                with self.assertRaises(ValueError):adapter.apply_correction(model,strength,variables_before['sha256'])
                with self.assertRaises(ValueError):adapter.assert_corrected_model(model,next(s for s in adapter.STRENGTHS if s!=strength))

    def test_both_contrast_strengths_sample_both_directions_and_clip_real_range(self):
        import numpy as np
        tf=self.tf
        images=tf.tile(tf.constant([[[[0.,.5,1.],[1.,.5,0.]],[[.5,.5,.5],[0.,1.,.5]]]],tf.float32),(2048,1,1,1))
        old=tf.keras.layers.RandomContrast(.18,seed=42,dtype='float32')
        old_factors=old.get_random_transformation(images)['contrast_factor'].numpy()
        self.assertTrue(np.all(old_factors>=1.))
        for strength in adapter.STRENGTHS:
            layer=tf.keras.layers.RandomContrast((strength,strength),value_range=(0,1),seed=42,dtype='float32')
            factors=layer.get_random_transformation(images)['contrast_factor'].numpy()
            self.assertTrue(np.any(factors<1.) and np.any(factors>1.))
            self.assertGreaterEqual(float(factors.min()),1-strength)
            self.assertLessEqual(float(factors.max()),1+strength)
            output=layer(images,training=True).numpy()
            self.assertGreaterEqual(float(output.min()),0.);self.assertLessEqual(float(output.max()),1.)
            np.testing.assert_array_equal(layer(images,training=False).numpy(),images.numpy())


if __name__=='__main__':unittest.main()
