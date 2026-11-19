"""Bounded CPU checks of controlled exposure, identity binding and TensorFlow rows."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from controlled_sampling import (canonical_frame, derive_base_source_weights, digest, expected_probabilities,
    exposure_report, initial_model_fingerprint, load_policy, make_policy, remaining_draws,
    stage_budget_evidence, with_added_source)


def fixture(include_siim=False):
    rows = []
    def lesion(source, label, patient, name, photos=1, unknown=False):
        for photo in range(photos):
            rows.append({"source": source, "image_id": f"{name}_{photo}", "sha256": f"hash_{name}_{photo}",
                "image_path": f"{name}_{photo}.jpg", "lesion_id": name,
                "split_group_id": f"{source}::{patient or name}", "patient_id": patient,
                "target": label, "diagnosis": "UNKNOWN" if unknown else "MEL" if label else "NV",
                "diagnosis_label_available": int(not unknown), "width": 640, "height": 480})
    lesion("A", 1, "p1", "a", 1); lesion("A", 1, "p1", "b", 3); lesion("A", 1, "p2", "c", 1)
    lesion("A", 0, None, "d", 1); lesion("A", 0, None, "e", 3)
    lesion("B", 1, "p1", "f", 2); lesion("B", 0, "p1", "g", 1)
    if include_siim:
        lesion("SIIM_ISIC_2020", 1, "p1", "s1", 1)
        lesion("SIIM_ISIC_2020", 0, "p1", "s2", 3, unknown=True)
        lesion("SIIM_ISIC_2020", 0, "p2", "s3", 1)
    return pd.DataFrame(rows)


def policy_for(frame, **kwargs):
    weights = derive_base_source_weights(fixture())
    if "SIIM_ISIC_2020" in set(frame.source):
        weights = with_added_source(weights)
    return make_policy(frame, weights, seed=42, head_epochs=2, fine_tune_epochs=4,
        steps_per_epoch=16, batch_size=4, metadata_age_median=50., **kwargs)


class ControlledSamplingTests(unittest.TestCase):
    def test_expected_patient_lesion_photo_exposure_and_source_class_control(self):
        frame = canonical_frame(fixture(True))
        base = derive_base_source_weights(fixture())
        weights = with_added_source(base)
        probability = expected_probabilities(frame, weights)
        frame["probability"] = probability
        self.assertAlmostEqual(probability.sum(), 1.)
        self.assertAlmostEqual(frame.loc[frame.target.eq(1), "probability"].sum(), .25)
        for target, class_mass in ((0, .75), (1, .25)):
            self.assertAlmostEqual(frame.loc[frame.source.eq("SIIM_ISIC_2020") & frame.target.eq(target), "probability"].sum(), class_mass * .25)
            for source in base[str(target)]:
                self.assertAlmostEqual(weights[str(target)][source], base[str(target)][source] * .75)
        positive_a = frame.loc[frame.source.eq("A") & frame.target.eq(1)]
        patient_masses = positive_a.groupby("patient_unit").probability.sum()
        np.testing.assert_allclose(patient_masses, np.repeat(patient_masses.iloc[0], 2))
        a = positive_a.loc[positive_a.lesion_id.eq("a"), "probability"].sum()
        b = positive_a.loc[positive_a.lesion_id.eq("b"), "probability"].sum()
        self.assertAlmostEqual(a, b)
        np.testing.assert_allclose(positive_a.loc[positive_a.lesion_id.eq("b"), "probability"], b / 3)
        self.assertEqual(frame.loc[frame.source.eq("A") & frame.target.eq(0), "patient_unit"].nunique(), 2)

    def test_exact_stage_class_source_quotas_and_reproducibility(self):
        frame = fixture(True)
        policy = policy_for(frame)
        self.assertEqual(policy, policy_for(frame.sample(frac=1., random_state=3)))
        canonical = canonical_frame(frame)
        for spec in policy["stages"].values():
            selected = canonical.iloc[spec["draw_indices"]]
            self.assertEqual(int(selected.target.sum()), len(selected) // 4)
            for target in (0, 1):
                subset = selected.loc[selected.target.eq(target)]
                self.assertEqual(subset.source.eq("SIIM_ISIC_2020").sum(), len(subset) // 4)
        report = exposure_report(frame, policy)
        self.assertEqual(report["status"], "planned_schedule")
        self.assertEqual(report["draws"], 384)
        self.assertTrue(report["resolution_class"])
        actual = exposure_report(frame, policy, {"head": 1, "finetune": 0})
        self.assertEqual(actual["draws"], 64)
        self.assertEqual(actual["status"], "consumed_completed_epochs")

    def test_policy_binds_labels_patient_dimensions_probabilities_and_draws(self):
        frame = fixture(True)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "policy.json"
            policy = policy_for(frame)
            path.write_text(json.dumps(policy))
            load_policy(path, frame)
            for name, value in (("target", 0), ("patient_id", "another_patient"), ("width", 1280)):
                bad = frame.copy(); bad.loc[0, name] = value
                with self.subTest(name=name), self.assertRaises(ValueError):
                    load_policy(path, bad)
            for field in ("probability", "draws"):
                bad = json.loads(json.dumps(policy))
                if field == "probability": bad["images"][0]["expected_probability"] = float("nan")
                else: bad["stages"]["head"]["draw_indices"][0] = 9999
                if field == "draws": bad["content_sha256"] = digest({k:v for k,v in bad.items() if k != "content_sha256"})
                path.write_text(json.dumps(bad))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    load_policy(path, frame)

    def test_resume_offsets_follow_identity_after_manifest_reordering(self):
        frame = fixture(True).sample(frac=1, random_state=11).reset_index(drop=True)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "policy.json"
            path.write_text(json.dumps(policy_for(frame)))
            policy, draws = load_policy(path, frame)
            canonical = canonical_frame(frame)
            for stage, spec in policy["stages"].items():
                np.testing.assert_array_equal(frame.iloc[draws[stage]].image_id,
                                              canonical.iloc[spec["draw_indices"]].image_id)
                np.testing.assert_array_equal(remaining_draws(policy, draws, stage, 1), draws[stage][64:])
                self.assertEqual(len(remaining_draws(policy, draws, stage, spec["epochs"])), 0)
                with self.assertRaises(ValueError): remaining_draws(policy, draws, stage, -1)

    def test_bad_masks_group_crossings_and_probabilities_fail_closed(self):
        frame = fixture(True)
        bads = [pd.concat([frame, frame.iloc[:1]]), frame.assign(target=2), frame.assign(diagnosis_label_available=2)]
        bad = frame.copy(); bad.loc[bad.diagnosis.eq("UNKNOWN"), "diagnosis_label_available"] = 1; bads.append(bad)
        bad = frame.copy(); bad.loc[2, "split_group_id"] = "wrong"; bads.append(bad)
        bad = frame.copy(); bad.loc[2, "patient_id"] = "different"; bads.append(bad)
        for bad in bads:
            with self.assertRaises(ValueError): canonical_frame(bad)
        weights = derive_base_source_weights(fixture())
        for value in (-.1, float("nan"), .123):
            bad = json.loads(json.dumps(weights)); bad["1"]["A"] = value
            with self.assertRaises(ValueError): expected_probabilities(canonical_frame(fixture()), bad)

    def test_tensorflow_schedule_preserves_rows_binary_labels_and_unknown_mask(self):
        import train_multitask as training
        tf = training.tf
        frame = fixture(True)
        frame["diagnosis_index"] = frame.diagnosis.map(training.DIAGNOSIS_TO_INDEX).fillna(0).astype(int)
        frame["age_approx"], frame["sex"], frame["anatom_site_general"] = 50., "unknown", "unknown"
        encoder = training.MetadataEncoder.fit(frame)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            for target, intensity in ((0, 220), (1, 20)):
                path = str(Path(directory) / f"{target}.jpg")
                tf.io.write_file(path, tf.io.encode_jpeg(tf.ones((20,20,3), tf.uint8) * intensity))
                frame.loc[frame.target.eq(target), "runtime_image_path"] = path
            indices = np.array([len(frame)-2, 0, len(frame)-1, 2, 4, len(frame)-3, 5, 6], dtype="int64")
            dataset = training.build_dataset(frame, encoder, 20, 4, True, 2, 42,
                                             sampling_indices=indices, mask_metadata=True)
            self.assertTrue(dataset.options().deterministic)
            for number, (inputs, labels, weights) in enumerate(dataset.take(2)):
                rows = frame.iloc[indices[number*4:(number+1)*4]]
                np.testing.assert_array_equal(labels["high_risk"].numpy().ravel(), rows.target)
                np.testing.assert_array_equal(weights["diagnosis"], rows.diagnosis_label_available)
                np.testing.assert_allclose(tf.reduce_mean(inputs["image"], axis=(1,2,3)),
                    np.where(rows.target.eq(1), 20/255, 220/255), atol=1e-5)
                np.testing.assert_array_equal(weights["high_risk"], np.ones(4))
            # Prove Keras carries an infinite iterator across epoch boundaries with explicit steps.
            frame["age_approx"] = np.arange(len(frame)) + 20
            class Recorder(tf.keras.Model):
                def __init__(self):
                    super().__init__(); self.seen = []
                def train_step(self, data):
                    inputs, _, _ = data
                    self.seen.extend(np.rint(inputs["metadata"][:, 0].numpy() * 100 - 20).astype(int).tolist())
                    return {"loss": tf.constant(0.)}
            full = training.build_dataset(frame, encoder, 20, 2, True, 2, 42, sampling_indices=indices)
            recorder = Recorder(); recorder.compile(optimizer="sgd", run_eagerly=True)
            recorder.fit(full, epochs=2, steps_per_epoch=2, verbose=0)
            self.assertEqual(recorder.seen, indices.tolist())
            resumed = training.build_dataset(frame, encoder, 20, 2, True, 2, 42, sampling_indices=indices[4:])
            recorder = Recorder(); recorder.compile(optimizer="sgd", run_eagerly=True)
            recorder.fit(resumed, initial_epoch=1, epochs=2, steps_per_epoch=2, verbose=0)
            self.assertEqual(recorder.seen, indices[4:].tolist())

    def test_direct_selection_does_not_call_blend_search_or_crossfit(self):
        import train_multitask as training
        from compare_model_runs import operating_metrics
        frame = fixture().drop_duplicates("lesion_id").reset_index(drop=True)
        frame["target_name"] = frame.target.map({0:"non_melanoma", 1:"melanoma"})
        frame["diagnosis_index"] = frame.diagnosis.map(training.DIAGNOSIS_TO_INDEX)
        direct = np.asarray([.9 if y else .2 for y in frame.target], dtype="float32")
        diagnosis = np.zeros((len(frame),8), dtype="float32"); diagnosis[:,4] = 1.
        class Model:
            def predict(self, *args, **kwargs): return {"high_risk":direct[:,None], "diagnosis":diagnosis}
        callback = training.LesionValidation(frame, None, "melanoma", .95, operating=True, selection_score="direct")
        callback.set_model(Model())
        logs = {}
        with patch.object(training, "select_probability_blend", side_effect=AssertionError("No blend search")), \
             patch("operating_policy.crossfit_policy", side_effect=AssertionError("No crossfit")):
            callback.on_epoch_end(0, logs)
        self.assertEqual(logs["val_lesion_direct_weight"], 1.)
        self.assertEqual(logs["val_operating_score"], operating_metrics(frame.target.to_numpy(), direct, .95)["specificity"])

    def test_model_initialization_hash_covers_names_shapes_types_and_bytes(self):
        class Variable:
            name = "kernel"
            path = "dense/kernel"
            def __init__(self, data): self.data=np.asarray(data)
            def numpy(self): return self.data
        class Model:
            def __init__(self, data): self.variables=[Variable(data)]
        first=initial_model_fingerprint(Model(np.ones((2,3), dtype="float32")))
        self.assertEqual(first, initial_model_fingerprint(Model(np.ones((2,3), dtype="float32"))))
        for values in (np.zeros((2,3), dtype="float32"),np.ones((3,2), dtype="float32"),np.ones((2,3), dtype="float64")):
            self.assertNotEqual(first["sha256"], initial_model_fingerprint(Model(values))["sha256"])
        import train_multitask as training
        tf=training.tf
        inputs=tf.keras.Input((2,))
        model=tf.keras.Model(inputs,tf.keras.layers.Dropout(.1,seed=42)(inputs))
        self.assertGreater(len(model.variables),len(model.weights))
        before=initial_model_fingerprint(model)
        model.variables[0].assign_add(np.array([0,1],dtype="int64"))
        self.assertNotEqual(before["sha256"],initial_model_fingerprint(model)["sha256"])

    def test_completion_requires_consumed_batches_and_allows_loss_scale_update_skips(self):
        policy=policy_for(fixture())
        evidence=stage_budget_evidence(policy,"head",32,7,4)
        self.assertEqual(evidence["microbatches"],32)
        self.assertEqual(evidence["image_draws"],128)
        self.assertEqual(evidence["optimizer_update_shortfall"],1)
        for batches in (31,33):
            with self.assertRaisesRegex(ValueError,"batch budget"):
                stage_budget_evidence(policy,"head",batches,8,4)

    def test_loss_scale_overflow_does_not_change_consumed_batch_budget(self):
        import train_multitask as training
        tf=training.tf
        policy=policy_for(fixture())
        optimizer=tf.keras.mixed_precision.LossScaleOptimizer(
            tf.keras.optimizers.SGD(learning_rate=.01,gradient_accumulation_steps=4), initial_scale=128.)
        variable=tf.Variable(1.,dtype=tf.float32)
        class Model:
            pass
        model=Model();model.optimizer=optimizer
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            counter=training.ControlledBudget(Path(directory),policy,"head",4)
            counter.set_model(model)
            for step in range(32):
                gradient=tf.constant(float("inf") if step==0 else 1.,dtype=tf.float32)
                optimizer.apply_gradients([(gradient,variable)])
                counter.on_train_batch_end(step%16,{"loss":1.})
                if step%16==15:
                    counter.on_epoch_end(step//16,{})
            evidence=json.loads((Path(directory)/"sampling_budget_head.json").read_text())
            self.assertEqual(evidence["microbatches"],32)
            self.assertEqual(evidence["optimizer_updates"],7)
            self.assertEqual(evidence["nominal_optimizer_updates"],8)
            self.assertEqual(float(optimizer.dynamic_scale.numpy()),64.)
            resumed=training.ControlledBudget(Path(directory),policy,"head",4,completed_epochs=1)
            self.assertEqual(resumed.consumed,16)
            with self.assertRaisesRegex(ValueError,"non-finite loss"):
                resumed.on_train_batch_end(0,{"loss":float("nan")})
            with self.assertRaisesRegex(ValueError,"complete epoch"):
                resumed.on_epoch_end(1,{})

    def test_legacy_resume_defaults_and_controlled_policy_hash_binding(self):
        import train_multitask as training
        with patch("sys.argv", ["train_multitask.py"]): args = training.parse_args()
        self.assertIsNone(args.sampling_policy_file)
        self.assertEqual(args.selection_score, "legacy")
        config=json.loads(json.dumps(vars(args), default=str)); saved=dict(config)
        saved.pop("selection_score"); saved.pop("sampling_policy_file")
        frame=fixture().assign(age_approx=50., sex="unknown", anatom_site_general="unknown")
        encoder=training.MetadataEncoder.fit(frame)
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path=Path(directory)
            (path/"run_config.json").write_text(json.dumps(saved))
            (path/"metadata_schema.json").write_text(json.dumps(asdict(encoder)))
            (path/"split_summary.json").write_text("{}")
            training.validate_resume_state(path,config,encoder,{})
            config["sampling_policy_file_sha256"]="changed"
            with self.assertRaisesRegex(ValueError,"sampling_policy_file_sha256"):
                training.validate_resume_state(path,config,encoder,{})


if __name__ == "__main__":
    unittest.main()
