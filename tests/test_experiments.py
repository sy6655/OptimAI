from __future__ import annotations

import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from sam_study.config import Config, MeasurementConfig, load_config, sam_active
from sam_study.data import build_data
from sam_study.matching import DEFAULT_PLAN, freeze_plan, select_pairs
from sam_study.measurement import (hessian_vector_product, lanczos_largest, mean_loss_gradient,
                                   measure_model, neighborhood_sharpness)
from sam_study.models import build_model
from sam_study.optimization import global_norm, optimization_step
from sam_study.training import train
from sam_study.utils import capture_rng, state_fingerprint


ROOT = Path(__file__).resolve().parents[1]


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        self.inputs = torch.randn(5, 3)
        self.targets = torch.tensor([0, 1, 0, 1, 0])

    def test_sam_update_matches_definition_and_global_radius(self):
        model = nn.Linear(3, 2)
        expected = copy.deepcopy(model)
        parameters = list(expected.parameters())
        gradients = torch.autograd.grad(F.cross_entropy(expected(self.inputs), self.targets), parameters)
        norm = global_norm(list(gradients))
        originals = [p.detach().clone() for p in parameters]
        with torch.no_grad():
            for p, gradient in zip(parameters, gradients):
                p.add_(0.05 * gradient / norm)
        outer = torch.autograd.grad(F.cross_entropy(expected(self.inputs), self.targets), parameters)
        with torch.no_grad():
            for p, original, gradient in zip(parameters, originals, outer):
                p.copy_(original - 0.1 * (gradient + 0.02 * original))
        result = optimization_step(model, torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.02),
                                   self.inputs, self.targets, "sam", 0.05, torch.Generator().manual_seed(8))
        self.assertAlmostEqual(result["perturbation_norm"], 0.05, places=6)
        for actual, target in zip(model.parameters(), expected.parameters()):
            torch.testing.assert_close(actual, target)
        self.assertEqual(result["backwards"], 2)

    def test_rp_update_uses_random_direction_and_restores_weights(self):
        model = nn.Linear(3, 2)
        expected = copy.deepcopy(model)
        parameters = list(expected.parameters())
        generator = torch.Generator().manual_seed(21)
        directions = [torch.randn(p.shape, generator=generator) for p in parameters]
        norm = global_norm(directions)
        originals = [p.detach().clone() for p in parameters]
        with torch.no_grad():
            for p, direction in zip(parameters, directions):
                p.add_(0.05 * direction / norm)
        gradients = torch.autograd.grad(F.cross_entropy(expected(self.inputs), self.targets), parameters)
        with torch.no_grad():
            for p, original, gradient in zip(parameters, originals, gradients):
                p.copy_(original - 0.1 * gradient)
        global_rng = torch.get_rng_state().clone()
        result = optimization_step(model, torch.optim.SGD(model.parameters(), lr=0.1), self.inputs,
                                   self.targets, "rp", 0.05, torch.Generator().manual_seed(21))
        torch.testing.assert_close(global_rng, torch.get_rng_state())
        self.assertAlmostEqual(result["perturbation_norm"], 0.05, places=6)
        self.assertEqual(result["backwards"], 1)
        for actual, target in zip(model.parameters(), expected.parameters()):
            torch.testing.assert_close(actual, target)

    def test_bn_updates_once_per_sam_step(self):
        model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 2))
        expected = copy.deepcopy(model)
        expected(self.inputs)
        optimization_step(model, torch.optim.SGD(model.parameters(), lr=0.01), self.inputs,
                          self.targets, "sam", 0.05, torch.Generator().manual_seed(0))
        self.assertEqual(model[1].num_batches_tracked.item(), 1)
        torch.testing.assert_close(model[1].running_mean, expected[1].running_mean, rtol=0, atol=0)
        torch.testing.assert_close(model[1].running_var, expected[1].running_var, rtol=0, atol=0)

    def test_early_and_late_counts_and_boundaries(self):
        for epochs in (5, 200):
            early = [sam_active("early_sam", epoch, epochs, 0.5) for epoch in range(epochs)]
            late = [sam_active("late_sam", epoch, epochs, 0.5) for epoch in range(epochs)]
            self.assertEqual(sum(early), sum(late))
            self.assertEqual(early, late[::-1])
        self.assertTrue(sam_active("early_sam", 99, 200, 0.5))
        self.assertFalse(sam_active("early_sam", 100, 200, 0.5))
        self.assertFalse(sam_active("late_sam", 99, 200, 0.5))
        self.assertTrue(sam_active("late_sam", 100, 200, 0.5))


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(1)
        self.model = nn.Linear(3, 2).double().eval()
        self.inputs = torch.randn(7, 3, dtype=torch.float64)
        self.targets = torch.tensor([0, 1, 1, 0, 1, 0, 1])
        self.loader = DataLoader(TensorDataset(self.inputs, self.targets), batch_size=3,
                                 generator=torch.Generator().manual_seed(0))

    def test_subset_gradients_are_sample_weighted_not_batch_weighted(self):
        parameters = list(self.model.parameters())
        loss, gradient = mean_loss_gradient(self.model, self.loader, torch.device("cpu"), parameters)
        expected_loss = F.cross_entropy(self.model(self.inputs), self.targets)
        expected = torch.autograd.grad(expected_loss, parameters)
        self.assertAlmostEqual(loss, expected_loss.item(), places=12)
        for actual, target in zip(gradient, expected):
            torch.testing.assert_close(actual, target)

    def test_hvp_matches_explicit_hessian(self):
        parameters = list(self.model.parameters())
        vector = [torch.randn_like(p) for p in parameters]
        actual = hessian_vector_product(self.model, self.loader, torch.device("cpu"), parameters, vector)
        flat = torch.cat([p.detach().flatten() for p in parameters]).requires_grad_(True)

        def objective(weights):
            return F.cross_entropy(F.linear(self.inputs, weights[:6].view(2, 3), weights[6:]), self.targets)

        matrix = torch.autograd.functional.hessian(objective, flat)
        expected = matrix @ torch.cat([v.flatten() for v in vector])
        torch.testing.assert_close(torch.cat([v.flatten() for v in actual]), expected)

    def test_lanczos_returns_largest_algebraic_not_largest_magnitude(self):
        diagonal = torch.tensor([-8.0, 1.0, 3.0], dtype=torch.float64)
        result = lanczos_largest(lambda vector: [diagonal * vector[0]], [torch.zeros_like(diagonal)],
                                 steps=3, seed=3, tolerance=1e-8)
        self.assertAlmostEqual(result["lambda_max"], 3.0, places=10)
        self.assertTrue(result["converged"])

    def test_pga_constraints_and_exact_restoration(self):
        before = state_fingerprint(self.model)
        config = MeasurementConfig(subset_size=7, steps=4, restarts=2, hessian_steps=0)
        for normalized in (False, True):
            result = neighborhood_sharpness(self.model, self.loader, torch.device("cpu"), config, normalized)
            self.assertGreaterEqual(result["value"], 0)
            self.assertLessEqual(result["coordinate_norm"], result["rho"] + 1e-7)
            self.assertEqual(state_fingerprint(self.model), before)
            again = neighborhood_sharpness(self.model, self.loader, torch.device("cpu"), config, normalized)
            self.assertEqual(result, again)

    def test_measurement_preserves_training_state_buffers_and_rng(self):
        config = load_config(ROOT / "configs/smoke.json")
        config.measurement.hessian_steps = 0
        data = build_data(config)
        model = build_model("tiny", 10).train()
        before = state_fingerprint(model)
        rng = capture_rng()
        measure_model(model, data.probe, torch.device("cpu"), config, data.metadata)
        self.assertTrue(model.training)
        self.assertEqual(state_fingerprint(model), before)
        torch.testing.assert_close(rng["torch"], torch.get_rng_state(), rtol=0, atol=0)


class MatchingTests(unittest.TestCase):
    def rows(self):
        common = {"seed": 0, "normalized_sharpness": 0.01, "train_loss": 0.1,
                  "protocol_sha256": "measurement", "comparison_sha256": "training",
                  "initial_state_sha256": "init", "epoch": 200, "comparison_protocol": {"epochs": 200}}
        return [{**common, "run_id": "a", "method": "sgd", "test_accuracy": 80.0},
                {**common, "run_id": "b", "method": "sam", "test_accuracy": 99.0}]

    def test_matching_never_uses_test_outcomes(self):
        rows = self.rows()
        expected = select_pairs(rows, DEFAULT_PLAN)
        self.assertEqual(len(expected), 1)
        for row in rows:
            del row["test_accuracy"]
        self.assertEqual(select_pairs(rows, DEFAULT_PLAN), expected)

    def test_no_forced_matching_and_incompatible_protocols_rejected(self):
        for key, value in (("normalized_sharpness", 0.5), ("train_loss", 0.8), ("seed", 9),
                           ("protocol_sha256", "other"), ("comparison_sha256", "other"),
                           ("initial_state_sha256", "other"), ("epoch", 100)):
            rows = self.rows()
            rows[1][key] = value
            self.assertEqual(select_pairs(rows, DEFAULT_PLAN), [], key)

    def test_plan_cannot_be_silently_changed_or_registered_after_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "old").mkdir()
            (root / "old/summary.json").write_text("{}")
            with self.assertRaises(ValueError):
                freeze_plan(root, DEFAULT_PLAN)
            freeze_plan(root, DEFAULT_PLAN, allow_existing_results=True)
            with self.assertRaises(ValueError):
                freeze_plan(root, DEFAULT_PLAN | {"train_loss_atol": 0.5})


class IntegrationTests(unittest.TestCase):
    def config(self, method="sam") -> Config:
        config = load_config(ROOT / "configs/smoke.json")
        config.method = method
        return config

    def test_all_methods_analysis_and_remeasurement(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            freeze_plan(root, DEFAULT_PLAN)
            summaries = []
            for method in ("sgd", "sam", "rp", "early_sam", "late_sam", "swa"):
                summaries.append(train(self.config(method), root / method))
            self.assertEqual(len({row["initial_state_sha256"] for row in summaries}), 1)
            self.assertEqual(len({row["protocol_sha256"] for row in summaries}), 1)
            self.assertEqual(len({row["comparison_sha256"] for row in summaries}), 1)
            by_method = {row["method"]: row for row in summaries}
            self.assertEqual(by_method["sam"]["train_backward_batches"], 2 * by_method["sgd"]["train_backward_batches"])
            self.assertEqual(by_method["rp"]["train_backward_batches"], by_method["sgd"]["train_backward_batches"])
            self.assertEqual(by_method["early_sam"]["train_backward_batches"], by_method["late_sam"]["train_backward_batches"])
            process = subprocess.run([sys.executable, str(ROOT / "analyze.py"), "--runs", str(root)],
                                     capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            for name in ("summary.csv", "matched_pairs.csv", "analysis.json", "accuracy_vs_sharpness.png",
                         "metrics_vs_epoch.pdf", "matched_accuracy.png"):
                self.assertTrue((root / "analysis" / name).exists(), name)
            process = subprocess.run([sys.executable, str(ROOT / "measure.py"), str(root / "sam/final.pt"),
                                      "--device", "cpu"], capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            remeasured = json.loads((root / "sam/remeasured.json").read_text())
            for metric in ("sharpness", "normalized_sharpness", "test_accuracy", "train_loss"):
                self.assertAlmostEqual(remeasured[metric], by_method["sam"][metric], places=10)

    def test_epoch_resume_is_identical_for_random_perturbation_and_swa(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            for method in ("rp", "swa"):
                config = self.config(method)
                config.measure_every, config.measure_final = 0, False
                config.measurement.hessian_steps = 0
                train(copy.deepcopy(config), root / f"{method}_full")
                train(copy.deepcopy(config), root / f"{method}_resumed", stop_after_epoch=1)
                train(copy.deepcopy(config), root / f"{method}_resumed", resume=root / f"{method}_resumed/last.pt")
                expected = torch.load(root / f"{method}_full/final.pt", map_location="cpu", weights_only=True)
                actual = torch.load(root / f"{method}_resumed/final.pt", map_location="cpu", weights_only=True)
                for name, tensor in expected["model"].items():
                    torch.testing.assert_close(actual["model"][name], tensor, rtol=0, atol=0)
                self.assertEqual(actual["summary"]["test_loss"], expected["summary"]["test_loss"])


if __name__ == "__main__":
    unittest.main()
