"""対局用ネットワークと入力のデバイスを確認する。"""

import unittest
from unittest.mock import patch

import torch

from src.policy_gtp_engine import PolicyGTPEngine
from src.policy_network import PolicyNetwork
from src.value_network import ValueNetwork


class InferenceDeviceTest(unittest.TestCase):
    def test_unavailable_mps_is_explicit(self):
        with patch("torch.backends.mps.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "MPS"):
                PolicyGTPEngine(9, model=PolicyNetwork(9), device="mps")

    def _check_device(self, device):
        for mode in ("policy", "policyvalue", "mcts"):
            with self.subTest(mode=mode):
                models = [PolicyNetwork(9)]
                if mode != "policy":
                    models.append(ValueNetwork(9))
                observed = set()

                def record(model, inputs):
                    self.assertEqual(next(model.parameters()).device.type, device)
                    self.assertEqual(inputs[0].device.type, device)
                    observed.add(model)

                for model in models:
                    model.register_forward_pre_hook(record)
                engine = PolicyGTPEngine(
                    9, model=models[0], value_model=models[1] if len(models) > 1 else None,
                    simulations=3 if mode == "mcts" else None, device=device,
                )
                self.assertIsNotNone(engine.genmove("black"))
                self.assertEqual(observed, set(models))

    def test_cpu(self):
        self._check_device("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps(self):
        self._check_device("mps")
