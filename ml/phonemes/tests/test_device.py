import os
import unittest
from unittest.mock import patch

import torch
from phonemes import device


class TestDevice(unittest.TestCase):

    def setUp(self):
        device.set_device(None)
        env = patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(device.DEVICE_ENV, None)
        self.addCleanup(device.set_device, None)

    def test_set_device_wins(self):
        os.environ[device.DEVICE_ENV] = "cuda"
        device.set_device("cpu")
        self.assertEqual(device.get_device(), torch.device("cpu"))

    def test_env(self):
        os.environ[device.DEVICE_ENV] = "cpu"
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(device.get_device(), torch.device("cpu"))

    def test_auto_is_cuda_when_available(self):
        device.set_device("auto")
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(device.get_device().type, "cuda")

    def test_default_is_cpu_otherwise(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(device.get_device(), torch.device("cpu"))
