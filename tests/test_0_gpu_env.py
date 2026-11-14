"""Imported first by `python -m unittest discover tests` (modules load in name order, before any test runs or any CUDA context exists): CUDA tests never
land on a GPU that is training. GPUs are numbered by PCI bus (the server's numbering, CLAUDE.md), and unless the caller sets CUDA_VISIBLE_DEVICES the
suite sees no GPU at all; GPU-only tests then skip. To run them, pick an idle GPU: CUDA_VISIBLE_DEVICES=1 python -m unittest discover tests."""
import os
import unittest

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


class GpuEnvTest(unittest.TestCase):
    def test_gpus_are_numbered_by_pci_bus(self):
        self.assertEqual(os.environ["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
