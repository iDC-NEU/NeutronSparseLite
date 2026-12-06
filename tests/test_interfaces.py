"""CPU tests for public argument handling. Device execution is mocked."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.ms = Mock()
        with patch.dict(sys.modules, mindspore=self.ms, numpy=np):
            self.api = load(ROOT / "NeutronSparseLiteRun.py")
        self.api.HybridSpMMEngine = Mock()
        self.api.AscendCSpMMEngine = Mock()

    def test_defaults_and_legacy_height(self):
        self.ms.context.set_context.assert_not_called()
        self.api.create_spmm()
        cfg = self.api.HybridSpMMEngine.call_args.args[0]
        self.assertEqual((cfg.data_root, cfg.blk_h, cfg.blk_w, cfg.embed_dim),
                         ("./data_save/reddit", 2048, 32, 256))
        self.assertEqual(self.api.SpMMConfig("reddit").blk_h, 8192)
        self.ms.context.set_context.assert_called_once()

    def test_custom_device_and_graph(self):
        result = self.api.create_spmm("other", backend="direct", data_root="/graphs/g",
                                      feature_dim=128, device_id=2, block_height=512)
        call = self.api.AscendCSpMMEngine.call_args
        self.assertIs(result, self.api.AscendCSpMMEngine.return_value)
        self.assertEqual(call.kwargs, {"direct": True})
        cfg = call.args[0]
        self.assertEqual((cfg.data_root, cfg.embed_dim, cfg.blk_h), ("/graphs/g", 128, 512))
        self.assertEqual(self.ms.context.set_context.call_args.kwargs["device_id"], 2)
        with self.assertRaises(RuntimeError):
            self.api.create_spmm(device_id=1)

    def test_cli_default_and_custom(self):
        with patch.object(self.api, "run_benchmark") as run:
            with patch.object(sys, "argv", ["run"]):
                self.api.main()
            self.assertEqual(run.call_args.args[1:], ("mindspore", 15, 5, .02, .02))
            with patch.object(sys, "argv", ["run", "--backend", "compare-direct",
                                            "--dataset", "example", "--feature-dim", "64"]):
                self.api.main()
            cfg, mode = run.call_args.args[:2]
            self.assertEqual((cfg.dataset, cfg.embed_dim, mode), ("example", 64, "compare-direct"))

    def test_comparisons_and_mismatch(self):
        cfg = self.api.SpMMConfig("graph", embed_dim=2)
        ref = self.api.HybridSpMMEngine.return_value
        alt = self.api.AscendCSpMMEngine.return_value
        for engine in (ref, alt):
            engine.num_global_nodes = 3
            engine.forward.return_value.asnumpy.return_value = np.ones((3, 2), np.float16)
        for mode in ("compare", "compare-direct"):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.api.run_benchmark(cfg, mode, 2, 1, .02, .02)
            self.assertIn("median forward speedup", out.getvalue())
            self.assertEqual(self.api.AscendCSpMMEngine.call_args.kwargs["direct"],
                             mode == "compare-direct")
        alt.forward.return_value.asnumpy.return_value[0, 0] = 7
        with self.assertRaises(AssertionError), contextlib.redirect_stdout(io.StringIO()):
            self.api.run_benchmark(cfg, "compare-direct", 2, 1, .02, .02)

    def test_prepare_arguments(self):
        prep = load(ROOT / "prepare/NeutronSparsePrepare.py")
        with patch.object(prep, "NeutronSparsePreprocessor") as make:
            prep.main([])
            cfg = make.call_args.args[0]
            self.assertEqual((cfg.dataset, cfg.block_h, cfg.block_w), ("reddit", 2048, 32))
            prep.main(["--dataset", "g", "--block-height", "512", "--block-width", "16"])
            cfg = make.call_args.args[0]
            self.assertEqual((cfg.dataset, cfg.block_h, cfg.block_w), ("g", 512, 16))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                prep.main(["--block-width", "0"])

    def test_graph_filename(self):
        coo = load(ROOT / "prepare/mtx2coo.py")
        csr = load(ROOT / "prepare/generate_csr.py")
        with patch.object(coo, "load_mtx_and_save_coo") as convert:
            coo.main(["--dataset", "demo"])
            convert.assert_called_once_with("demo", "../origin_data/data_mtx/demo.mtx")
        with patch.object(csr, "load_mtx_and_save_csr") as convert, patch.object(
                csr.os.path, "exists", return_value=False), contextlib.redirect_stdout(io.StringIO()):
            csr.main(["--dataset", "demo"])
            convert.assert_called_once_with("demo", "../origin_data/data_mtx/demo.mtx")
