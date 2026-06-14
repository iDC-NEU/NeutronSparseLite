import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def import_main_with_fake_mindspore():
    numpy = types.ModuleType("numpy")
    numpy.int32 = "int32"

    mindspore = types.ModuleType("mindspore")
    mindspore.int32 = "int32"
    mindspore.float16 = "float16"
    mindspore.Tensor = object
    mindspore.COOTensor = object

    context = types.SimpleNamespace(set_context=lambda **kwargs: None, PYNATIVE_MODE="PYNATIVE_MODE")
    ops = types.SimpleNamespace(TensorScatterAdd=object)

    mindspore.context = context
    mindspore.ops = ops

    sys.modules["numpy"] = numpy
    sys.modules["mindspore"] = mindspore
    sys.modules["mindspore.context"] = context
    sys.modules["mindspore.ops"] = ops
    sys.modules.pop("NeutronSparseLiteRun", None)

    sys.path.insert(0, str(ROOT))
    try:
        return importlib.import_module("NeutronSparseLiteRun")
    finally:
        sys.path.remove(str(ROOT))


class OptionalOpsNnBackendTests(unittest.TestCase):
    def test_load_optional_ops_nn_backend_imports_available_helper_modules(self):
        main = import_main_with_fake_mindspore()

        with tempfile.TemporaryDirectory() as temp_dir:
            ops_nn_root = Path(temp_dir) / "ops-nn"
            util_dir = ops_nn_root / "scripts" / "util"
            util_dir.mkdir(parents=True)
            (ops_nn_root / "scripts" / "__init__.py").write_text("", encoding="utf-8")
            (util_dir / "__init__.py").write_text("", encoding="utf-8")
            (util_dir / "const_var.py").write_text("VALUE = 1\n", encoding="utf-8")
            (ops_nn_root / "matmul" / "mat_mul").mkdir(parents=True)

            backend = main.load_optional_ops_nn_backend(ops_nn_root)

        self.assertTrue(backend["available"])
        self.assertIn("scripts.util.const_var", backend["imported_modules"])
        self.assertIn("matmul/mat_mul", backend["op_sources"])
        self.assertEqual(backend["reason"], "")

    def test_load_optional_ops_nn_backend_falls_back_when_root_is_missing(self):
        main = import_main_with_fake_mindspore()

        backend = main.load_optional_ops_nn_backend(ROOT / "missing-ops-nn")

        self.assertFalse(backend["available"])
        self.assertEqual(backend["imported_modules"], [])
        self.assertIn("not found", backend["reason"])


if __name__ == "__main__":
    unittest.main()
