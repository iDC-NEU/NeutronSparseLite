from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RepositoryContractTests(unittest.TestCase):
    def test_preprocess_script_uses_correct_name(self):
        self.assertTrue((ROOT / "prepare" / "NeutronSparsePrepare.py").is_file())
        self.assertFalse((ROOT / "prepare" / "NeurtonSparsePrepare.py").exists())

    def test_readme_commands_reference_existing_preprocess_script(self):
        readme = (ROOT / "README.MD").read_text(encoding="utf-8")
        prepare_readme = (ROOT / "prepare" / "README.MD").read_text(encoding="utf-8")

        self.assertIn("NeutronSparsePrepare.py", readme)
        self.assertIn("NeutronSparsePrepare.py", prepare_readme)
        self.assertNotIn("NeurtonSparsePrepare.py", readme)
        self.assertNotIn("NeurtonSparsePrepare.py", prepare_readme)

    def test_readme_highlights_mindspore_ascend_native_ops(self):
        readme = (ROOT / "README.MD").read_text(encoding="utf-8")

        self.assertIn("MindSpore", readme)
        self.assertIn("Ascend-native", readme)
        self.assertIn("compiled NPU operators", readme)
        self.assertNotIn("昇腾原生", readme)
        self.assertNotIn("编译好的 NPU 算子", readme)

    def test_preprocess_default_root_matches_repository_data_layout(self):
        source = (ROOT / "prepare" / "NeutronSparsePrepare.py").read_text(encoding="utf-8")

        self.assertIn("root_dir='../origin_data'", source)
        self.assertIn("self.root_dir.resolve().parent.parent / 'data_save'", source)

    def test_prepare_scripts_use_origin_data_layout(self):
        mtx2coo = (ROOT / "prepare" / "mtx2coo.py").read_text(encoding="utf-8")
        generate_csr = (ROOT / "prepare" / "generate_csr.py").read_text(encoding="utf-8")
        graph_reorder = (ROOT / "prepare" / "graph_reorder.sh").read_text(encoding="utf-8")
        process_mtx = (ROOT / "prepare" / "process_mtx.py").read_text(encoding="utf-8")

        self.assertIn("../origin_data/data_mtx", mtx2coo)
        self.assertIn("../origin_data/data_coo", mtx2coo)
        self.assertIn("../origin_data/data_csr", generate_csr)
        self.assertIn("../origin_data/data_reorder_csr", generate_csr)
        self.assertIn("../origin_data/data_reorder", generate_csr)
        self.assertIn("../origin_data/data_coo", graph_reorder)
        self.assertIn("../origin_data/data_reorder", graph_reorder)
        self.assertIn("../origin_data/data_mtx", process_mtx)
        self.assertIn("../origin_data/tmp", process_mtx)


if __name__ == "__main__":
    unittest.main()
