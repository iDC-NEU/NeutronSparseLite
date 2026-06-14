# Preprocess Paths And Docs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the documented preprocessing flow match the repository layout and script names.

**Architecture:** Add a lightweight repository contract test that avoids importing MindSpore, Torch, or the compiled extension. Rename the misspelled preprocessing script, update preprocessing tools to use `origin_data`, and update README commands to match actual files.

**Tech Stack:** Python standard library `unittest`, Markdown docs.

---

### Task 1: Repository Contract Test

**Files:**
- Create: `tests/test_repository_contracts.py`
- Modify: `README.MD`
- Modify: `prepare/README.MD`
- Modify: `prepare/generate_csr.py`
- Modify: `prepare/graph_reorder.sh`
- Modify: `prepare/mtx2coo.py`
- Modify: `prepare/process_mtx.py`
- Rename: `prepare/NeurtonSparsePrepare.py` to `prepare/NeutronSparsePrepare.py`

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_repository_contracts -v`
Expected: FAIL because `prepare/NeutronSparsePrepare.py` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

Rename the script:

```bash
mv prepare/NeurtonSparsePrepare.py prepare/NeutronSparsePrepare.py
```

Update `PreprocessConfig.__init__` in `prepare/NeutronSparsePrepare.py`:

```python
def __init__(self, dataset_name, root_dir='../origin_data', block_h=2048, block_w=32):
```

Update the save path:

```python
self.dir_save = self.root_dir.resolve().parent.parent / 'data_save' / dataset_name
```

Update README commands so both docs refer to `python NeutronSparsePrepare.py`.

Update `prepare/mtx2coo.py`, `prepare/generate_csr.py`, `prepare/process_mtx.py`, and `prepare/graph_reorder.sh` so they read and write under `../origin_data/...`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_repository_contracts -v`
Expected: PASS.

- [ ] **Step 5: Run syntax checks**

Run: `python -m py_compile prepare/NeutronSparsePrepare.py prepare/generate_csr.py prepare/mtx2coo.py prepare/process_mtx.py NeutronSparseLiteRun.py baseline/mindgl_spmm.py tests/test_repository_contracts.py`
Expected: exit 0.
