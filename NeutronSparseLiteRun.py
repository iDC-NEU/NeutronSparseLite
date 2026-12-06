import argparse
import time
import importlib
import sys
from pathlib import Path
import numpy as np
import mindspore as ms
from mindspore import Tensor, COOTensor, ops, context

_active_device = None


def _configure_device(device_id=0):
    """Select one logical Ascend device before creating tensors in this process."""
    global _active_device
    if device_id < 0:
        raise ValueError("device_id must be nonnegative")
    if _active_device is None:
        context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend", device_id=device_id)
        _active_device = device_id
    elif device_id != _active_device:
        raise RuntimeError("Start a new process to select another Ascend device")


def load_optional_ops_nn_backend(ops_nn_root=None):
    """
    Best-effort discovery for the bundled Ascend ops-nn source tree.

    ops-nn is primarily a C++/CANN operator source repository, not a Python
    runtime package. This probe imports lightweight helper modules when present
    and records relevant operator source folders, then the engine can fall back
    to the MindSpore implementation for actual execution.
    """
    root = Path(ops_nn_root) if ops_nn_root is not None else Path(__file__).resolve().parent / "3rdparty" / "ops-nn"
    backend = {
        "available": False,
        "root": str(root),
        "imported_modules": [],
        "op_sources": [],
        "reason": "",
    }

    if not root.exists():
        backend["reason"] = f"ops-nn root not found: {root}"
        return backend

    scripts_root = root / "scripts"
    if scripts_root.exists():
        sys.path.insert(0, str(root))
        try:
            for module_name in ("scripts.util.const_var", "scripts.util.opdesc_parser"):
                try:
                    importlib.import_module(module_name)
                    backend["imported_modules"].append(module_name)
                except Exception:
                    continue
        finally:
            try:
                sys.path.remove(str(root))
            except ValueError:
                pass

    candidate_sources = (
        "matmul/mat_mul",
        "matmul/weight_quant_batch_matmul_v2",
        "index/scatter_update",
        "index/scatter_min",
    )
    for relative_path in candidate_sources:
        if (root / relative_path).exists():
            backend["op_sources"].append(relative_path)

    backend["available"] = bool(backend["imported_modules"] or backend["op_sources"])
    if not backend["available"]:
        backend["reason"] = "no importable helper modules or relevant op sources found"
    return backend

# ==========================================
# 2. 配置类
# ==========================================
class SpMMConfig:
    """配置类：管理超参数"""
    def __init__(self, dataset_name, blk_h=8192, blk_w=32, embed_dim=256, *, device_id=0):
        if min(blk_h, blk_w, embed_dim) <= 0:
            raise ValueError("block dimensions and feature width must be positive")
        _configure_device(device_id)
        self.dataset = dataset_name
        # 数据根目录，根据你的实际路径调整
        self.data_root = f'./data_save/{dataset_name}'
        self.blk_h = blk_h
        self.blk_w = blk_w
        self.embed_dim = embed_dim
        
        if self.embed_dim % self.blk_w != 0:
            print(f"Warning: embed_dim ({embed_dim}) usually works best as multiple of blk_w ({blk_w})")

    def load_bin(self, folder, name, dtype=np.int32):
        directory = Path(self.data_root) / folder
        path = directory / f"{name}.bin"
        if not path.exists():
            path = directory / f"{name}_tensor.bin"
        return np.fromfile(path, dtype=dtype)

# ==========================================
# 3. 核心引擎类 (OOP 封装)
# ==========================================
class HybridSpMMEngine:
    """
    混合 SpMM 计算引擎
    包含基于 Cube (Dense A11) 和 Vector (Sparse A12/A2) 的混合计算逻辑
    """
    def __init__(self, config: SpMMConfig):
        self.cfg = config
        self.ops_nn_backend = load_optional_ops_nn_backend()
        if self.ops_nn_backend["available"]:
            print(
                "--> Optional ops-nn backend detected: "
                f"modules={self.ops_nn_backend['imported_modules']}, "
                f"sources={self.ops_nn_backend['op_sources']}"
            )
        else:
            print(f"--> Optional ops-nn backend unavailable, fallback to MindSpore ops: {self.ops_nn_backend['reason']}")

        self.ops_scatter = ops.TensorScatterAdd()
        
        # 1. 加载数据
        print(f"--> Loading dataset: {config.dataset}...")
        self._load_data()
        
        # 2. 预处理 A11 (Dense Part) - 用于 Cube 核心计算
        print("--> Preprocessing A11 (Dense Part)...")
        self.a11_mats, self.a11_edges = self._prepare_a11()
        
        # 3. 预处理 A12/A2 (Sparse Part) - 转换为 COO 格式以便 Vector 核心计算
        print("--> Preprocessing A12/A2 (Sparse Part)...")
        self.a12_coo = self._csr_to_coo(self.raw_a12['ptr'], self.raw_a12['idx'])
        self.a2_coo = self._csr_to_coo(self.raw_a2['ptr'], self.raw_a2['idx'])
        
        # 4. 将 shape 调整为 (-1, 1) 以适配 TensorScatterAdd 的索引要求
        self.map_a11_row = self.raw_a11['orig_row'].reshape(-1, 1)
        self.map_a12_row = self.raw_a12['orig_row'].reshape(-1, 1)
        
        # 5. 计算动态 batch size (用于 AIVector 分块处理)
        self.batch_size = self._calc_dynamic_batch_size(self.a11_num_nodes, config.embed_dim)
        
        # 6. 清理原始不再需要的 numpy/tensor 数据以释放内存
        self._cleanup_raw_data()
        print("--> Initialization Complete.")

    def _load_data(self):
        """加载二进制文件到内存 (Private Helper)"""
        load_bin = self.cfg.load_bin

        # 加载 A11 数据
        self.raw_a11 = {
            'ptr': Tensor(load_bin('A11', 'A11_nodePointer'), ms.int32),
            'idx': Tensor(load_bin('A11', 'A11_edgeList'), ms.int32),
            'orig_row': Tensor(load_bin('A11', 'A11_origin_row_index'), ms.int32)
        }
        self.a11_num_nodes = self.raw_a11['ptr'].shape[0] - 1
        if self.a11_num_nodes:
            for key, name in [('part', 'block_partition'), ('col_map', 'edge_to_column'),
                              ('row_map', 'edge_to_row')]:
                self.raw_a11[key] = Tensor(load_bin('A11', f'A11_{name}'), ms.int32)

        # 加载 A12 数据
        self.raw_a12 = {
            'ptr': load_bin('A12', 'A12_nodePointer'),
            'idx': load_bin('A12', 'A12_edgeList'),
            'orig_row': Tensor(load_bin('A12', 'A12_origin_row_index'), ms.int32)
        }
        self.a12_nodes = len(self.raw_a12['ptr']) - 1

        # 加载 A2 数据
        self.raw_a2 = {
            'ptr': load_bin('A2', 'A2_nodePointer'),
            'idx': load_bin('A2', 'A2_edgeList'),
        }
        self.a2_nodes = len(self.raw_a2['ptr']) - 1
        
        # 全局节点数 (用于生成随机输入)
        global_ptr = load_bin('origin', 'A_nodePointer', dtype=np.int32)
        self.num_global_nodes = len(global_ptr) - 1

    def _prepare_a11(self):
        """构建 A11 的稠密块列表和边索引"""
        if not self.a11_num_nodes:
            self.max_tc_blocks = 0
            return [], []
        sparse_mats = []
        edge_arrays = []
        
        ptr = self.raw_a11['ptr'].asnumpy()
        part = self.raw_a11['part']
        row_map = self.raw_a11['row_map']
        col_map = self.raw_a11['col_map']
        idx = self.raw_a11['idx']
        
        blk_h = self.cfg.blk_h
        blk_w = self.cfg.blk_w
        num_wins = part.shape[0]

        for win_id in range(num_wins):
            # 1. 构建 Dense Matrix Block
            num_tc = int(part[win_id].asnumpy().item())
            start = int(ptr[win_id * blk_h])
            end = int(ptr[min((win_id + 1) * blk_h, self.a11_num_nodes)])
            
            # 转换为局部坐标
            r_idx = row_map[start:end] - (win_id * blk_h)
            c_idx = col_map[start:end]
            
            indices = ops.stack((r_idx, c_idx), axis=1)
            values = ops.ones((end - start,), ms.float16)
            shape = (blk_h, blk_w * num_tc)
            
            # 转为 Dense 用于 Matmul (Cube Unit)
            dense_block = COOTensor(indices, values, shape).to_dense()
            sparse_mats.append(dense_block)
            
            # 2. 构建 Edge Array (Sorted & Unique)
            raw_edges = idx[start:end]
            if raw_edges.shape[0] > 0:
                unique_edges = ops.unique(raw_edges)[0]
                sorted_edges = ops.sort(unique_edges)[0]
                edge_arrays.append(sorted_edges)
            else:
                edge_arrays.append(Tensor([], ms.int32))
                
        self.max_tc_blocks = int(part.max().asnumpy().item())
        return sparse_mats, edge_arrays

    @staticmethod
    def _csr_to_coo(ptr, idx):
        """CSR 转 COO (Vectorized numpy ops)"""
        repeat_counts = np.diff(ptr).astype(np.int32)
        dst_idx = np.repeat(np.arange(len(ptr) - 1, dtype=np.int32), repeat_counts)
        src_idx = np.array(idx, dtype=np.int32)
        return Tensor(src_idx, ms.int32), Tensor(dst_idx, ms.int32)

    def _cleanup_raw_data(self):
        """释放不再需要的原始数据"""
        del self.raw_a12
        del self.raw_a2

    def _calc_dynamic_batch_size(self, num_nodes, dim):
        """根据矩阵规模和维度动态计算 Batch Size"""
        tc_blk_size = 2 * num_nodes / (1024**3)
        base = 1024 * 1024
        if tc_blk_size < 4:
            factors = (32, 16, 8)
        elif tc_blk_size < 8:
            factors = (16, 8, 4)
        elif tc_blk_size < 12:
            factors = (8, 4, 2)
        else:
            factors = (4, 2, 1)
            
        if dim <= 128: return factors[0] * base
        elif dim <= 256: return factors[1] * base
        return factors[2] * base

    def compute_dense_part(self, x):
        """AICore (Cube) 计算部分 (A11)"""
        res = ops.zeros((self.a11_num_nodes, self.cfg.embed_dim), ms.float16)
        
        # 预分配最大的 Tile 缓存
        max_tile_w = self.cfg.blk_w * self.max_tc_blocks
        tile_buffer = ops.zeros((max_tile_w, self.cfg.embed_dim), ms.float16)
        
        blk_h = self.cfg.blk_h
        
        for win_id, mat in enumerate(self.a11_mats):
            edge_arr = self.a11_edges[win_id]
            if edge_arr.shape[0] == 0: continue

            # Gather input features
            feat_subset = x[edge_arr]
            tile_buffer[:feat_subset.shape[0]] = feat_subset
            
            # Matmul (Sparse Block x Dense Tile)
            curr_width = mat.shape[1]
            valid_tile = tile_buffer[:curr_width]
            temp_res = ops.matmul(mat, valid_tile)
            
            # Assign back to result
            r_start = win_id * blk_h
            r_end = min((win_id + 1) * blk_h, self.a11_num_nodes)
            h_len = r_end - r_start
            res[r_start:r_end] = temp_res[:h_len]
            
        return res

    def compute_sparse_part(self, x, src_idx, dst_idx, n_nodes):
        """AIVector (Vector) 计算部分 (Generic Scatter Add) - 支持 Batch"""
        out = ops.zeros((n_nodes, x.shape[1]), x.dtype)
        total_edges = src_idx.shape[0]
        
        for start in range(0, total_edges, self.batch_size):
            end = min(start + self.batch_size, total_edges)
            
            b_src = src_idx[start:end]
            b_dst = dst_idx[start:end].reshape(-1, 1)
            b_feat = x[b_src]
            
            out = self.ops_scatter(out, b_dst, b_feat)
            
        return out

    def reindex_merge(self, c11, c12, c2):
        """合并 A11, A12, A2 的结果"""
        # 使用预先提取并 reshape 好的索引
        if self.a11_num_nodes:
            c2 = self.ops_scatter(c2, self.map_a11_row, c11)
        if self.a12_nodes:
            c2 = self.ops_scatter(c2, self.map_a12_row, c12)
        return c2

    def forward(self, x):
        """前向计算主流程"""
        # 1. 计算 A11 (AIC Dense)
        c11 = self.compute_dense_part(x) if self.a11_num_nodes else None
        # 2. 计算 A12 (AIV Sparse)
        c12 = None
        if self.a12_nodes:
            c12 = self.compute_sparse_part(x, self.a12_coo[0], self.a12_coo[1], self.a12_nodes)
        # 3. 计算 A2 (AIV Sparse)
        c2 = self.compute_sparse_part(x, self.a2_coo[0], self.a2_coo[1], self.a2_nodes)   
        # 4. 合并结果
        result = self.reindex_merge(c11, c12, c2)
        return result

# ==========================================
# 4. Custom operator and benchmark
# ==========================================
class AscendCSpMMEngine:
    """Persistent graph tensors for NEU's unit-edge, FP16 operator."""

    def __init__(self, config, strategy="auto", direct=False):
        from ascendc.mindspore_op import make_hybrid_op
        from neu_tile_plan import build_tile_plan

        read = config.load_bin
        plan = build_tile_plan(
            read('A11', 'A11_nodePointer'), read('A11', 'A11_edgeList'),
            read('A11', 'A11_origin_row_index'), read('A12', 'A12_nodePointer'),
            read('A12', 'A12_edgeList'), read('A12', 'A12_origin_row_index'),
            read('A2', 'A2_nodePointer'), read('A2', 'A2_edgeList'),
            strategy=strategy, specialize=direct and config.embed_dim == 256,
        )
        self.num_global_nodes = len(plan.inverse)
        self.feature_dim = config.embed_dim
        if self.feature_dim < 1:
            raise ValueError("feature width must be positive")
        self.pad = (-self.feature_dim) % 16
        self.row_map = Tensor(plan.inverse, ms.int32)
        self.gather = ops.Gather()
        self.inputs = tuple(Tensor(array) for array in (
            plan.group_ptr, plan.tile_cols, plan.tile_weights, plan.vec_ptr, plan.vec_cols,
        ))
        self.hybrid_op = make_hybrid_op()
        self._compiled = None
        self.direct = None
        if direct and self.num_global_nodes:
            from ascendc.direct import MindSporeDirect
            self.direct = MindSporeDirect(plan, self.feature_dim + self.pad)
        print(f"NEU plan {strategy}: cube_nnz={plan.cube_nnz}, vector_nnz={plan.vector_nnz}, "
              f"tiles={int(plan.group_ptr[-1])}")

    def forward(self, x):
        if x.dtype != ms.float16 or tuple(x.shape) != (self.num_global_nodes, self.feature_dim):
            raise ValueError(f"expected FP16 x of shape ({self.num_global_nodes}, {self.feature_dim})")
        if not self.num_global_nodes:
            return x
        features = ops.pad(x, (0, self.pad)) if self.pad else x
        if self.direct is not None:
            if features.device != self.direct.inverse.device:
                features = features.move_to("Ascend", blocking=True)
            result = self.direct.forward(features if features.is_contiguous() else features.contiguous())
            return result[:, :self.feature_dim] if self.pad else result
        packed = self.hybrid_op(features, *self.inputs)
        result = self.gather(packed, self.row_map, 0)
        return result[:, :self.feature_dim] if self.pad else result

    def compiled_forward(self, x):
        if x.dtype != ms.float16 or tuple(x.shape) != (self.num_global_nodes, self.feature_dim):
            raise ValueError(f"expected FP16 x of shape ({self.num_global_nodes}, {self.feature_dim})")
        if not self.num_global_nodes:
            return x
        if self._compiled is None:
            from ascendc.compiled import PackedForward
            self._compiled = PackedForward(self)
        return self._compiled(x)


def _make_engine(cfg, backend):
    if backend == "mindspore":
        return HybridSpMMEngine(cfg)
    if backend in ("ascendc", "direct"):
        return AscendCSpMMEngine(cfg, direct=backend == "direct")
    raise ValueError("backend must be mindspore, ascendc or direct")


def create_spmm(dataset="reddit", *, backend="mindspore", feature_dim=256,
                data_root=None, device_id=0, block_height=2048, block_width=32):
    """Load one prepared graph. Reuse engine.forward(x) for FP16 [N, feature_dim] inputs."""
    cfg = SpMMConfig(dataset, block_height, block_width, feature_dim, device_id=device_id)
    if data_root is not None:
        cfg.data_root = data_root
    return _make_engine(cfg, backend)


def run_benchmark(cfg, backend, repeats, warmup, rtol, atol):
    candidate_name = {"compare": "ascendc", "compare-direct": "direct"}.get(backend)
    selected = ("mindspore", candidate_name) if candidate_name else (backend,)
    engines = {}
    for name in selected:
        start = time.perf_counter()
        engines[name] = _make_engine(cfg, name)
        ms.runtime.synchronize()
        print(f"{name} setup: {time.perf_counter() - start:.3f} s")

    n = next(iter(engines.values())).num_global_nodes
    rng = np.random.default_rng(42)
    x = Tensor(rng.random((n, cfg.embed_dim), dtype=np.float32), ms.float16)
    if 'direct' in engines:
        x = x.move_to('Ascend', blocking=True)
    if candidate_name:
        reference = engines['mindspore'].forward(x).asnumpy()
        candidate = engines[candidate_name].forward(x).asnumpy()
        if reference.shape != candidate.shape:
            raise ValueError(f"output shape mismatch: {reference.shape} vs {candidate.shape}")
        max_error = 0.0
        for start in range(0, n, 4096):
            a = reference[start:start + 4096].astype(np.float32)
            b = candidate[start:start + 4096].astype(np.float32)
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError(f"nonfinite output in rows {start}:{start + len(a)}")
            np.testing.assert_allclose(b, a, rtol=rtol, atol=atol)
            max_error = max(max_error, float(np.abs(a - b).max()))
        print(f"full output comparison passed: max_abs={max_error:.6g}, rtol={rtol}, atol={atol}")
        del reference, candidate

    timings = {name: [] for name in engines}
    names = list(engines)
    for i in range(warmup + repeats):
        for name in (names if i % 2 == 0 else reversed(names)):
            ms.runtime.synchronize()
            start = time.perf_counter()
            output = engines[name].forward(x)
            ms.runtime.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            del output
            if i >= warmup:
                timings[name].append(elapsed)
    for name, times in timings.items():
        print(f"{name} forward: mean={np.mean(times):.3f} ms, median={np.median(times):.3f} ms "
              f"({len(times)} runs, {warmup} warmups)")
    if candidate_name:
        speedup = np.median(timings['mindspore']) / np.median(timings[candidate_name])
        print(f"median forward speedup (MindSpore / {candidate_name}): {speedup:.3f}x")


def main():
    parser = argparse.ArgumentParser(description='NEU graph SpMM on Ascend')
    parser.add_argument('--backend', choices=('mindspore', 'ascendc', 'direct', 'compare', 'compare-direct'),
                        default='mindspore', help='compare checks ascendc, compare-direct checks direct against MindSpore')
    parser.add_argument('--device-id', type=int, default=0, help='logical Ascend device ID (default 0)')
    parser.add_argument('--dataset', default='reddit')
    parser.add_argument('--data-root', help='prepared dataset directory containing A11, A12 and A2')
    parser.add_argument('--feature-dim', type=int, default=256)
    parser.add_argument('--block-height', type=int, default=2048, help='upstream SGT window height')
    parser.add_argument('--block-width', type=int, default=32, help='upstream SGT column block width')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=15)
    parser.add_argument('--rtol', type=float, default=0.02)
    parser.add_argument('--atol', type=float, default=0.02)
    args = parser.parse_args()
    if args.device_id < 0:
        parser.error("device ID must be nonnegative")
    if min(args.feature_dim, args.block_height, args.block_width, args.repeat) <= 0 or args.warmup < 0:
        parser.error('dimensions and repeat must be positive, and warmup nonnegative')
    if not all(np.isfinite(t) and t >= 0 for t in (args.rtol, args.atol)):
        parser.error('rtol and atol must be finite and nonnegative')
    cfg = SpMMConfig(args.dataset, args.block_height, args.block_width, args.feature_dim, device_id=args.device_id)
    if args.data_root:
        cfg.data_root = args.data_root
    run_benchmark(cfg, args.backend, args.repeat, args.warmup, args.rtol, args.atol)


if __name__ == '__main__':
    main()
