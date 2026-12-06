# Graph preprocessing

Run these commands from `prepare/` after placing the graph in `../origin_data/data_mtx/reddit.mtx`.

```bash
GRAPH=reddit
(cd sgt_cpp && python3 setup.py build_ext --inplace)
python3 generate_csr.py --dataset "$GRAPH"
python3 NeutronSparsePrepare.py --dataset "$GRAPH" --block-height 2048 --block-width 32
```

For optional node reordering, run the following before generating CSR.

```bash
make -C rabbit_order/demo reorder
python3 mtx2coo.py --dataset "$GRAPH"
bash graph_reorder.sh "$GRAPH"
```

Prepared files are written to `../data_save/<dataset>/`. See the [main README](../README.MD) for dependencies and runtime options.
