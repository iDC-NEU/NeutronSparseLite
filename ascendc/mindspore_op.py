"""MindSpore dispatch for the installed NeuRowSpmm ACLNN operator."""


def _packed_shape(x, group_ptr, tile_cols, tile_weights, vec_ptr, vec_cols):
    rows = -1 if min(group_ptr[0], vec_ptr[0]) < 0 else (group_ptr[0] - 1) * 16 + vec_ptr[0] - 1
    return (rows, x[1])


def make_hybrid_op():
    import mindspore as ms
    from mindspore import ops

    return ops.Custom(
        func="aclnnNeuRowSpmm",
        out_shape=_packed_shape,
        out_dtype=ms.float16,
        func_type="aot",
    )
