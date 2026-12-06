import mindspore as ms
from mindspore import ops


class PackedForward(ms.nn.Cell):
    """Compile the mixed operator and row restoration together for a fixed graph."""

    def __init__(self, engine):
        super().__init__()
        self.op = engine.hybrid_op
        self.inputs = engine.inputs
        self.inverse = engine.row_map
        self.gather = engine.gather
        self.pad = engine.pad
        self.width = engine.feature_dim

    @ms.jit
    def construct(self, x):
        features = ops.pad(x, (0, self.pad)) if self.pad else x
        restored = self.gather(self.op(features, *self.inputs), self.inverse, 0)
        return restored[:, :self.width] if self.pad else restored
