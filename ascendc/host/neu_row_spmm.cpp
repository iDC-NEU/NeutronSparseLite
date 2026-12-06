#include <algorithm>
#include <cstdint>
#include <limits>
#include "neu_row_spmm_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr int64_t kSide = 16;

ge::graphStatus InferShape(gert::InferShapeContext* ctx) {
    const auto* x = ctx->GetInputShape(0);
    const auto* ptr = ctx->GetInputShape(1);
    const auto* vec = ctx->GetInputShape(4);
    auto* out = ctx->GetOutputShape(0);
    if (x == nullptr || ptr == nullptr || out == nullptr || vec == nullptr ||
        x->GetDimNum() != 2 || ptr->GetDimNum() != 1 || vec->GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const auto count = ptr->GetDim(0);
    if ((count >= 0 && count < 2) || count > std::numeric_limits<int32_t>::max()) {
        return ge::GRAPH_FAILED;
    }
    const auto v = vec->GetDim(0);
    *out = *x;
    out->SetDim(0, count < 0 || v < 0 ? -1 : (count - 1) * kSide + v - 1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* ctx) {
    constexpr size_t ranks[] = {2, 1, 2, 3, 1, 1};
    for (size_t i = 0; i < 6; ++i) {
        const auto* input = ctx->GetInputShape(i);
        if (input == nullptr || input->GetStorageShape().GetDimNum() != ranks[i]) {
            return ge::GRAPH_FAILED;
        }
        for (size_t d = 0; d < ranks[i]; ++d) {
            const int64_t size = input->GetStorageShape().GetDim(d);
            if (size <= 0 || size > std::numeric_limits<int32_t>::max()) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    const auto dim = [ctx](size_t i, size_t d) {
        return ctx->GetInputShape(i)->GetStorageShape().GetDim(d);
    };
    const int64_t rows = dim(4, 0) - 1;
    const int64_t width = dim(0, 1);
    const int64_t groups = dim(1, 0) - 1;
    if (groups <= 0 || width % kSide != 0 || dim(2, 1) != kSide ||
        dim(2, 0) != dim(3, 0) || dim(3, 1) != kSide || dim(3, 2) != kSide ||
        rows <= 0 || groups * kSide + rows > std::numeric_limits<int32_t>::max()) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    const uint32_t units = std::min(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2U);
    if (units == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t work = static_cast<uint32_t>(std::max(groups, (rows + 1) / 2));
    const uint32_t coreCount = std::min(units, work);
    optiling::NeuRowSpmmTiling data;
    data.set_rows(static_cast<uint32_t>(rows));
    data.set_features(static_cast<uint32_t>(width));
    data.set_groups(static_cast<uint32_t>(groups));
    data.set_coreCount(coreCount);
    auto* raw = ctx->GetRawTilingData();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    // The generated mixed-core entry needs system workspace even without user scratch.
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    ctx->SetBlockDim(coreCount);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace ops {
class NeuRowSpmm : public OpDef {
public:
    explicit NeuRowSpmm(const char* name) : OpDef(name) {
        const char* names[] = {"x", "group_ptr", "tile_cols", "tile_weights", "vec_ptr", "vec_cols"};
        const ge::DataType types[] = {ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT32,
                                      ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT32};
        for (size_t i = 0; i < 6; ++i) {
            Input(names[i]).ParamType(REQUIRED).DataType({types[i]})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        Output("packed").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        SetInferShape(::InferShape);
        SetInferDataType(::InferType);
        AICore().SetTiling(::Tile);
        AICore().AddConfig("ascend910b");
    }
};
OP_ADD(NeuRowSpmm);
}  // namespace ops
