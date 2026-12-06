#pragma once

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(NeuRowSpmmTiling)
    TILING_DATA_FIELD_DEF(uint32_t, rows);
    TILING_DATA_FIELD_DEF(uint32_t, features);
    TILING_DATA_FIELD_DEF(uint32_t, groups);
    TILING_DATA_FIELD_DEF(uint32_t, coreCount);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(NeuRowSpmm, NeuRowSpmmTiling);
}  // namespace optiling
