#include "kernel_operator.h"
// The CANN mixed-core entry wrapper calls matmul::clearWorkspace before dispatch.
#include "lib/matmul_intf.h"

namespace {
using namespace AscendC;

constexpr uint32_t side = 16;
constexpr uint32_t featureChunk = 256;

constexpr uint32_t edgesPerBatch = 32;

// Derive the GM element type from the destination tensor.
template <typename T>
__aicore__ inline void BindGlobal(GlobalTensor<T>& tensor, GM_ADDR address)
{
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
}

// Cube groups and Vector rows both index a contiguous range of columns.
__aicore__ inline void BindRowIndex(GlobalTensor<int32_t>& offsets, GlobalTensor<int32_t>& columns,
                                   GM_ADDR rowOffsets, GM_ADDR columnIds)
{
    BindGlobal(offsets, rowOffsets);
    BindGlobal(columns, columnIds);
}

__aicore__ inline uint32_t ChunkLength(uint32_t remaining, uint32_t limit)
{
    return remaining < limit ? remaining : limit;
}

// One Cube owns 16 packed output rows. Within that group it accumulates
// every source tile in L0C before writing any part of the result to GM.
class PackedCube {
public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR input, GM_ADDR groupPtr,
        GM_ADDR tileCols, GM_ADDR tileWeights, GM_ADDR output, uint32_t width)
    {
        features = width;
        BindGlobal(x, input);
        BindRowIndex(offsets, columns, groupPtr, tileCols);
        BindGlobal(weights, tileWeights);
        BindGlobal(result, output);
        pipe.InitBuffer(leftL1, 2, side * side * sizeof(half));
        pipe.InitBuffer(rightL1, 2, side * featureChunk * sizeof(half));
        pipe.InitBuffer(leftL0, 1, side * side * sizeof(half));
        pipe.InitBuffer(rightL0, 1, side * featureChunk * sizeof(half));
        pipe.InitBuffer(outputL0, 1, side * featureChunk * sizeof(float));
    }

    __aicore__ inline void Run(uint32_t groups, uint32_t cores)
    {
        for (uint32_t group = GetBlockIdx(); group < groups; group += cores) {
            const uint32_t begin = offsets.GetValue(group);
            const uint32_t end = offsets.GetValue(group + 1);
            for (uint32_t col = 0; col < features;) {
                const uint32_t width = ChunkLength(features - col, featureChunk);
                auto sum = outputL0.AllocTensor<float>();
                if (begin == end) {
                    ClearResult(sum, width);
                } else {
                    FetchTile(begin, col, width);
                    for (uint32_t tile = begin; tile < end; ++tile) {
                        if (tile + 1 < end) {
                            FetchTile(tile + 1, col, width);
                        }
                        LoadOperands(width);
                        Multiply(sum, width, tile == begin);
                    }
                }
                outputL0.EnQue(sum);
                WriteGroup(group, col, width);
                col += width;
            }
        }
    }

private:
    __aicore__ inline void FetchTile(uint32_t tile, uint32_t col, uint32_t width)
    {
        auto left = leftL1.AllocTensor<half>();
        auto right = rightL1.AllocTensor<half>();
        const uint64_t tileStart = static_cast<uint64_t>(tile) * side;
        // A single 16x16 fractal is already in row-major order in GM.
        DataCopy(left, weights[tileStart * side], side * side);
        // Place each selected input row directly in B1's NZ layout.
        // One DataBlock holds 16 halfs. Consecutive feature blocks for
        // this source row are separated by 15 other source rows in L1.
        DataCopyParams rowCopy{};
        rowCopy.blockCount = width / side;
        rowCopy.blockLen = 1;
        rowCopy.dstStride = side - 1;
        for (uint32_t k = 0; k < side; ++k) {
            const uint64_t source = columns.GetValue(tileStart + k);
            DataCopy(right[k * side], x[source * features + col], rowCopy);
        }
        leftL1.EnQue(left);
        rightL1.EnQue(right);
    }

    __aicore__ inline void LoadOperands(uint32_t width)
    {
        auto a1 = leftL1.DeQue<half>();
        auto b1 = rightL1.DeQue<half>();
        auto a2 = leftL0.AllocTensor<half>();
        auto b2 = rightL0.AllocTensor<half>();
        LoadData2DParams load{};
        load.srcStride = 1;
        load.repeatTimes = 1;
        LoadData(a2, a1, load);
        load.repeatTimes = width / side;
        load.ifTranspose = true;
        LoadData(b2, b1, load);
        leftL0.EnQue(a2);
        rightL0.EnQue(b2);
        leftL1.FreeTensor(a1);
        rightL1.FreeTensor(b1);
    }

    __aicore__ inline void ClearResult(LocalTensor<float>& sum, uint32_t width)
    {
        // An empty group owns real output storage, even when all A11 rows
        // are absent. Initialize the operands without touching input GM.
        auto a2 = leftL0.AllocTensor<half>();
        auto b2 = rightL0.AllocTensor<half>();
        InitConstValue(a2, {1, 1, 0, static_cast<half>(0)});
        InitConstValue(b2, {1, static_cast<uint16_t>(width / side), 0, static_cast<half>(0)});
        leftL0.EnQue(a2);
        rightL0.EnQue(b2);
        Multiply(sum, width, true);
    }

    __aicore__ inline void Multiply(LocalTensor<float>& sum, uint32_t width, bool first)
    {
        auto a2 = leftL0.DeQue<half>();
        auto b2 = rightL0.DeQue<half>();
        MmadParams mm{};
        mm.m = side;
        mm.k = side;
        mm.n = width;
        mm.cmatrixInitVal = first;
        Mmad(sum, a2, b2, mm);
        leftL0.FreeTensor(a2);
        rightL0.FreeTensor(b2);
    }

    __aicore__ inline void WriteGroup(uint32_t group, uint32_t col, uint32_t width)
    {
        auto sum = outputL0.DeQue<float>();
        FixpipeParamsV220 store{};
        store.nSize = width;
        store.mSize = side;
        store.srcStride = side;
        store.dstStride = features;
        store.ndNum = 1;
        store.quantPre = QuantMode_t::F322F16;
        Fixpipe(result[static_cast<uint64_t>(group) * side * features + col], sum, store);
        outputL0.FreeTensor(sum);
    }

    uint32_t features;
    GlobalTensor<half> x, weights, result;
    GlobalTensor<int32_t> offsets, columns;
    TQue<TPosition::A1, 2> leftL1;
    TQue<TPosition::B1, 2> rightL1;
    TQue<TPosition::A2, 1> leftL0;
    TQue<TPosition::B2, 1> rightL0;
    TQue<TPosition::CO1, 1> outputL0;
};

// Vector rows occupy the suffix of the output. Each row has exactly one writer.
class PackedVector {
public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR input, GM_ADDR rowPtr,
        GM_ADDR neighbors, GM_ADDR output, uint32_t width)
    {
        features = width;
        BindRowIndex(offsets, columns, rowPtr, neighbors);
        BindGlobal(x, input);
        BindGlobal(result, output);
        pipe.InitBuffer(inputRows, 2, 16 * featureChunk * sizeof(half));
        pipe.InitBuffer(expandedRows, 16 * featureChunk * sizeof(float));
        pipe.InitBuffer(sumBuffer, featureChunk * sizeof(float));
        pipe.InitBuffer(outputRow, 2, featureChunk * sizeof(half));
    }

    __aicore__ inline void Run(uint32_t rows, uint32_t cores)
    {
        for (uint32_t row = GetBlockIdx(); row < rows; row += cores) {
            const uint32_t begin = offsets.GetValue(row);
            const uint32_t end = offsets.GetValue(row + 1);
            for (uint32_t col = 0; col < features;) {
                const uint32_t width = ChunkLength(features - col, featureChunk);
                auto sum = sumBuffer.Get<float>();
                const bool singleBatch = begin < end && end - begin <= 16;
                if (!singleBatch) {
                    Duplicate(sum, 0.0f, width);
                }
                if (begin < end) {
                    Gather(begin, ChunkLength(end - begin, 16), col, width);
                }
                for (uint32_t edge = begin; edge < end;) {
                    const uint32_t count = ChunkLength(end - edge, 16);
                    const uint32_t next = edge + count;
                    if (next < end) {
                        Gather(next, ChunkLength(end - next, 16), col, width);
                    }
                    ReduceBatch(count, width);
                    if (!singleBatch) {
                        PipeBarrier<PIPE_V>();
                        Add(sum, sum, expandedRows.Get<float>(), width);
                    }
                    edge = next;
                }
                auto out = outputRow.AllocTensor<half>();
                PipeBarrier<PIPE_V>();
                // Short rows already have their complete sum at the head of the batch.
                if (singleBatch) {
                    Cast(out, expandedRows.Get<float>(), RoundMode::CAST_RINT, width);
                } else {
                    Cast(out, sum, RoundMode::CAST_RINT, width);
                }
                outputRow.EnQue(out);
                out = outputRow.DeQue<half>();
                DataCopy(result[static_cast<uint64_t>(row) * features + col], out, width);
                outputRow.FreeTensor(out);
                col += width;
            }
        }
    }

private:
    __aicore__ inline void Gather(uint32_t start, uint32_t count, uint32_t col, uint32_t width)
    {
        auto batch = inputRows.AllocTensor<half>();
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t src = columns.GetValue(start + i);
            DataCopy(batch[i * width], x[src * features + col], width);
        }
        inputRows.EnQue(batch);
    }

    __aicore__ inline void ReduceBatch(uint32_t count, uint32_t width)
    {
        auto batch = inputRows.DeQue<half>();
        auto expanded = expandedRows.Get<float>();
        PipeBarrier<PIPE_V>();
        Cast(expanded, batch, RoundMode::CAST_NONE, count * width);
        inputRows.FreeTensor(batch);
        // Fold the upper half into the lower half with one contiguous Add.
        // For odd counts the unpaired middle row survives until the next level.
        while (count > 1) {
            const uint32_t pairs = count / 2;
            const uint32_t keep = count - pairs;
            PipeBarrier<PIPE_V>();
            Add(expanded, expanded, expanded[keep * width], pairs * width);
            count = keep;
        }
    }

    uint32_t features;
    GlobalTensor<half> x, result;
    GlobalTensor<int32_t> offsets, columns;
    TQue<TPosition::VECIN, 2> inputRows;
    TBuf<TPosition::VECCALC> expandedRows, sumBuffer;
    TQue<TPosition::VECOUT, 2> outputRow;
};

// Direct-output specialization for 256 features.
// One Cube owns 16 packed output rows. Within that group it accumulates
// every source tile in L0C before writing any part of the result to GM.
class CubeGroups {
    static constexpr uint32_t depth=8;
public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR input, GM_ADDR groupPtr,
        GM_ADDR tileCols, GM_ADDR tileWeights, GM_ADDR output, uint32_t width, GM_ADDR map)
    {
        features = width;
        BindGlobal(x, input);
        BindRowIndex(offsets, columns, groupPtr, tileCols);
        BindGlobal(targets, map);
        mapped=targets.GetValue(0)<0;
        BindGlobal(weights, tileWeights);
        BindGlobal(result, output);
        pipe.InitBuffer(leftL1, 2, depth * side * side * sizeof(half));
        pipe.InitBuffer(rightL1, 2, depth * side * featureChunk * sizeof(half));
        pipe.InitBuffer(leftL0, 2, side * side * sizeof(half));
        pipe.InitBuffer(rightL0, 2, side * featureChunk * sizeof(half));
        pipe.InitBuffer(outputL0, 1, side * featureChunk * sizeof(float));
    }

    __aicore__ inline void Run(uint32_t groups, uint32_t cores)
    {
        const uint32_t lane = GetBlockIdx();
        const uint32_t lo = (static_cast<uint64_t>(groups) * lane) / cores;
        const uint32_t hi = (static_cast<uint64_t>(groups) * (lane + 1)) / cores;
        if(features==featureChunk && lo<hi) {
            StreamGroups(lo,hi);
            return;
        }
        for (uint32_t group = lo; group < hi; ++group) {
            const uint32_t begin = offsets.GetValue(group);
            const uint32_t end = offsets.GetValue(group + 1);
            for (uint32_t col = 0; col < features;) {
                const uint32_t width = ChunkLength(features - col, featureChunk);
                auto sum = outputL0.AllocTensor<float>();
                if (begin == end) {
                    ClearResult(sum, width);
                } else {
                    Prefetch(begin,ChunkLength(end-begin,depth),col,width);
                    for(uint32_t base=begin;base<end;base+=depth) {
                        const uint32_t next=base+depth;
                        if(next<end) Prefetch(next,ChunkLength(end-next,depth),col,width);
                        auto aa=leftL1.DeQue<half>();
                        auto bb=rightL1.DeQue<half>();
                        for(uint32_t i=0;i<ChunkLength(end-base,depth);++i) {
                            LoadOperands(aa[i*side*side],bb[i*side*width],width);
                            Multiply(sum,width,base+i==begin);
                        }
                        leftL1.FreeTensor(aa);
                        rightL1.FreeTensor(bb);
                    }
                }
                outputL0.EnQue(sum);
                WriteGroup(group, col, width);
                col += width;
            }
        }
    }

private:
    // Prefetch flat runs of tiles even when the next tile starts a new
    // output group. Only the accumulator follows row-group boundaries.
    __aicore__ inline void StreamGroups(uint32_t lo,uint32_t hi) {
        const uint32_t stop=offsets.GetValue(hi);
        uint32_t cursor=offsets.GetValue(lo);
        uint32_t used=0,available=0;
        LocalTensor<half> a,b;
        if(cursor<stop) Prefetch(cursor,ChunkLength(stop-cursor,depth),0,featureChunk);
        for(uint32_t g=lo;g<hi;++g) {
            const uint32_t end=offsets.GetValue(g+1);
            auto sum=outputL0.AllocTensor<float>();
            bool first=true;
            if(cursor==end) ClearResult(sum,featureChunk);
            while(cursor<end) {
                if(!available) {
                    available=ChunkLength(stop-cursor,depth);
                    used=0;
                    uint32_t next=cursor+available;
                    if(next<stop) Prefetch(next,ChunkLength(stop-next,depth),0,featureChunk);
                    a=leftL1.DeQue<half>();
                    b=rightL1.DeQue<half>();
                }
                LoadOperands(a[used*side*side],b[used*side*featureChunk],featureChunk);
                Multiply(sum,featureChunk,first);
                first=false;
                ++cursor;
                ++used;
                if(--available==0) {
                    leftL1.FreeTensor(a);
                    rightL1.FreeTensor(b);
                }
            }
            outputL0.EnQue(sum);
            WriteGroup(g,0,featureChunk);
        }
    }
    __aicore__ inline void Prefetch(uint32_t tile,uint32_t count,uint32_t col,uint32_t width) {
        auto a=leftL1.AllocTensor<half>();
        auto b=rightL1.AllocTensor<half>();
        DataCopy(a,weights[static_cast<uint64_t>(tile)*side*side],count*side*side);
        DataCopyParams scatter{static_cast<uint16_t>(width/side),1,0,side-1};
        for(uint32_t i=0;i<count;++i) {
            const uint32_t start=(tile+i)*side;
            auto dst=b[i*side*width];
            for(uint32_t j=0;j<side;j+=4) {
                const uint64_t s0=columns.GetValue(start+j);
                const uint64_t s1=columns.GetValue(start+j+1);
                const uint64_t s2=columns.GetValue(start+j+2);
                const uint64_t s3=columns.GetValue(start+j+3);
                DataCopy(dst[j*side],x[s0*features+col],scatter);
                DataCopy(dst[(j+1)*side],x[s1*features+col],scatter);
                DataCopy(dst[(j+2)*side],x[s2*features+col],scatter);
                DataCopy(dst[(j+3)*side],x[s3*features+col],scatter);
            }
        }
        leftL1.EnQue(a);
        rightL1.EnQue(b);
    }

    __aicore__ inline void LoadOperands(LocalTensor<half> a1,LocalTensor<half> b1,uint32_t width) {
        auto a2 = leftL0.AllocTensor<half>();
        auto b2 = rightL0.AllocTensor<half>();
        LoadData2DParams load{};
        load.srcStride = 1;
        load.repeatTimes = 1;
        LoadData(a2, a1, load);
        LoadData2dTransposeParams tr{};
        tr.srcStride=1;
        tr.repeatTimes=width/side;
        LoadDataWithTranspose(b2,b1,tr);
        leftL0.EnQue(a2);
        rightL0.EnQue(b2);

    }

    __aicore__ inline void ClearResult(LocalTensor<float>& sum, uint32_t width)
    {
        // An empty group owns real output storage, even when all A11 rows
        // are absent. Initialize the operands without touching input GM.
        auto a2 = leftL0.AllocTensor<half>();
        auto b2 = rightL0.AllocTensor<half>();
        InitConstValue(a2, {1, 1, 0, static_cast<half>(0)});
        InitConstValue(b2, {1, static_cast<uint16_t>(width / side), 0, static_cast<half>(0)});
        leftL0.EnQue(a2);
        rightL0.EnQue(b2);
        Multiply(sum, width, true);
    }

    __aicore__ inline void Multiply(LocalTensor<float>& sum, uint32_t width, bool first)
    {
        auto a2 = leftL0.DeQue<half>();
        auto b2 = rightL0.DeQue<half>();
        MmadParams mm{};
        mm.m = side;
        mm.k = side;
        mm.n = width;
        mm.cmatrixInitVal = first;
        Mmad(sum, a2, b2, mm);
        leftL0.FreeTensor(a2);
        rightL0.FreeTensor(b2);
    }

    __aicore__ inline void WriteGroup(uint32_t group, uint32_t col, uint32_t width)
    {
        auto sum = outputL0.DeQue<float>();
        FixpipeParamsV220 store{};
        store.nSize = width;
        store.mSize = side;
        store.srcStride = side;
        store.dstStride = features;
        store.ndNum = 1;
        store.quantPre = QuantMode_t::F322F16;
        if(mapped) {
            store.mSize=1;
            for(uint32_t i=0;i<side;++i) {
                int32_t code=targets.GetValue(1+group*side+i);
                auto src=sum[i*side];
                if(code>=0) {
                    Fixpipe(result[static_cast<uint64_t>(code)*features+col],src,store);
                } else {
                    uint32_t pos=-code;
                    uint32_t n=targets.GetValue(pos);
                    for(uint32_t j=1;j<=n;++j) {
                        uint64_t row=targets.GetValue(pos+j);
                        Fixpipe(result[row*features+col],src,store);
                    }
                }
            }
        } else {
            Fixpipe(result[static_cast<uint64_t>(group)*side*features+col],sum,store);
        }
        // No following Mmad may reuse L0C until the final Fixpipe read retires.
        SetFlag<HardEvent::FIX_M>(6);
        WaitFlag<HardEvent::FIX_M>(6);
        outputL0.FreeTensor(sum);
    }

    uint32_t features;
    GlobalTensor<int32_t> targets;
    bool mapped;
    GlobalTensor<half> x, weights, result;
    GlobalTensor<int32_t> offsets, columns;
    TQue<TPosition::A1, 2> leftL1;
    TQue<TPosition::B1, 2> rightL1;
    TQue<TPosition::A2, 2> leftL0;
    TQue<TPosition::B2, 2> rightL0;
    TQue<TPosition::CO1, 1> outputL0;
};

// Vector rows occupy the suffix of the output. Each row has exactly one writer.
class VectorRows {
public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR input, GM_ADDR rowPtr,
        GM_ADDR neighbors, GM_ADDR output, uint32_t width, uint32_t prefix, uint32_t rows)
    {
        features = width;
        offsets.SetGlobalBuffer((__gm__ int32_t*)rowPtr);
        auto ids=(__gm__ int32_t*)neighbors;
        directory.SetGlobalBuffer(ids);
        int32_t marker=directory.GetValue(0);
        mapped=marker<0;
        shared=marker < -1;
        if(mapped) targets.SetGlobalBuffer(ids+1+prefix);
        columns.SetGlobalBuffer(ids+(mapped ? static_cast<uint64_t>(-marker)+prefix+rows : 0));
        x.SetGlobalBuffer((__gm__ half*)input);
        result.SetGlobalBuffer((__gm__ half*)output+(mapped ? 0 : static_cast<uint64_t>(prefix)*width));
        pipe.InitBuffer(inputRows, 2, 64 * featureChunk * sizeof(half));
        pipe.InitBuffer(expandedRows, 64 * featureChunk * sizeof(float));
        pipe.InitBuffer(sumBuffer, featureChunk * sizeof(float));
        pipe.InitBuffer(outputRow, 2, 16 * featureChunk * sizeof(half));
    }

    __aicore__ inline void Run(uint32_t rows, uint32_t cores)
    {
        const uint32_t lane = GetBlockIdx();
        const uint32_t lo = (static_cast<uint64_t>(rows) * lane) / cores;
        const uint32_t hi = (static_cast<uint64_t>(rows) * (lane + 1)) / cores;
        for (uint32_t row = lo; row < hi; ++row) {
            const uint32_t begin = offsets.GetValue(row);
            const uint32_t end = offsets.GetValue(row + 1);
            if(mapped && features==featureChunk && begin==end) {
                row=ZeroRun(row,hi)-1;
                continue;
            }
            if(features==featureChunk && end-begin<=32) {
                row=ShortRun(row,hi)-1;
                continue;
            }
            for (uint32_t col = 0; col < features;) {
                const uint32_t width = ChunkLength(features - col, featureChunk);
                auto sum = sumBuffer.Get<float>();
                const bool singleBatch = begin < end && end - begin <= edgesPerBatch;
                if (!singleBatch) {
                    Duplicate(sum, 0.0f, width);
                }
                if (begin < end) {
                    Gather(begin, ChunkLength(end - begin, edgesPerBatch), col, width);
                }
                for (uint32_t edge = begin; edge < end;) {
                    const uint32_t count = ChunkLength(end - edge, edgesPerBatch);
                    const uint32_t next = edge + count;
                    if (next < end) {
                        Gather(next, ChunkLength(end - next, edgesPerBatch), col, width);
                    }
                    ReduceBatch(count, width);
                    if (!singleBatch) {
                        PipeBarrier<PIPE_V>();
                        Add(sum, sum, expandedRows.Get<float>(), width);
                    }
                    edge = next;
                }
                auto out = outputRow.AllocTensor<half>();
                PipeBarrier<PIPE_V>();
                // Short rows already have their complete sum at the head of the batch.
                if (singleBatch) {
                    Cast(out, expandedRows.Get<float>(), RoundMode::CAST_RINT, width);
                } else {
                    Cast(out, sum, RoundMode::CAST_RINT, width);
                }
                outputRow.EnQue(out);
                out = outputRow.DeQue<half>();
                Emit(row,out);
                outputRow.FreeTensor(out);
                col += width;
            }
        }
    }

private:
    GlobalTensor<int32_t> directory;
    bool shared;
    __aicore__ inline void Emit(uint32_t slot,LocalTensor<half> value) {
        int32_t code=targets.GetValue(slot);
        if(code>=0) {
            DataCopy(result[static_cast<uint64_t>(code)*featureChunk],value,featureChunk);
            return;
        }
        uint32_t p=-code;
        uint32_t count=directory.GetValue(p);
        for(uint32_t j=1;j<=count;++j) {
            uint64_t row=directory.GetValue(p+j);
            DataCopy(result[row*featureChunk],value,featureChunk);
        }
    }
    __aicore__ inline uint32_t ZeroRun(uint32_t row,uint32_t hi) {
        auto zeros=outputRow.AllocTensor<half>();
        Duplicate(zeros,static_cast<half>(0),16*featureChunk);
        outputRow.EnQue(zeros);
        auto ready=outputRow.DeQue<half>();
        const uint32_t end=offsets.GetValue(row);
        while(row<hi && offsets.GetValue(row+1)==end) {
            uint32_t code=targets.GetValue(row);
            if(shared && code==0xffffffffU) { ++row; continue; }
            uint32_t count=ChunkLength(1+(code>>28),hi-row);
            uint64_t start=code&0x0fffffffU;
            DataCopy(result[start*featureChunk],ready,count*featureChunk);
            row+=count;
        }
        outputRow.FreeTensor(ready);
        return row;
    }
    // Neighbor-major staging turns a group of equal-length rows into
    // contiguous vectors. Each reduction step spans all rows in the group.
    struct RunInfo { uint32_t row, first, degree, count; };
    __aicore__ inline RunInfo Describe(uint32_t row, uint32_t hi) {
        uint32_t first=offsets.GetValue(row);
        uint32_t degree=offsets.GetValue(row+1)-first;
        uint32_t count=1;
        uint32_t limit=degree<=4 ? 16 : (degree<=8 ? 8 : (degree<=16 ? 4 : 2));
        while(count<limit && row+count<hi &&
              offsets.GetValue(row+count+1)==first+(count+1)*degree) ++count;
        return {row,first,degree,count};
    }
    __aicore__ inline void Stage(RunInfo r) {
        auto in=inputRows.AllocTensor<half>();
        for(uint32_t i=0;i<r.count;++i) {
            for(uint32_t j=0;j<r.degree;++j) {
                uint64_t id=columns.GetValue(r.first+i*r.degree+j);
                DataCopy(in[(j*r.count+i)*featureChunk],x[id*featureChunk],featureChunk);
            }
        }
        inputRows.EnQue(in);
    }
    __aicore__ inline void FinishShort(RunInfo r) {
        const uint32_t span=r.count*featureChunk;
        auto in=inputRows.DeQue<half>();
        auto out=outputRow.AllocTensor<half>();
        auto dst=result[static_cast<uint64_t>(r.row)*featureChunk];
        if(r.degree==1) {
            // Copy through a vector operation so the VECOUT queue owns storage.
            Adds(out,in,static_cast<half>(0),span);
        } else if(!r.degree) {
            Duplicate(out,static_cast<half>(0),span);
        } else {
            auto tmp=expandedRows.Get<float>();
            PipeBarrier<PIPE_V>();
            Cast(tmp,in,RoundMode::CAST_NONE,span*r.degree);
            for(uint32_t n=r.degree;n>1;n=(n+1)/2) {
                PipeBarrier<PIPE_V>();
                Add(tmp,tmp,tmp[((n+1)/2)*span],(n/2)*span);
            }
            PipeBarrier<PIPE_V>();
            Cast(out,tmp,RoundMode::CAST_RINT,span);
        }
        inputRows.FreeTensor(in);
        outputRow.EnQue(out);
        auto ready=outputRow.DeQue<half>();
        if(mapped) {
            for(uint32_t i=0;i<r.count;++i) {
                Emit(r.row+i,ready[i*featureChunk]);
            }
        } else DataCopy(dst,ready,span);
        outputRow.FreeTensor(ready);
    }
    __aicore__ inline uint32_t ShortRun(uint32_t row,uint32_t hi) {
        auto active=Describe(row,hi);
        Stage(active);
        row+=active.count;
        while(row<hi && offsets.GetValue(row+1)-offsets.GetValue(row)<=32 &&
              (!mapped || offsets.GetValue(row+1)!=offsets.GetValue(row))) {
            auto pending=Describe(row,hi);
            Stage(pending);
            FinishShort(active);
            row+=pending.count;
            active=pending;
        }
        FinishShort(active);
        return row;
    }
    __aicore__ inline void Gather(uint32_t start, uint32_t count, uint32_t col, uint32_t width)
    {
        auto batch = inputRows.AllocTensor<half>();
        uint32_t i=0;
        for(;i+4<=count;i+=4) {
            uint64_t a=columns.GetValue(start+i),b=columns.GetValue(start+i+1);
            uint64_t c=columns.GetValue(start+i+2),d=columns.GetValue(start+i+3);
            DataCopy(batch[i*width],x[a*features+col],width);
            DataCopy(batch[(i+1)*width],x[b*features+col],width);
            DataCopy(batch[(i+2)*width],x[c*features+col],width);
            DataCopy(batch[(i+3)*width],x[d*features+col],width);
        }
        for (; i < count; ++i) {
            const uint64_t src = columns.GetValue(start + i);
            DataCopy(batch[i * width], x[src * features + col], width);
        }
        inputRows.EnQue(batch);
    }

    __aicore__ inline void ReduceBatch(uint32_t count, uint32_t width)
    {
        auto batch = inputRows.DeQue<half>();
        auto expanded = expandedRows.Get<float>();
        PipeBarrier<PIPE_V>();
        Cast(expanded, batch, RoundMode::CAST_NONE, count * width);
        inputRows.FreeTensor(batch);
        // Fold the upper half into the lower half with one contiguous Add.
        // For odd counts the unpaired middle row survives until the next level.
        while (count > 1) {
            const uint32_t pairs = count / 2;
            const uint32_t keep = count - pairs;
            PipeBarrier<PIPE_V>();
            Add(expanded, expanded, expanded[keep * width], pairs * width);
            count = keep;
        }
    }

    uint32_t features;
    GlobalTensor<int32_t> targets;
    bool mapped;
    GlobalTensor<half> x, result;
    GlobalTensor<int32_t> offsets, columns;
    TQue<TPosition::VECIN, 2> inputRows;
    TBuf<TPosition::VECCALC> expandedRows, sumBuffer;
    TQue<TPosition::VECOUT, 2> outputRow;
};
}  // namespace

extern "C" __global__ __aicore__ void neu_row_spmm(GM_ADDR x, GM_ADDR groupPtr,
    GM_ADDR tileCols, GM_ADDR tileWeights, GM_ADDR vecPtr, GM_ADDR vecCols,
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(data, tiling);
    AscendC::TPipe pipe;
    GlobalTensor<int32_t> header;
    header.SetGlobalBuffer((__gm__ int32_t*)vecCols);
    if(data.features!=featureChunk || header.GetValue(0)>=0) {
        if ASCEND_IS_AIC {
            PackedCube op;
            op.Init(pipe,x,groupPtr,tileCols,tileWeights,output,data.features);
            op.Run(data.groups,data.coreCount);
        }
        if ASCEND_IS_AIV {
            PackedVector op;
            const uint64_t offset=static_cast<uint64_t>(data.groups)*side*data.features*sizeof(half);
            op.Init(pipe,x,vecPtr,vecCols,output+offset,data.features);
            op.Run(data.rows,data.coreCount*2);
        }
        return;
    }
    if ASCEND_IS_AIC {
        CubeGroups op;
        op.Init(pipe, x, groupPtr, tileCols, tileWeights, output, data.features,vecCols);
        op.Run(data.groups, data.coreCount);
    }
    if ASCEND_IS_AIV {
        VectorRows op;
        op.Init(pipe,x,vecPtr,vecCols,output,data.features,data.groups*side,data.rows);
        op.Run(data.rows, data.coreCount * 2);
    }
}
