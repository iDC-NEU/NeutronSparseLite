"""Pack NEU's unit-weight graph partitions once, before device execution."""

from dataclasses import dataclass

from collections import defaultdict

import numpy as np


TILE = 16
_MAX_INDEX = np.iinfo(np.int32).max


@dataclass(frozen=True)
class TilePlan:
    group_ptr: np.ndarray       # Offset in 16x16 tiles for each 16 packed output rows.
    tile_cols: np.ndarray       # Original source feature rows, ordered by tile column.
    tile_weights: np.ndarray    # [tile, compact row within group, column within tile].
    vec_ptr: np.ndarray         # CSR for the complete rows assigned to Vector.
    vec_cols: np.ndarray
    inverse: np.ndarray         # Packed output index for each original destination.
    cube_nnz: int
    alternate: object = None

    @property
    def vector_nnz(self):
        return int(self.vec_ptr[-1])


def _indices(values, name):
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size and array.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers")
    if array.size and (array.min() < 0 or array.max() > _MAX_INDEX):
        raise ValueError(f"{name} does not fit nonnegative int32")
    return np.ascontiguousarray(array, dtype=np.int32)


def _csr(ptr, cols, name, num_nodes):
    ptr = _indices(ptr, name + "_ptr")
    cols = _indices(cols, name + "_cols")
    if not ptr.size or ptr[0] != 0 or ptr[-1] != cols.size:
        raise ValueError(f"invalid {name} CSR endpoints")
    if np.any(ptr[1:] < ptr[:-1]):
        raise ValueError(f"{name} CSR offsets must be nondecreasing")
    if cols.size and cols.max() >= num_nodes:
        raise ValueError(f"{name} has an out-of-range source node")
    return ptr, cols


def _row_map(rows, ptr, name, num_nodes):
    rows = _indices(rows, name)
    if rows.size + 1 != ptr.size or (rows.size and rows.max() >= num_nodes):
        raise ValueError(f"{name} must map each compact row to a valid original row")
    return rows


def _pack_cube(ptr, cols):
    nrows = ptr.size - 1
    ngroups = max(1, (nrows + TILE - 1) // TILE)
    group_ptr = np.zeros(ngroups + 1, dtype=np.int32)
    # Count first so packing a large graph does not retain a second copy of its tiles.
    for group in range(ngroups):
        row = group * TILE
        stop = min(row + TILE, nrows)
        unique_cols = np.unique(cols[ptr[row]:ptr[stop]]).size
        next_offset = int(group_ptr[group]) + (unique_cols + TILE - 1) // TILE
        if next_offset > _MAX_INDEX:
            raise ValueError("too many Cube tiles for int32 offsets")
        group_ptr[group + 1] = next_offset

    physical_tiles = max(1, int(group_ptr[-1]))
    tile_cols = np.zeros((physical_tiles, TILE), dtype=np.int32)
    tile_weights = np.zeros((physical_tiles, TILE, TILE), dtype=np.float16)
    for group in range(ngroups):
        begin, end = map(int, group_ptr[group:group + 2])
        if begin == end:
            continue
        row = group * TILE
        stop = min(row + TILE, nrows)
        sources, inverse = np.unique(cols[ptr[row]:ptr[stop]], return_inverse=True)
        tile_cols[begin:end].reshape(-1)[:sources.size] = sources
        local_row = np.repeat(np.arange(stop - row), np.diff(ptr[row:stop + 1]))
        weight_index = (inverse // TILE * TILE + local_row) * TILE + inverse % TILE
        counts = np.bincount(weight_index, minlength=(end - begin) * TILE * TILE)
        if counts.max() > np.finfo(np.float16).max:
            raise ValueError("Cube duplicate edge count exceeds FP16 range")
        packed = counts.astype(np.float16)
        if not np.array_equal(counts, packed.astype(np.int64)):
            raise ValueError("Cube duplicate edge count is not exactly representable in FP16")
        tile_weights[begin:end] = packed.reshape(-1, TILE, TILE)
    return group_ptr, tile_cols, tile_weights


def _take_rows(ptr, cols, rows):
    """Gather CSR rows, treating -1 as an empty padding slot."""
    if not len(rows):
        return np.zeros(2, np.int32), np.empty(0, np.int32)
    starts = ptr[rows]
    lengths = np.where(rows < 0, 0, ptr[rows + 1] - starts)
    out = np.zeros(len(rows) + 1, np.int32)
    np.cumsum(lengths, out=out[1:])
    # Bound the temporary gather indices even for large graphs.
    data = np.empty(int(out[-1]), np.int32)
    for start in range(0, data.size, 1 << 19):
        positions = np.arange(start, min(start + (1 << 19), data.size))
        owners = np.searchsorted(out, positions, side="right") - 1
        data[positions] = cols[starts[owners] + (positions - out[owners])]
    return out, data


def _restore_csr(a2_ptr, a2_cols, parts):
    """Join the original row fragments, retaining every repeated edge."""
    counts = np.diff(a2_ptr).astype(np.int64)
    for ptr, _, rows in parts:
        counts[rows] += np.diff(ptr)
    if counts.sum() > _MAX_INDEX:
        raise ValueError("too many edges for int32 offsets")
    ptr = np.zeros(a2_ptr.size, np.int32)
    np.cumsum(counts, out=ptr[1:])
    cols = np.empty(int(ptr[-1]), np.int32)
    # A11 and A12 have disjoint row maps, so each row has at most two fragments.
    def place(offsets,sources,start):
        lengths=np.diff(offsets)
        shift=np.repeat(start.astype(np.int64)-offsets[:-1],lengths)
        cols[np.arange(len(sources))+shift]=sources
    place(a2_ptr,a2_cols,ptr[:-1])
    for offsets,sources,rows in parts:
        place(offsets,sources,ptr[rows+1]-np.diff(offsets))
    return ptr, cols


def _candidate_groups(ptr,cols,rows):
    # Neighboring IDs often share source rows in graph datasets. Preserve
    # this locality and keep the partial group on Vector in automatic mode.
    return np.pad(rows,(0,(-len(rows))%TILE),constant_values=-1).astype(np.int32).reshape(-1,TILE)


def _spread(cost, lanes):
    """Balance tile costs, then concatenate the per-core ranges."""
    order = np.argsort(-cost.astype(np.int64), kind="stable")
    full = len(order) // lanes
    rounds = order[:full * lanes].reshape(full, lanes)
    rounds[1::2] = rounds[1::2, ::-1].copy()
    # Arrange the balanced cyclic lists in contiguous memory. The kernel
    # splits at floor(n*lane/lanes), so give the longer lists to longer spans.
    lengths = np.diff(np.arange(lanes+1,dtype=np.int64)*len(order)//lanes)
    slots = np.empty(lanes,np.int32)
    slots[np.argsort(-lengths,kind='stable')] = np.arange(lanes)
    return np.concatenate([order[i::lanes] for i in slots])


def _balance_vector(degree,lanes=40):
    # Keep the same row counts required by the device while distributing
    # long rows by accumulated edge cost rather than by rank alone.
    import heapq
    n=len(degree)
    bounds=np.arange(lanes+1,dtype=np.int64)*n//lanes
    pos=bounds[:-1].copy()
    heap=[(0,i) for i in range(lanes) if pos[i]<bounds[i+1]]
    result=np.empty(n,np.int64)
    for r in np.argsort(-degree.astype(np.int64),kind='stable'):
        load,i=heapq.heappop(heap)
        result[pos[i]]=r
        pos[i]+=1
        if pos[i]<bounds[i+1]:heapq.heappush(heap,(load+int(degree[r])+1,i))
    return result

def _assign_cube(tiles, row_lengths, cost=None):
    """Search the shortest feasible per-core budget in feature-row equivalents.

    This is a scheduling estimate, not a device timing. An AIV edge needs
    a gather plus conversion and accumulation. Charge those vector operations
    half a row beyond the read itself, and one unit for each output row.
    """
    # Estimate how much gathering the grouped Cube tiles actually save.
    reuse = row_lengths.sum() / max(1, TILE * tiles.sum())
    penalty = 7 if reuse >= 1.6 else 40
    cube = tiles * (TILE + 1) * (cost or penalty)
    vector_rows = row_lengths * 1.5 + 1
    vector = vector_rows.sum(axis=1)
    largest_row = vector_rows.max(axis=1)
    by_reuse = np.argsort(cube / vector, kind="stable")

    def fit(budget):
        # Long individual rows cannot be split among vector cores.
        required = largest_row > budget
        if np.any(cube[required] > budget):
            return None
        capacity = 20 * budget - cube[required].sum()
        if capacity < 0:
            return None
        eligible = (~required) & (cube <= budget)
        candidates = by_reuse[eligible[by_reuse]]
        # Once the Vector budget is met, avoid sending low-reuse groups
        # to Cube solely to fill its remaining capacity.
        needed = max(0, vector[~required].sum() - 40 * budget)
        count = 0 if not needed else np.searchsorted(vector[candidates].cumsum(), needed) + 1
        if count > candidates.size or cube[candidates[:count]].sum() > capacity:
            return None
        assigned = required.copy()
        assigned[candidates[:count]] = True
        return np.flatnonzero(assigned)

    lo = 0
    hi = int(np.ceil(max(vector.sum() / 40, largest_row.max())))
    while lo < hi:
        mid = (lo + hi) // 2
        if fit(mid) is None:
            lo = mid + 1
        else:
            hi = mid
    return fit(hi)


def _choose_groups(ptr, cols, strategy, order="natural", cost=None):
    degree = np.diff(ptr)
    if strategy == "vector" or not np.any(degree):
        return np.empty((0, TILE), np.int32)
    eligible = degree > 0
    if strategy == "auto":
        # Vector preserves multiplicities even beyond the range in which
        # every integer count can be stored as an FP16 Cube coefficient.
        for row in np.flatnonzero(degree > 2048):
            _, counts = np.unique(cols[ptr[row]:ptr[row + 1]], return_counts=True)
            if counts.max() > 65504 or np.any(counts.astype(np.float16) != counts):
                eligible[row] = False
    if not np.any(eligible):
        return np.empty((0, TILE), np.int32)
    rows=np.flatnonzero(eligible)
    if order!='natural':
        nz=np.flatnonzero(degree)
        anchor=np.zeros(len(degree),np.uint64)
        h=(cols.astype(np.uint64)*(2654435761 if order=='hash' else 1))&0xffffffff
        anchor[nz]=np.minimum.reduceat(h,ptr[nz])
        rows=rows[np.lexsort((rows,degree[rows],anchor[rows]))]
    groups = _candidate_groups(ptr, cols, rows)
    # Distinct (group,source) pairs give the exact tile count in one pass.
    gid=np.full(len(degree),-1,np.int64)
    flat=groups.ravel();valid=flat>=0
    gid[flat[valid]]=np.flatnonzero(valid)//TILE
    edge_group=np.repeat(gid,degree)
    keep=edge_group>=0
    keys=(edge_group[keep]<<32)+cols[keep].astype(np.int64)
    tiles=(np.bincount(np.unique(keys)>>32,minlength=len(groups))+TILE-1)//TILE
    if strategy == "auto":
        # Compare feature-row traffic on 20 Cube and 40 Vector cores (910B3).
        # A tile reads 16 feature rows plus a 16x16 FP16 weight block,
        # approximately one additional row at the default width of 256.
        chosen = _assign_cube(tiles, np.where(groups < 0, 0, degree[groups]),cost)
        chosen = chosen[np.all(groups[chosen]>=0,axis=1)]
        groups, tiles = groups[chosen], tiles[chosen]
    return groups[_spread(tiles, 20)]


def build_tile_plan(a11_ptr, a11_cols, a11_rows, a12_ptr, a12_cols, a12_rows,
                    a2_ptr, a2_cols, *, strategy="auto", specialize=False):
    """Convert the saved CSR partitions. All column IDs refer to rows of X.

    Neutral storage for empty partitions keeps input shapes valid on the device.
    Only offsets in group_ptr / vec_ptr determine which entries are consumed.
    """
    num_nodes = len(a2_ptr) - 1
    a2_ptr, a2_cols = _csr(a2_ptr, a2_cols, "A2", num_nodes)
    a11_ptr, a11_cols = _csr(a11_ptr, a11_cols, "A11", num_nodes)
    a12_ptr, a12_cols = _csr(a12_ptr, a12_cols, "A12", num_nodes)
    a11_rows = _row_map(a11_rows, a11_ptr, "A11 original rows", num_nodes)
    a12_rows = _row_map(a12_rows, a12_ptr, "A12 original rows", num_nodes)
    row_ids = np.concatenate((a11_rows, a12_rows))
    if row_ids.size and np.bincount(row_ids).max() > 1:
        raise ValueError("A11 and A12 must assign each original row at most once")
    if strategy not in ("auto", "cube", "vector"):
        raise ValueError("strategy must be auto, cube or vector")
    ptr, cols = _restore_csr(a2_ptr, a2_cols, (
        (a11_ptr, a11_cols, a11_rows), (a12_ptr, a12_cols, a12_rows)))
    if specialize and strategy=='auto' and 64<=num_nodes<(1<<28):
        return _specialize(ptr,cols)
    return _pack(ptr,cols,strategy)


def _pack(ptr,cols,strategy='auto',order='natural',cost=None,local=False):
    num_nodes=len(ptr)-1
    cube_rows = _choose_groups(ptr, cols, strategy,order,cost).reshape(-1)
    valid = np.flatnonzero(cube_rows >= 0)
    inverse = np.full(num_nodes, -1, np.int32)
    inverse[cube_rows[valid]] = valid
    vector_rows = np.flatnonzero(inverse < 0)
    vector_rows = vector_rows[_balance_vector(np.diff(ptr)[vector_rows])]
    if local and len(vector_rows):
        # Preserve each lane's degree sequence but group nearby sources.
        degree=np.diff(ptr);nz=np.flatnonzero(degree)
        key=np.zeros(num_nodes,np.int32);key[nz]=np.minimum.reduceat(cols,ptr[nz])
        d=degree[vector_rows]
        vector_rows[np.argsort(d,kind='stable')]=vector_rows[np.lexsort((vector_rows,key[vector_rows],d))]
    offset = max(TILE, len(cube_rows))
    if offset + len(vector_rows) > _MAX_INDEX:
        raise ValueError("packed output exceeds int32 row indices")
    inverse[vector_rows] = offset + np.arange(len(vector_rows))
    cube_ptr, cube_cols = _take_rows(ptr, cols, cube_rows)
    group_ptr, tile_cols, tile_weights = _pack_cube(cube_ptr, cube_cols)
    vec_ptr, vec_cols = _take_rows(ptr, cols, vector_rows)
    if not vec_cols.size:
        vec_cols = np.zeros(1, np.int32)
    return TilePlan(group_ptr, tile_cols, tile_weights, vec_ptr, vec_cols,
                    inverse, int(cube_ptr[-1]))


def _equivalent(ptr,cols,limit=16):
    # Compare complete lists, including multiplicity. Bound the number of
    # destinations per worker even if thousands of rows have identical IDs.
    seen={};copies={};keep=np.ones(len(ptr)-1,bool)
    for i in np.flatnonzero(np.diff(ptr)):
        key=cols[ptr[i]:ptr[i+1]].tobytes()
        first=seen.setdefault(key,int(i))
        if first==i:continue
        group=copies.setdefault(first,[first]);group.append(int(i));keep[i]=False
        if len(group)==limit:del seen[key]
    return keep,copies


def _shared(ptr,cols,keep,copies,order,cost):
    deg=np.diff(ptr)
    reduced=np.r_[0,np.cumsum(deg*keep)].astype(np.int32)
    q=_pack(reduced,cols[np.repeat(keep,deg)],order=order,cost=cost)
    if (len(q.group_ptr)-1)*16+len(q.vec_ptr)-1!=len(deg):return None
    # A positive entry names one output. A negative entry points to a
    # counted destination list. A removed row is an empty slot marked -1.
    dest=np.argsort(q.inverse).astype(np.int32)
    dest[q.inverse[~keep]]=-1
    extra=[]
    for first,group in copies.items():
        dest[q.inverse[first]]=-(1+len(dest)+len(extra))
        extra.extend([len(group),*group])
    header=np.concatenate((np.array([-1-len(extra)],np.int32),dest,np.asarray(extra,np.int32),q.vec_cols))
    return q,header


def _specialize(ptr,cols):
    """Select a layout once per graph. Coefficients calibrated on 910B3."""
    from dataclasses import replace
    d=np.diff(ptr)
    if np.mean(d==1)>.5:
        return _pack(ptr,cols,cost=12,local=True)
    if d.mean()>4:
        keep,copies=_equivalent(ptr,cols)
        if d[~keep].sum()>.24*len(cols):
            shared=_shared(ptr,cols,keep,copies,'min',5)
            if shared is not None:
                # Keep the regular layout for packed(), Custom and JIT callers.
                return replace(_pack(ptr,cols),alternate=shared)
    if d.mean()>10 and np.mean(d==0)<.1:
        return _pack(ptr,cols,order='hash',cost=4)
    return _pack(ptr,cols)
