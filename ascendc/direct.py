"""Synchronous inference bridge for a fixed NEU plan on one Ascend device."""
import ctypes as ct
from pathlib import Path
import weakref
import threading

class Direct:
    def __init__(self, inputs, n, width):
        self.inputs = inputs
        g, cols, weights, v, indices = inputs
        self.shape = (n, width)
        self.out_shape = (16*(len(g)-1)+len(v)-1, width)
        self.dims = (ct.c_int64*6)(n,width,len(g)-1,len(cols),len(v)-1,len(indices))
        lib = ct.CDLL(str(Path(__file__).resolve().parents[1]/'build-ascend/libneu_direct.so'))
        ptr = ct.c_void_p
        lib.new_scratch.restype = ptr
        lib.drop_scratch.argtypes = [ptr]
        lib.drop_scratch.restype = None
        lib.launch.argtypes = [ptr,ptr,ct.POINTER(ptr),ct.POINTER(ct.c_int64)]
        lib.launch.restype = ct.c_char_p
        lib.split_run.argtypes = [ptr,ptr,ct.POINTER(ptr),ct.c_int]
        lib.split_run.restype = ct.c_char_p
        self.ready = False
        self.lib = lib
        self.scratch = lib.new_scratch()
        if not self.scratch:
            raise MemoryError('workspace handle')
        weakref.finalize(self,lib.drop_scratch,self.scratch)
        self.lock = threading.Lock()
        self.addresses = (ct.c_void_p*9)()
        for i,a in enumerate(inputs,1):
            self.addresses[i] = a.data_ptr()

    def run(self,x,y,stream,inverse=None,out=None):
        if tuple(x.shape)!=self.shape or tuple(y.shape)!=self.out_shape:
            raise ValueError('invalid feature or output shape')
        with self.lock:
            addresses = self.addresses
            addresses[0] = x.data_ptr()
            addresses[6] = y.data_ptr()
            addresses[7] = inverse.data_ptr() if inverse is not None else None
            addresses[8] = out.data_ptr() if out is not None else None
            error=self.lib.launch(self.scratch,stream,addresses,self.dims)
        if error:
            raise RuntimeError(error.decode())
        return y

    def overlap(self,x,packed,stream,inverse,allocate):
        if tuple(x.shape)!=self.shape:
            raise ValueError('invalid feature shape')
        if not self.ready:
            out=allocate(x)
            self.run(x,packed,stream,inverse,out)
            self.ready=True
            return out
        with self.lock:
            a=self.addresses
            a[0]=x.data_ptr()
            call=self.lib.split_run
            self.ready=False
            try:
                err=call(self.scratch,stream,a,0)
                if err: raise RuntimeError(err.decode())
                out=allocate(x)
                a[8]=out.data_ptr()
                err=call(self.scratch,stream,a,1)
                if err: raise RuntimeError(err.decode())
            except BaseException:
                call(self.scratch,stream,a,2)
                raise
            self.ready=True
            return out

class MindSporeDirect:
    def __init__(self,plan,width):
        import mindspore as ms
        self.ms=ms
        self.stream=ms.runtime.current_stream()
        self.ptr=self.stream.stream_ptr()
        def device(array):
            return ms.Tensor(array).move_to('Ascend',blocking=True)
        inputs=tuple(device(a) for a in (plan.group_ptr,plan.tile_cols,plan.tile_weights,plan.vec_ptr,plan.vec_cols))
        self.inverse=device(plan.inverse.astype("int64"))

        self.op=Direct(inputs,len(plan.inverse),width)
        self.mapped=None
        shared=None
        if width==256 and plan.alternate is not None:
            plan,shared=plan.alternate
            inputs=tuple(device(a) for a in (plan.group_ptr,plan.tile_cols,plan.tile_weights,plan.vec_ptr,plan.vec_cols))
        self.executed_edges=(plan.cube_nnz,plan.vector_nnz)
        if shared is not None:
            self.mapped=Direct(inputs[:-1]+(device(shared),),len(plan.inverse),width)
        elif width==256 and self.op.out_shape==self.op.shape and len(plan.inverse)<(1<<28):
            import numpy as np
            rows=np.argsort(plan.inverse).astype(np.int32)
            # Zero rows are interchangeable only for direct output. Assign
            # consecutive destinations to each lane and encode runs of 2..16.
            prefix=16*(len(plan.group_ptr)-1)
            count=len(plan.vec_ptr)-1
            cores=2*min(20,max(prefix//16,(count+1)//2))
            empty=np.flatnonzero(np.diff(plan.vec_ptr)==0)+prefix
            rows[empty]=np.sort(rows[empty])
            if width==256 and count>=40 and prefix>=16:
                for lane in range(cores):
                    lo=prefix+count*lane//cores
                    hi=prefix+count*(lane+1)//cores
                    j=lo
                    while j<hi:
                        if plan.vec_ptr[j-prefix]!=plan.vec_ptr[j-prefix+1]:
                            j+=1
                            continue
                        n=1
                        while j+n<hi and n<16 and rows[j+n]==rows[j]+n and plan.vec_ptr[j+n+1-prefix]==plan.vec_ptr[j-prefix]:
                            n+=1
                        if n>1:
                            rows.view(np.uint32)[j] |= np.uint32((n-1)<<28)
                        j+=n
            header=np.concatenate((np.array([-1],np.int32),rows,plan.vec_cols))
            self.mapped=Direct(inputs[:-1]+(device(header),),len(rows),width)

    def packed(self,x):
        ms=self.ms
        if x.dtype!=ms.float16 or x.device!=self.inverse.device or not x.is_contiguous():
            raise ValueError('expected contiguous FP16 on the plan device')
        y=ms.mint.empty(self.op.out_shape,dtype=ms.float16)
        return self.op.run(x,y,self.ptr)

    def forward(self,x):
        ms=self.ms
        if x.dtype!=ms.float16 or x.device!=self.inverse.device or not x.is_contiguous():
            raise ValueError('expected contiguous FP16 on the plan device')
        if self.mapped is not None:
            return self.mapped.run(x,ms.mint.empty_like(x),self.ptr)
        if not hasattr(self,'buffer'):
            self.buffer=ms.mint.empty(self.op.out_shape,dtype=ms.float16)
        return self.op.overlap(x,self.buffer,self.ptr,self.inverse,ms.mint.empty_like)

class TorchDirect:
    def __init__(self,plan,width):
        import torch,torch_npu
        self.torch=torch
        def device(a):return torch.from_numpy(a).npu()
        inputs=tuple(device(a) for a in (plan.group_ptr,plan.tile_cols,plan.tile_weights,plan.vec_ptr,plan.vec_cols))
        self.inverse=device(plan.inverse).long()
        self.op=Direct(inputs,len(plan.inverse),width)

    def packed(self,x):
        if x.dtype!=self.torch.float16 or x.device!=self.inverse.device or not x.is_contiguous():
            raise ValueError('expected contiguous FP16 on the plan device')
        y=x.new_empty(self.op.out_shape)
        return self.op.run(x,y,self.torch.npu.current_stream().npu_stream)

    def forward(self,x):
        if x.dtype!=self.torch.float16 or x.device!=self.inverse.device or not x.is_contiguous():
            raise ValueError('expected contiguous FP16 on the plan device')
        if not hasattr(self,'buffer'):
            self.buffer=x.new_empty(self.op.out_shape)
        out=x.new_empty(self.op.shape)
        self.op.run(x,self.buffer,self.torch.npu.current_stream().npu_stream,self.inverse,out)
        return out