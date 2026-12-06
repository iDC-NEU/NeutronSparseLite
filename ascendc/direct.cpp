#include <acl/acl.h>
#include <aclnnop/aclnn_index_select.h>
#include <aclnn_neu_row_spmm.h>
#include <cstdint>
#include <array>
#include <stdexcept>
#include <string>
#include <memory>

namespace {
void check(int status, const char* what) {
    if (status) throw std::runtime_error(std::string(what)+" failed: "+std::to_string(status));
}
using Desc = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
Desc tensor(void* ptr, aclDataType dtype, std::initializer_list<int64_t> dims) {
    std::array<int64_t,3> strides{1,1,1};
    for (int i=int(dims.size())-2;i>=0;--i) strides[i]=strides[i+1]*dims.begin()[i+1];
    auto* t=aclCreateTensor(dims.begin(),dims.size(),dtype,strides.data(),0,ACL_FORMAT_ND,dims.begin(),dims.size(),ptr);
    if (!t) throw std::runtime_error("aclCreateTensor failed");
    return Desc(t,aclDestroyTensor);
}

struct Operation {
    aclOpExecutor* exec=nullptr;
    void* workspace=nullptr;
    uint64_t bytes=0;
    void prepare() {
        check(aclSetAclOpExecutorRepeatable(exec),"repeatable");
        if(bytes) check(aclrtMalloc(&workspace,bytes,ACL_MEM_MALLOC_NORMAL_ONLY),"workspace");
    }
    ~Operation() {
        if(exec) aclDestroyAclOpExecutor(exec);
        if(workspace) aclrtFree(workspace);
    }
};
struct Plan {
    Desc x,gp,cols,weights,vp,vi,y,inv,out;
    Operation multiply,restore;
    Plan(void** a,const int64_t* d):
        x(tensor(a[0],ACL_FLOAT16,{d[0],d[1]})),gp(tensor(a[1],ACL_INT32,{d[2]+1})),
        cols(tensor(a[2],ACL_INT32,{d[3],16})),weights(tensor(a[3],ACL_FLOAT16,{d[3],16,16})),
        vp(tensor(a[4],ACL_INT32,{d[4]+1})),vi(tensor(a[5],ACL_INT32,{d[5]})),
        y(tensor(a[6],ACL_FLOAT16,{16*d[2]+d[4],d[1]})),
        inv(a[7]?tensor(a[7],ACL_INT64,{d[0]}):Desc(nullptr,aclDestroyTensor)),
        out(a[7]?tensor(a[8],ACL_FLOAT16,{d[0],d[1]}):Desc(nullptr,aclDestroyTensor)) {
        check(aclnnNeuRowSpmmGetWorkspaceSize(x.get(),gp.get(),cols.get(),weights.get(),vp.get(),vi.get(),y.get(),&multiply.bytes,&multiply.exec),"prepare SpMM");
        multiply.prepare();
        if(inv) {
            check(aclnnIndexSelectGetWorkspaceSize(y.get(),0,inv.get(),out.get(),&restore.bytes,&restore.exec),"prepare restore");
            restore.prepare();
        }
    }
    void run(void** a,aclrtStream stream) {
        check(aclSetInputTensorAddr(multiply.exec,0,x.get(),a[0]),"bind input");
        if(inv) check(aclSetOutputTensorAddr(restore.exec,0,out.get(),a[8]),"bind restored output");
        else check(aclSetOutputTensorAddr(multiply.exec,0,y.get(),a[6]),"bind packed output");
        check(aclnnNeuRowSpmm(multiply.workspace,multiply.bytes,multiply.exec,stream),"SpMM");
        if(inv) check(aclnnIndexSelect(restore.workspace,restore.bytes,restore.exec,stream),"restore");
        check(aclrtSynchronizeStream(stream),"finish");
    }
};
struct Scratch { std::unique_ptr<Plan> plans[2]; };
}
extern "C" void* new_scratch() { return new(std::nothrow) Scratch; }
extern "C" void drop_scratch(void* p) { delete static_cast<Scratch*>(p); }
extern "C" const char* launch(void* scratch,void* stream,void** a,const int64_t* dims) {
    static thread_local std::string error;
    auto& plan=static_cast<Scratch*>(scratch)->plans[a[7]!=nullptr];
    try {
        if(!plan) plan=std::make_unique<Plan>(a,dims);
        plan->run(a,stream);
        return nullptr;
    } catch(const std::exception& e) {
        aclrtSynchronizeStream(stream);plan.reset();error=e.what();return error.c_str();
    }
}

// The first full call creates the descriptors. Later calls can overlap
// independent output allocation with multiplication into the fixed buffer.
extern "C" const char* split_run(void* scratch,void* stream,void** a,int phase) {
    static thread_local std::string error;
    auto& plan=static_cast<Scratch*>(scratch)->plans[1];
    try {
        if(phase==2) { check(aclrtSynchronizeStream(stream),"drain"); return nullptr; }
        if(!plan) throw std::runtime_error("missing prepared plan");
        auto& m=plan->multiply;
        auto& r=plan->restore;
        if(phase==0) {
            check(aclSetInputTensorAddr(m.exec,0,plan->x.get(),a[0]),"bind features");
            check(aclnnNeuRowSpmm(m.workspace,m.bytes,m.exec,stream),"multiply");
        } else {
            check(aclSetOutputTensorAddr(r.exec,0,plan->out.get(),a[8]),"bind result");
            check(aclnnIndexSelect(r.workspace,r.bytes,r.exec,stream),"restore");
            check(aclrtSynchronizeStream(stream),"finish");
        }
        return nullptr;
    } catch(const std::exception& e) {
        aclrtSynchronizeStream(stream);plan.reset();error=e.what();return error.c_str();
    }
}
