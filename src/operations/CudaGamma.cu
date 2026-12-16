#include "CudaGamma.h"
#include "CudaMemory.cuh"
#include "DeterministicMath.h"
#include <algorithm>
#include <vector>

namespace veryfasttree {
namespace g4 {
namespace {
// Each warp handles adjacent sites. Components and the common scaling
// exponent are planes, so all accesses within a plane are coalesced.
template<int S> struct Batch {
    int offset, width, n, stride, unique;
    const unsigned char *codes;
    const int *weights;
    const Model<S> *model;
    const Matrix<S> *matrix, *qp;
    double *messages, *raw, *boundary;
    int fixed;

    __device__ int pattern(int j) const {
        const int pos=offset+j;
        return (pos/8)*8*stride+pos%8;
    }
    __device__ double *clv(int slot, int j) const {
        if (slot<fixed) return boundary+size_t(slot)*(4*S+4)*width+j;
        return messages+size_t(slot-fixed)*(4*S+4)*width+j;
    }
    __device__ int tip(int i, int j) const {
        return codes[size_t(i)*unique+pattern(j)];
    }
};

dim3 grid(int strips, int rows) {
    return dim3(strips,std::min(rows,65535),1+(rows-1)/65535);
}

__device__ int rowIndex() { return blockIdx.y+blockIdx.z*gridDim.y; }

template<int S>
__global__ void propagate(Batch<S> b, const Send *work, int count) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (rowIndex()>=count) return;
    const Send op=work[rowIndex()];
    double *out=b.clv(op.out,j);
    int w=b.width;
    if (op.matrix<0) {
        if (j>=b.n) return;
        const double *x=b.clv(op.a,j), *y=b.clv(op.b,j);
        for (int i=0; i<4*S; ++i) out[i*w]=x[i*w]*y[i*w];
        for (int i=4*S; i<4*S+4; ++i) out[i*w]=x[i*w]+y[i*w];
        return;
    }
    __shared__ Matrix<S> p;
    for (int k=threadIdx.x; k<4*S*S; k+=blockDim.x)
        p.a[k/(S*S)][k/S%S][k%S]=b.matrix[op.matrix].a[k/(S*S)][k/S%S][k%S];
    __syncthreads();
    if (j>=b.n) return;
    if (op.tip>=0) {
        const int code=b.tip(op.tip,j);
        for (int c=0; c<4; ++c)
            for (int i=0; i<S; ++i)
                out[(c*S+i)*w]=code<S ? p.a[c][i][code] : 1;
        for (int c=0; c<4; ++c) out[(4*S+c)*w]=0;
        return;
    }
    const double *x=b.clv(op.a,j), *y=b.clv(op.b<0 ? op.a : op.b,j);
    for (int c=0; c<4; ++c) {
        double hi=0;
        double v[S];
        #pragma unroll
        for (int k=0; k<S; ++k) v[k]=x[(c*S+k)*w]*(op.b<0 ? 1 : y[(c*S+k)*w]);
        #pragma unroll 4
        for (int i=0; i<S; ++i) {
            double sum=0;
            #pragma unroll
            for (int k=0; k<S; ++k) sum+=p.a[c][i][k]*v[k];
            out[(c*S+i)*w]=sum;
            hi=fmax(hi,sum);
        }
        int e=shifts(hi);
        if (e)
            for (int i=0; i<S; ++i) out[(c*S+i)*w]*=scale(e);
        int h=(4*S+c)*w;
        out[h]=x[h]+(op.b<0 ? 0 : y[h])+e;
    }
}

template<int S>
__device__ int mixture(int w, int exp[4], const double *x, const double *y,
                       const double *z, const double *d=nullptr) {
    #pragma unroll
    for (int c=0; c<4; ++c) {
        int h=(4*S+c)*w;
        exp[c]=int(x[h]+y[h]+z[h]+(d ? d[h] : 0));
    }
    return min(min(exp[0],exp[1]),min(exp[2],exp[3]));
}

template<int S>
__global__ void likelihood(Batch<S> b, const Score *scores, int count) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=b.n || rowIndex()>=count) return;
    const Score op=scores[rowIndex()];
    const double *x=b.clv(op.a,j), *y=b.clv(op.b,j), *z=b.clv(op.c,j);
    const double *d=op.d<0 ? nullptr : b.clv(op.d,j);
    int exp[4];
    int common=mixture<S>(b.width,exp,x,y,z,d);
    double sum=0;
    for (int c=0; c<4; ++c) {
        double r=scale(common-exp[c]);
        for (int i=0; i<S; ++i) {
            int h=(c*S+i)*b.width;
            sum+=b.model->pi[i]*x[h]*y[h]*z[h]*(d ? d[h] : 1)*r;
        }
    }
    b.raw[size_t(rowIndex())*b.width+j]=deterministic_log(.25*sum)-logScale*common;
}

template<int S>
__global__ void differentiate(Batch<S> b, const Derivative *ops, int first, int count) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=b.n || rowIndex()>=count) return;
    const Derivative op=ops[rowIndex()];
    const double *x=b.clv(op.a,j), *y=b.clv(op.b,j), *z=b.clv(op.c,j);
    const int code=op.tip<0 ? -1 : b.tip(op.tip,j);
    int exp[4];
    int common=mixture<S>(b.width,exp,x,y,z);
    double den=0, num=0, shape=0;
    for (int c=0; c<4; ++c) {
        double r=scale(common-exp[c]);
        double a[S];
        #pragma unroll
        for (int k=0; k<S; ++k) a[k]=x[(c*S+k)*b.width];
        double g=0;
        #pragma unroll 4
        for (int i=0; i<S; ++i) {
            double change=0;
            if (code>=0) {
                if (code<S) change=b.qp[op.matrix].a[c][i][code];
            } else {
                #pragma unroll
                for (int k=0; k<S; ++k) change+=b.model->q[i][k]*a[k];
            }
            const int h=(c*S+i)*b.width;
            const double rest=b.model->pi[i]*y[h]*z[h];
            den+=a[i]*rest*r;
            g+=change*rest;
        }
        num+=b.model->rate[c]*g*r;
        shape+=b.model->dr[c]*g*r;
    }
    size_t offset=size_t(first+2*rowIndex())*b.width+j;
    b.raw[offset]=num/den;
    b.raw[offset+b.width]=shape/den;
}

// One warp per 64-site reduction, with the final sum explicitly ordered.
// Local and whole-tree derivatives use the same reduction as likelihoods.
template<int S>
__global__ void reduce(Batch<S> b, int scores, int rows, double *partial, double *delta) {
    int row=rowIndex(), lane=threadIdx.x%32;
    int start=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*group;
    if (start>=b.n || row>=rows) return;
    double sum=0;
    for (int h=start; h<start+group; h+=32) {
        int j=h+lane;
        double value=0;
        if (j<b.n) {
            value=b.raw[size_t(row)*b.width+j];
            if (row>0 && row<scores) {
                value-=b.raw[j];
                if (delta) delta[size_t(row-1)*b.width+j]=value;
            }
            value*=b.weights[b.pattern(j)];
        }
        #pragma unroll
        for (int t=0; t<32; t+=8) {
            double tile=0;
            #pragma unroll
            for (int i=0; i<8; ++i) tile+=__shfl_sync(0xffffffff,value,t+i);
            sum+=tile;
        }
    }
    if (!lane) partial[size_t(start/group)*rows+row]=sum;
}

__global__ void resample(const double *delta, const uint32_t *counts, int n, int reps,
                         double *sums, int rows) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if (r>=reps || rowIndex()>=rows) return;
    const double *row=delta+size_t(rowIndex())*n;
    double total=0;
    for (int j=0; j<n; ++j) total+=row[j]*counts[size_t(j)*reps+r];
    sums[size_t(rowIndex())*reps+r]=total;
}

template<class T> struct Workspace {
    std::unique_ptr<DeviceBuffer<T>> memory;
    T *reserve(size_t size) {
        if (!size) return nullptr;
        if (!memory || memory->size()<size) {
            memory.reset();
            memory.reset(new DeviceBuffer<T>(size));
        }
        return memory->data();
    }
    T *upload(CudaStream &stream, const std::vector<T> &v) {
        T *dst=reserve(v.size());
        if (dst) stream.upload(dst,v.data(),v.size());
        return dst;
    }
};
}

template<int S> struct Device<S>::State {
    CudaStream stream;
    Workspace<Matrix<S>> matrix, qp;
    Workspace<Send> sends;
    Workspace<Score> scores;
    Workspace<Derivative> derivatives;
    Workspace<double> clv, raw, partial, delta, sums;
    Workspace<uint32_t> counts;
    DeviceBuffer<Model<S>> model{1};
    DeviceBuffer<unsigned char> code;
    DeviceBuffer<int> weights;
    int unique, cachedStride=0, cachedWidth=0, cachedFixed=0, cachedSamples=0;
    size_t version=0, matrixVersion=0, capacity;
    State(size_t tips, int n) : code(tips*n), weights(n), unique(n) {
        size_t free,total;
        cudaCheck(cudaMemGetInfo(&free,&total));
        capacity=std::min(size_t(20)<<30,free/3);
    }
};

template<int S>
Device<S>::Device(const std::vector<std::vector<unsigned char>> &code, const std::vector<int> &weights)
        : state(new State(code.size(),int(weights.size()))) {
    State &s=*state;
    s.stream.upload(s.weights.data(),weights.data(),weights.size());
    for (size_t i=0; i<code.size(); ++i)
        s.stream.upload(s.code.data()+i*weights.size(),code[i].data(),weights.size());
    s.stream.wait();
}

template<int S> Device<S>::~Device()=default;

template<int S>
void Device<S>::evaluate(const Plan &plan, const Model<S> &model,
                         const std::vector<Matrix<S>> &matrix, const std::vector<Matrix<S>> &qp,
                         int stride, int samples, size_t version, double *partial, double *delta) {
    State &s=*state;
    auto &stream=s.stream;
    const int rows=plan.rows(), scores=int(plan.scores.size());
    const size_t perSite=size_t(plan.slots)*(4*S+4)+rows+(delta ? scores : 0);
    int blocks=std::max<size_t>(1,s.capacity/(perSite*sizeof(double)*group));
    int width=std::min(blocks,(samples+group-1)/group)*group;
    // A local fit can keep its compact boundary across several slabs.
    // All other slots are scratch. Pick the widest complete group that
    // fits both the padded boundary and one slab of scratch.
    const bool local=plan.branches!=0;
    int fixed=0;
    size_t retained=0;
    const bool walks=scores>1 && plan.scores[1].d>=0 && plan.prefix;
    if ((local || walks) && width<samples) {
        for (int w=width; w>=group; w-=group) {
            const size_t extra=size_t(plan.base)*(4*S+4)*w*((samples-1)/w);
            if ((perSite*w+extra)*sizeof(double)>s.capacity) continue;
            fixed=plan.base;
            width=w;
            retained=extra;
            break;
        }
    }
    size_t entries=size_t(plan.slots)*(4*S+4)*width+retained;
    const bool reuse=plan.prefix && s.version==version && stride==s.cachedStride &&
                     width==s.cachedWidth && fixed==s.cachedFixed && samples==s.cachedSamples &&
                     s.clv.memory && entries<=s.clv.memory->size();
    s.version=plan.prefix && (fixed || width>=samples) ? version : 0;
    s.cachedStride=stride;
    s.cachedWidth=width;
    s.cachedFixed=fixed;
    s.cachedSamples=samples;
    std::vector<int> depth(plan.slots);
    std::vector<std::vector<Send>> levels;
    for (int k=reuse ? plan.prefix : 0; k<int(plan.sends.size()); ++k) {
        const auto &op=plan.sends[k];
        int h=op.tip>=0 ? 0 : std::max(depth[op.a],op.b<0 ? 0 : depth[op.b]);
        if (h==int(levels.size())) levels.emplace_back();
        levels[h].push_back(op);
        depth[op.out]=h+1;
    }
    std::vector<Send> order;
    for (const auto &level : levels) order.insert(order.end(),level.begin(),level.end());
    const auto *work=s.sends.upload(stream,order);
    const auto *score=s.scores.upload(stream,plan.scores);
    const auto *deriv=s.derivatives.upload(stream,plan.gradients);
    stream.upload(s.model.data(),&model,1);
    // Tree matrices also survive a change of slab width or stride. Only
    // junction matrices can change within one generation.
    bool same=s.matrixVersion==version && s.matrix.memory && s.matrix.memory->size()>=matrix.size();
    s.matrixVersion=version;
    auto *mat=s.matrix.reserve(matrix.size());
    size_t start=same ? plan.matrices : 0;
    if (matrix.size()>start) stream.upload(mat+start,matrix.data()+start,matrix.size()-start);
    Matrix<S> *q=nullptr;
    if (deriv) {
        q=s.qp.reserve(qp.size());
        size_t first=local ? plan.matrices : 0;
        if (qp.size()>first) stream.upload(q+first,qp.data()+first,qp.size()-first);
    }
    double *arena=s.clv.reserve(entries);
    const size_t step=size_t(fixed)*(4*S+4)*width;
    Batch<S> b{0,width,0,stride,s.unique,s.code.data(),s.weights.data(),s.model.data(),
               mat,q,arena+step+retained,s.raw.reserve(size_t(rows)*width),arena,fixed};
    double *out=s.partial.reserve(size_t(width/group)*rows);
    double *d=delta ? s.delta.reserve(size_t(scores-1)*width) : nullptr;
    for (b.offset=0; b.offset<samples; b.offset+=width) {
        b.n=std::min(width,samples-b.offset);
        b.boundary=arena+step*(b.offset/width);
        int strips=(b.n+127)/128;
        auto op=work;
        for (const auto &level : levels) {
            propagate<<<grid(strips,level.size()),128,0,stream>>>(b,op,int(level.size()));
            op+=level.size();
        }
        likelihood<<<grid(strips,scores),128,0,stream>>>(b,score,scores);
        if (deriv)
            differentiate<<<grid(strips,plan.gradients.size()),128,0,stream>>>(b,deriv,scores,int(plan.gradients.size()));
        const int groups=(b.n+group-1)/group;
        reduce<<<grid((groups+3)/4,rows),128,0,stream>>>(b,scores,rows,out,d);
        cudaCheck(cudaGetLastError());
        stream.download(partial+size_t(b.offset/group)*rows,out,size_t(groups)*rows);
        if (delta)
            cudaCheck(cudaMemcpy2DAsync(delta+b.offset,sizeof(double)*s.unique,d,sizeof(double)*width,
                      sizeof(double)*b.n,scores-1,cudaMemcpyDeviceToHost,stream));
    }
    stream.wait();
}

template<int S>
void Device<S>::bootstrap(int splits, const double *delta, const uint32_t *weights,
                          int reps, double *sums) {
    State &s=*state;
    const int rows=2*splits;
    auto d=s.delta.reserve(size_t(rows)*s.unique);
    auto counts=s.counts.reserve(size_t(s.unique)*reps);
    auto out=s.sums.reserve(size_t(rows)*reps);
    if (delta) s.stream.upload(d,delta,size_t(rows)*s.unique);
    s.stream.upload(counts,weights,size_t(s.unique)*reps);
    resample<<<grid((reps+127)/128,rows),128,0,s.stream>>>(d,counts,s.unique,reps,out,rows);
    cudaCheck(cudaGetLastError());
    s.stream.download(sums,out,size_t(rows)*reps);
    s.stream.wait();
}

template class Device<4>;
template class Device<20>;
}
}
