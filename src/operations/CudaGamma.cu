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

// One block per branch and category. Divide once per (row, eigenmode),
// then reuse the rounded quotient for every column, as in Search::expand.
// Matrix products and the diagonal correction are left folds.
template<int S>
__global__ void expandMatrices(const Model<S> *model, const Spectrum<S> *spectra,
                               Matrix<S> *matrix, Matrix<S> *qp) {
    const int branch=blockIdx.x, c=blockIdx.y;
    __shared__ double f[S][S], p[S][S];
    for (int h=threadIdx.x; h<S*S; h+=blockDim.x) {
        const int i=h/S, k=h%S;
        f[i][k]=model->basis[i][k]*spectra[branch].e[c][k]/model->pi[i];
    }
    __syncthreads();
    for (int h=threadIdx.x; h<S*S; h+=blockDim.x) {
        const int i=h/S, j=h%S;
        double sum=0.;
        #pragma unroll
        for (int k=0; k<S; ++k) sum+=f[i][k]*model->basis[j][k];
        p[i][j]=sum;
    }
    __syncthreads();
    if (threadIdx.x<S) {
        const int i=threadIdx.x;
        double diag=1.;
        #pragma unroll
        for (int j=0; j<S; ++j) if (i!=j) diag-=p[i][j];
        p[i][i]=diag;
    }
    __syncthreads();
    for (int h=threadIdx.x; h<S*S; h+=blockDim.x) {
        const int i=h/S, j=h%S;
        matrix[branch].a[c][i][j]=p[i][j];
        if (qp && spectra[branch].tip) {
            double sum=0.;
            #pragma unroll
            for (int k=0; k<S; ++k) sum+=model->q[i][k]*p[k][j];
            qp[branch].a[c][i][j]=sum;
        }
    }
}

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

template<int S, bool column>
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
                if (code<S) {
                    if (column) {
                        // As in expandMatrices, but only for the observed
                        // column. This needs P and no separate QP bank.
                        #pragma unroll
                        for (int k=0; k<S; ++k)
                            change+=b.model->q[i][k]*b.matrix[op.matrix].a[c][k][code];
                    } else change=b.qp[op.matrix].a[c][i][code];
                }
            } else {
                #pragma unroll
                for (int k=0; k<S; ++k) change+=b.model->q[i][k]*a[k];
            }
            const int h=(c*S+i)*b.width;
            const double rest=b.model->pi[i]*y[h]*z[h];
            den+=x[h]*rest*r;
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
    // A short slab resumes the unfinished 64-pattern sum. Every
    // eight-wide tile is appended in order, including across launches.
    double sum=b.offset%group ? partial[row] : 0.;
    const int end=min(start+group,b.n);
    for (int h=start; h<end; h+=32) {
        int j=h+lane;
        double value=0;
        if (j<b.n) {
            value=b.raw[size_t(row)*b.width+j];
            if (row>0 && row<scores) {
                value-=b.raw[j];
                if (delta) delta[size_t(row-1)*b.unique+b.offset+j]=value;
            }
            value*=b.weights[b.pattern(j)];
        }
        {
            double tile=0.;
            #pragma unroll
            for (int k=0; k<lanes; ++k) tile+=__shfl_sync(0xffffffff,value,k,lanes);
            #pragma unroll
            for (int t=0; t<32; t+=lanes) {
                const double part=__shfl_sync(0xffffffff,tile,t);
                if (h+t<end) sum+=part;
            }
        }
    }
    if (!lane) partial[size_t(start/group)*rows+row]=sum;
}

// Match the host's left fold over complete groups. Only one value per
// score or derivative crosses PCIe, independent of alignment length.
__global__ void accumulate(const double *partial, int rows, int groups, double *totals) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=rows) return;
    double sum=totals[i];
    for (int g=0; g<groups; ++g) sum+=partial[size_t(g)*rows+i];
    totals[i]=sum;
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

// Topologically sort each walk by hop count, independent of the
// order of its priority queue. Only two successive frontiers are live.
// Keep raw likelihoods in frontier order and undo this permutation on
// the host, after all sites have been reduced in their original order.
struct Walks {
    std::vector<int> begin, index;
    std::vector<Score> scores;
    int slots;
    explicit Walks(const Plan &plan) : slots(plan.slots) {
        if (!plan.walks) return;
        const int n=int(plan.scores.size())-1;
        std::vector<int> depth(n);
        for (int i=0; i<n; ++i) {
            const int a=plan.sends[plan.prefix+i].a-plan.base;
            const int d=depth[i]=a<0 ? 0 : depth[a]+1;
            if (d==int(begin.size())) begin.push_back(0);
            ++begin[d];
        }
        const int width=*std::max_element(begin.begin(),begin.end());
        slots=plan.base+2*width;
        int first=0;
        for (int &size : begin) {
            const int count=size;
            size=first;
            first+=count;
        }
        index.resize(n);
        for (int i=0; i<n; ++i) index[begin[depth[i]]++]=i;
        begin.insert(begin.begin(),0);
        scores.push_back(plan.scores[0]);
        for (int i : index) scores.push_back(plan.scores[i+1]);
    }
    void append(const Plan &plan, std::vector<Send> &order) {
        std::vector<int> address(index.size());
        const int width=(slots-plan.base)/2;
        for (int d=0; d+1<int(begin.size()); ++d) {
            for (int j=begin[d]; j<begin[d+1]; ++j) {
                const int i=index[j];
                Send op=plan.sends[plan.prefix+i];
                if (op.a>=plan.base) op.a=address[op.a-plan.base];
                op.out=address[i]=plan.base+(d%2)*width+j-begin[d];
                scores[j+1].a=op.out;
                order.push_back(op);
            }
        }
    }
};

template<class T> struct Workspace {
    std::unique_ptr<DeviceBuffer<T>> memory;
    size_t required(size_t bytes) const { return std::max(bytes,memory ? memory->size()*sizeof(T) : 0); }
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
    Workspace<Spectrum<S>> spectrum;
    PrefixCache prefix;
    Workspace<Send> sends;
    Workspace<Score> scores;
    Workspace<Derivative> derivatives;
    Workspace<double> clv, raw, partial, delta, sums, totals;
    Workspace<uint32_t> counts;
    DeviceBuffer<Model<S>> model{1};
    DeviceBuffer<unsigned char> code;
    DeviceBuffer<int> weights;
    int unique, cachedStride=0, cachedWidth=0, cachedFixed=0, cachedSamples=0;
    size_t version=0, matrixVersion=0, capacity, arenaLimit;
    State(size_t tips, int n, size_t limit) : code(tips*n), weights(n), unique(n), arenaLimit(limit) {
        size_t free,total;
        cudaCheck(cudaMemGetInfo(&free,&total));
        capacity=free/6*5;
    }
};

template<int S>
Device<S>::Device(const std::vector<std::vector<unsigned char>> &code, const std::vector<int> &weights,
                  size_t limit)
        : state(new State(code.size(),int(weights.size()),limit)) {
    State &s=*state;
    s.stream.upload(s.weights.data(),weights.data(),weights.size());
    for (size_t i=0; i<code.size(); ++i)
        s.stream.upload(s.code.data()+i*weights.size(),code[i].data(),weights.size());
    s.stream.wait();
}

template<int S> Device<S>::~Device()=default;

template<int S>
bool Device<S>::evaluate(const Plan &plan, const Model<S> &model,
                         const std::vector<Matrix<S>> &matrix, const std::vector<Matrix<S>> &qp,
                         int stride, int samples, size_t version, double *totals, int contrasts,
                         const std::vector<Spectrum<S>> *spectra) {
    State &s=*state;
    auto &stream=s.stream;
    const int rows=plan.rows(), scores=int(plan.scores.size());
    // Reserve model and contrast storage before sizing the arena.
    // A high-water mark from a different plan must not pin its scratch.
    const size_t deltaSize=size_t(contrasts)*s.unique;
    const size_t matrices=spectra ? spectra->size() : matrix.size();
    const size_t spectralBytes=spectra ? matrices*sizeof(Spectrum<S>) : 0;
    const size_t control=plan.sends.size()*sizeof(Send)+plan.scores.size()*sizeof(Score)
                         +plan.gradients.size()*sizeof(Derivative)+size_t(rows)*sizeof(double);
    const size_t modelBytes=control+spectralBytes+matrices*sizeof(Matrix<S>)+deltaSize*sizeof(double);
    Walks walks(plan);
    const size_t perSite=size_t(walks.slots)*(4*S+4)+rows;
    auto bytes=[&](size_t w) {
        return (perSite*w+size_t(rows)*((w+group-1)/group))*sizeof(double);
    };
    // A large simultaneous fit can fit P and the entire dependency graph
    // for an eight-site slab, yet run out of space for the optional QP
    // table. Keep the plan on device in that case. Dense callers supply
    // their own derivative matrices and retain the original lookup path.
    const size_t derivatives=plan.gradients.empty() ? 0 : (spectra ? matrices : qp.size());
    const bool column=spectra && derivatives &&
        modelBytes+derivatives*sizeof(Matrix<S>)+bytes(lanes)>std::min(s.capacity,s.arenaLimit);
    const size_t qpSize=column ? 0 : derivatives;
    const size_t persistent=modelBytes+qpSize*sizeof(Matrix<S>);
    if (persistent+bytes(lanes)>s.capacity || bytes(lanes)>s.arenaLimit) return false;
    const size_t available=std::min(s.arenaLimit,s.capacity-persistent);
    int width=std::min<size_t>((samples+group-1)/group,available/bytes(group))*group;
    // A complete pass can end on a partial group. Pad only that last
    // group to the lane width if it lets the whole prefix stay resident.
    const int padded=(samples+lanes-1)/lanes*lanes;
    if (width<samples && bytes(padded)<=available) width=padded;
    if (!width) {
        width=group/2;
        while (width>lanes && bytes(width)>available) width/=2;
    }
    // A local fit can keep its compact boundary across several slabs.
    // All other slots are scratch. Pick the widest complete group that
    // fits both the padded boundary and one slab of scratch.
    const bool local=plan.branches!=0;
    int fixed=0;
    size_t retained=0;

    if (local && width<samples) {
        for (int w=width; w>=group; w-=group) {
            const size_t extra=size_t(plan.base)*(4*S+4)*w*((samples-1)/w);
            if (bytes(w)+extra*sizeof(double)>available) continue;
            fixed=plan.base;
            width=w;
            retained=extra;
            break;
        }
    }
    size_t entries=size_t(walks.slots)*(4*S+4)*width+retained;
    const size_t rawSize=size_t(rows)*width;
    const size_t partialSize=size_t((width+group-1)/group)*rows;
    if (control+s.spectrum.required(spectralBytes)+s.matrix.required(matrices*sizeof(Matrix<S>))+s.qp.required(qpSize*sizeof(Matrix<S>))
        +s.clv.required(entries*sizeof(double))+s.raw.required(rawSize*sizeof(double))
        +s.partial.required(partialSize*sizeof(double))+s.delta.required(deltaSize*sizeof(double))>s.capacity) {
        if (s.qp.required(0)>qpSize*sizeof(Matrix<S>)) s.qp.memory.reset();
        if (s.spectrum.required(0)>spectralBytes) s.spectrum.memory.reset();
        if (s.matrix.required(0)>matrices*sizeof(Matrix<S>)) s.matrix.memory.reset();
        if (s.clv.required(0)>entries*sizeof(double)) s.clv.memory.reset();
        if (s.raw.required(0)>rawSize*sizeof(double)) s.raw.memory.reset();
        if (s.partial.required(0)>partialSize*sizeof(double)) s.partial.memory.reset();
    }
    const bool sameArena=s.version && stride==s.cachedStride &&
                     width==s.cachedWidth && fixed==s.cachedFixed && samples==s.cachedSamples &&
                     s.clv.memory && entries<=s.clv.memory->size();
    const bool reuse=!plan.order && plan.prefix && s.version==version && sameArena;
    s.version=plan.prefix && (fixed || width>=samples) ? version : 0;
    if (s.version) s.prefix.update(plan,sameArena);
    s.cachedStride=stride;
    s.cachedWidth=width;
    s.cachedFixed=fixed;
    s.cachedSamples=samples;
    std::vector<int> depth(walks.slots);
    std::vector<std::vector<Send>> levels;
    const int endSend=plan.walks ? plan.prefix : int(plan.sends.size());
    for (int k=reuse ? plan.prefix : 0; k<endSend; ++k) {
        const auto &op=plan.sends[k];
        if (s.version && plan.order && k<plan.prefix && !s.prefix.dirty[op.out]) continue;
        int h=op.tip>=0 ? 0 : std::max(depth[op.a],op.b<0 ? 0 : depth[op.b]);
        if (h==int(levels.size())) levels.emplace_back();
        levels[h].push_back(op);
        depth[op.out]=h+1;
    }
    std::vector<Send> order;
    for (const auto &level : levels) order.insert(order.end(),level.begin(),level.end());
    if (plan.walks) walks.append(plan,order);
    const auto *work=s.sends.upload(stream,order);
    const auto *score=s.scores.upload(stream,plan.walks ? walks.scores : plan.scores);
    const auto *deriv=s.derivatives.upload(stream,plan.gradients);
    stream.upload(s.model.data(),&model,1);
    // Tree matrices also survive a change of slab width or stride. Only
    // junction matrices can change within one generation.
    const bool same=s.matrixVersion==version && s.matrix.memory && s.matrix.memory->size()>=matrices;
    s.matrixVersion=version;
    auto *mat=s.matrix.reserve(matrices);
    auto *q=s.qp.reserve(qpSize);
    const size_t start=same && !(spectra && deriv && !local) ? plan.matrices : 0;
    if (spectra) {
        if (matrices>start) {
            auto *e=s.spectrum.reserve(matrices-start);
            stream.upload(e,spectra->data()+start,matrices-start);
            expandMatrices<<<dim3(matrices-start,4),S==4 ? 32 : 128,0,stream>>>(
                s.model.data(),e,mat+start,q ? q+start : nullptr);
        }
    } else {
        if (matrices>start) stream.upload(mat+start,matrix.data()+start,matrices-start);
        const size_t first=local ? plan.matrices : 0;
        if (qpSize>first) stream.upload(q+first,qp.data()+first,qpSize-first);
    }
    double *arena=s.clv.reserve(entries);
    const size_t step=size_t(fixed)*(4*S+4)*width;
    Batch<S> b{0,width,0,stride,s.unique,s.code.data(),s.weights.data(),s.model.data(),
               mat,q,arena+step+retained,s.raw.reserve(rawSize),arena,fixed};
    double *out=s.partial.reserve(partialSize);
    double *d=s.delta.reserve(deltaSize);
    double *sum=s.totals.reserve(rows);
    cudaCheck(cudaMemsetAsync(sum,0,rows*sizeof(double),stream));
    for (b.offset=0; b.offset<samples; b.offset+=width) {
        b.n=std::min(width,samples-b.offset);
        b.boundary=arena+step*(b.offset/width);
        int strips=(b.n+127)/128;
        auto op=work;
        for (const auto &level : levels) {
            propagate<<<grid(strips,level.size()),128,0,stream>>>(b,op,int(level.size()));
            op+=level.size();
        }
        const int initial=plan.walks ? 1 : scores;
        likelihood<<<grid(strips,initial),128,0,stream>>>(b,score,initial);
        for (int i=1; i<int(walks.begin.size()); ++i) {
            const int first=walks.begin[i-1], count=walks.begin[i]-first;
            propagate<<<grid(strips,count),128,0,stream>>>(b,op+first,count);
            Batch<S> layer=b;
            layer.raw+=size_t(first+1)*b.width;
            likelihood<<<grid(strips,count),128,0,stream>>>(layer,score+first+1,count);
        }
        if (deriv) {
            const int count=int(plan.gradients.size());
            const auto launch=grid(strips,count);
            if (column) differentiate<S,true><<<launch,128,0,stream>>>(b,deriv,scores,count);
            else differentiate<S,false><<<launch,128,0,stream>>>(b,deriv,scores,count);
        }
        const int groups=(b.n+group-1)/group;
        reduce<<<grid((groups+3)/4,rows),128,0,stream>>>(b,scores,rows,out,d);
        cudaCheck(cudaGetLastError());
        const int end=b.offset+b.n;
        if (end%group==0 || end==samples)
            accumulate<<<(rows+127)/128,128,0,stream>>>(out,rows,groups,sum);
    }
    stream.download(totals,sum,rows);
    stream.wait();
    if (plan.walks) {
        std::vector<double> ordered(totals+1,totals+rows);
        for (int i=0; i<int(walks.index.size()); ++i) totals[1+walks.index[i]]=ordered[i];
    }
    return true;
}

template<int S>
int Device<S>::splitCapacity() const {
    // One directional prefix, the incumbent and a pair of alternative
    // sends and scores per split. Allow room for the narrowest slab.
    const size_t tips=state->code.size()/state->unique;
    const size_t send=sizeof(Send)+lanes*(4*S+4)*sizeof(double);
    const size_t score=sizeof(Score)+(lanes+2)*sizeof(double);
    const size_t prefix=(2*tips-3)*sizeof(Matrix<S>)+3*(tips-2)*send+score;
    const size_t pair=2*(send+score+state->unique*sizeof(double));
    if (prefix>=state->capacity) return 0;
    return int(std::min(tips-3,std::min(state->capacity/4,state->capacity-prefix)/pair));
}

template<int S>
const double *Device<S>::contrasts() const { return state->delta.memory->data(); }

template<int S>
void Device<S>::bootstrap(int splits, const uint32_t *weights, int reps, double *sums) {
    State &s=*state;
    const int rows=2*splits;
    auto d=contrasts();
    auto counts=s.counts.reserve(size_t(s.unique)*reps);
    auto out=s.sums.reserve(size_t(rows)*reps);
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
