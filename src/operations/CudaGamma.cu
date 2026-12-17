#include "CudaGamma.h"
#include "CudaMemory.cuh"
#include "DeterministicMath.h"
#include <algorithm>
#include <cstring>
#include <vector>

namespace veryfasttree {
namespace g4 {
namespace {
struct TipRef { int tip, matrix; };

// Each warp handles adjacent sites. Components and the common scaling
// exponent are planes, so all accesses within a plane are coalesced.
template<int S> struct Batch {
    int offset, width, n, stride, unique;
    const unsigned char *codes;
    const int *weights;
    const Model<S> *model;
    const Matrix<S> *matrix, *qp;
    const TipRef *tips;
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
    const int row=rowIndex();
    if (row>=count) return;
    const Send op=work[row];
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int w=b.width;
    if (op.matrix<0) {
        if (j>=b.n) return;
        double *out=b.clv(op.out,j);
        const double *x=op.a>=0 ? b.clv(op.a,j) : nullptr;
        const double *y=op.b>=0 ? b.clv(op.b,j) : nullptr;
        const TipRef ta=op.a<-1 ? b.tips[-op.a-2] : TipRef{-1,-1};
        const TipRef tb=op.b<-1 ? b.tips[-op.b-2] : TipRef{-1,-1};
        const int ca=op.a<-1 ? b.tip(ta.tip,j) : -1;
        const int cb=op.b<-1 ? b.tip(tb.tip,j) : -1;
        for (int c=0; c<4; ++c) {
            for (int i=0; i<S; ++i) {
                const int h=(c*S+i)*w;
                const double vx=x ? x[h] : (ca<S ? b.matrix[ta.matrix].a[c][i][ca] : 1.0);
                const double vy=y ? y[h] : (cb<S ? b.matrix[tb.matrix].a[c][i][cb] : 1.0);
                out[h]=vx*vy;
            }
            const int eh=(4*S+c)*w;
            out[eh]=(x ? x[eh] : 0.0)+(y ? y[eh] : 0.0);
        }
        return;
    }
    __shared__ Matrix<S> p;
    for (int k=threadIdx.x; k<4*S*S; k+=blockDim.x)
        p.a[k/(S*S)][k/S%S][k%S]=b.matrix[op.matrix].a[k/(S*S)][k/S%S][k%S];
    __syncthreads();
    if (j>=b.n) return;
    double *out=b.clv(op.out,j);
    const double *x=op.a>=0 ? b.clv(op.a,j) : nullptr;
    const double *y=op.b>=0 ? b.clv(op.b,j) : nullptr;
    const TipRef ta=op.a<-1 ? b.tips[-op.a-2] : TipRef{-1,-1};
    const TipRef tb=op.b<-1 ? b.tips[-op.b-2] : TipRef{-1,-1};
    const int ca=op.a<-1 ? b.tip(ta.tip,j) : -1;
    const int cb=op.b<-1 ? b.tip(tb.tip,j) : -1;
    for (int c=0; c<4; ++c) {
        double hi=0;
        double v[S], u[S];
        #pragma unroll
        for (int k=0; k<S; ++k) {
            const double vx=x ? x[(c*S+k)*w] : (ca<S ? b.matrix[ta.matrix].a[c][k][ca] : 1.0);
            const double vy=op.b==-1 ? 1.0 : (y ? y[(c*S+k)*w] : (cb<S ? b.matrix[tb.matrix].a[c][k][cb] : 1.0));
            v[k]=vx*vy;
        }
        #pragma unroll
        for (int i=0; i<S; ++i) {
            double sum=0;
            #pragma unroll
            for (int k=0; k<S; ++k) sum+=p.a[c][i][k]*v[k];
            u[i]=sum;
            hi=fmax(hi,sum);
        }
        const int e=shifts(hi);
        const double sc=e ? scale(e) : 1.0;
        #pragma unroll
        for (int i=0; i<S; ++i) out[(c*S+i)*w]=e ? u[i]*sc : u[i];
        const int h=(4*S+c)*w;
        out[h]=(x ? x[h] : 0.0)+(y ? y[h] : 0.0)+e;
    }
}

template<int S>
__global__ void likelihood(Batch<S> b, const Score *scores, int count) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int row=rowIndex();
    if (j>=b.n || row>=count) return;
    const Score op=scores[row];
    const int slots[4]={op.a,op.b,op.c,op.d};
    const double *ptrs[4];
    TipRef tr[4];
    int codes[4];
    #pragma unroll
    for (int m=0; m<4; ++m) {
        const int sl=slots[m];
        ptrs[m]=sl>=0 ? b.clv(sl,j) : nullptr;
        if (sl<-1) {
            tr[m]=b.tips[-sl-2];
            codes[m]=b.tip(tr[m].tip,j);
        } else {
            tr[m]={-1,-1};
            codes[m]=-1;
        }
    }
    int exp[4];
    #pragma unroll
    for (int c=0; c<4; ++c) {
        const int h=(4*S+c)*b.width;
        exp[c]=int((ptrs[0] ? ptrs[0][h] : 0.0)+(ptrs[1] ? ptrs[1][h] : 0.0)+
                   (ptrs[2] ? ptrs[2][h] : 0.0)+(ptrs[3] ? ptrs[3][h] : 0.0));
    }
    const int common=min(min(exp[0],exp[1]),min(exp[2],exp[3]));
    double sum=0;
    for (int c=0; c<4; ++c) {
        const double r=scale(common-exp[c]);
        for (int i=0; i<S; ++i) {
            const int h=(c*S+i)*b.width;
            const double v0=ptrs[0] ? ptrs[0][h] : (codes[0]<S ? b.matrix[tr[0].matrix].a[c][i][codes[0]] : 1.0);
            const double v1=ptrs[1] ? ptrs[1][h] : (codes[1]<S ? b.matrix[tr[1].matrix].a[c][i][codes[1]] : 1.0);
            const double v2=ptrs[2] ? ptrs[2][h] : (codes[2]<S ? b.matrix[tr[2].matrix].a[c][i][codes[2]] : 1.0);
            const double v3=slots[3]==-1 ? 1.0 : (ptrs[3] ? ptrs[3][h] : (codes[3]<S ? b.matrix[tr[3].matrix].a[c][i][codes[3]] : 1.0));
            sum+=b.model->pi[i]*v0*v1*v2*v3*r;
        }
    }
    b.raw[size_t(row)*b.width+j]=deterministic_log(.25*sum)-logScale*common;
}

template<int S>
__global__ void walkStep(Batch<S> b, const Send *work, const Score *scores, int rawFirst, int count) {
    const int row=rowIndex();
    if (row>=count) return;
    const Send op=work[row];
    __shared__ Matrix<S> p;
    for (int k=threadIdx.x; k<4*S*S; k+=blockDim.x)
        p.a[k/(S*S)][k/S%S][k%S]=b.matrix[op.matrix].a[k/(S*S)][k/S%S][k%S];
    __syncthreads();
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=b.n) return;
    const double *xa=op.a>=0 ? b.clv(op.a,j) : nullptr;
    const double *xb=op.b>=0 ? b.clv(op.b,j) : nullptr;
    const TipRef ta=op.a<-1 ? b.tips[-op.a-2] : TipRef{-1,-1};
    const TipRef tb=op.b<-1 ? b.tips[-op.b-2] : TipRef{-1,-1};
    const int ca=op.a<-1 ? b.tip(ta.tip,j) : -1;
    const int cb=op.b<-1 ? b.tip(tb.tip,j) : -1;
    double *out=b.clv(op.out,j);
    const int w=b.width;
    int e0=0, e1=0, e2=0, e3=0;
    for (int c=0; c<4; ++c) {
        double hi=0;
        double v[S];
        #pragma unroll
        for (int k=0; k<S; ++k) {
            const double vx=xa ? xa[(c*S+k)*w] : (ca<S ? b.matrix[ta.matrix].a[c][k][ca] : 1.0);
            const double vy=op.b==-1 ? 1.0 : (xb ? xb[(c*S+k)*w] : (cb<S ? b.matrix[tb.matrix].a[c][k][cb] : 1.0));
            v[k]=vx*vy;
        }
        double uc[S];
        #pragma unroll
        for (int i=0; i<S; ++i) {
            double sum=0;
            #pragma unroll
            for (int k=0; k<S; ++k) sum+=p.a[c][i][k]*v[k];
            uc[i]=sum;
            hi=fmax(hi,sum);
        }
        const int e=shifts(hi);
        if (e) {
            const double sc=scale(e);
            #pragma unroll
            for (int i=0; i<S; ++i) uc[i]*=sc;
        }
        const int h=(4*S+c)*w;
        const double eh=(xa ? xa[h] : 0.0)+(xb ? xb[h] : 0.0)+e;
        if (c==0) e0=int(eh);
        else if (c==1) e1=int(eh);
        else if (c==2) e2=int(eh);
        else e3=int(eh);
        #pragma unroll
        for (int i=0; i<S; ++i) out[(c*S+i)*w]=uc[i];
        out[h]=eh;
    }
    const Score sc=scores[row];
    const int slots[3]={sc.b,sc.c,sc.d};
    const double *ptrs[3];
    TipRef tr[3];
    int codes[3];
    #pragma unroll
    for (int m=0; m<3; ++m) {
        const int sl=slots[m];
        ptrs[m]=sl>=0 ? b.clv(sl,j) : nullptr;
        if (sl<-1) {
            tr[m]=b.tips[-sl-2];
            codes[m]=b.tip(tr[m].tip,j);
        } else {
            tr[m]={-1,-1};
            codes[m]=-1;
        }
    }
    const int h0=(4*S+0)*w, h1=(4*S+1)*w, h2=(4*S+2)*w, h3=(4*S+3)*w;
    const int x0=int(double(e0)+(ptrs[0] ? ptrs[0][h0] : 0.0)+(ptrs[1] ? ptrs[1][h0] : 0.0)+(ptrs[2] ? ptrs[2][h0] : 0.0));
    const int x1=int(double(e1)+(ptrs[0] ? ptrs[0][h1] : 0.0)+(ptrs[1] ? ptrs[1][h1] : 0.0)+(ptrs[2] ? ptrs[2][h1] : 0.0));
    const int x2=int(double(e2)+(ptrs[0] ? ptrs[0][h2] : 0.0)+(ptrs[1] ? ptrs[1][h2] : 0.0)+(ptrs[2] ? ptrs[2][h2] : 0.0));
    const int x3=int(double(e3)+(ptrs[0] ? ptrs[0][h3] : 0.0)+(ptrs[1] ? ptrs[1][h3] : 0.0)+(ptrs[2] ? ptrs[2][h3] : 0.0));
    const int common=min(min(x0,x1),min(x2,x3));
    double sum=0;
    for (int c=0; c<4; ++c) {
        const int ec=c==0 ? x0 : (c==1 ? x1 : (c==2 ? x2 : x3));
        const double r=scale(common-ec);
        for (int i=0; i<S; ++i) {
            const int h=(c*S+i)*w;
            const double v1=ptrs[0] ? ptrs[0][h] : (codes[0]<S ? b.matrix[tr[0].matrix].a[c][i][codes[0]] : 1.0);
            const double v2=ptrs[1] ? ptrs[1][h] : (codes[1]<S ? b.matrix[tr[1].matrix].a[c][i][codes[1]] : 1.0);
            const double v3=slots[2]==-1 ? 1.0 : (ptrs[2] ? ptrs[2][h] : (codes[2]<S ? b.matrix[tr[2].matrix].a[c][i][codes[2]] : 1.0));
            sum+=b.model->pi[i]*out[h]*v1*v2*v3*r;
        }
    }
    b.raw[size_t(rawFirst+row)*w+j]=deterministic_log(.25*sum)-logScale*common;
}

template<int S, bool column>
__global__ void differentiate(Batch<S> b, const Derivative *ops, int first, int count) {
    const int row=rowIndex();
    if (row>=count) return;
    const Derivative op=ops[row];
    __shared__ double sq[S][S];
    __shared__ double spi[S], srate[4], sdr[4];
    __shared__ Matrix<S> smat;
    for (int k=threadIdx.x; k<S*S; k+=blockDim.x)
        sq[k/S][k%S]=b.model->q[k/S][k%S];
    if (threadIdx.x<S) spi[threadIdx.x]=b.model->pi[threadIdx.x];
    if (threadIdx.x<4) {
        srate[threadIdx.x]=b.model->rate[threadIdx.x];
        sdr[threadIdx.x]=b.model->dr[threadIdx.x];
    }
    if (op.tip>=0) {
        const Matrix<S> &src=column ? b.matrix[op.matrix] : b.qp[op.matrix];
        for (int k=threadIdx.x; k<4*S*S; k+=blockDim.x)
            smat.a[k/(S*S)][k/S%S][k%S]=src.a[k/(S*S)][k/S%S][k%S];
    }
    __syncthreads();
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=b.n) return;
    const double *x=op.a>=0 ? b.clv(op.a,j) : nullptr;
    const double *y=op.b>=0 ? b.clv(op.b,j) : nullptr;
    const double *z=op.c>=0 ? b.clv(op.c,j) : nullptr;
    const TipRef ta=op.a<-1 ? b.tips[-op.a-2] : TipRef{-1,-1};
    const TipRef tb=op.b<-1 ? b.tips[-op.b-2] : TipRef{-1,-1};
    const TipRef tc=op.c<-1 ? b.tips[-op.c-2] : TipRef{-1,-1};
    const int ca=op.a<-1 ? b.tip(ta.tip,j) : -1;
    const int cb=op.b<-1 ? b.tip(tb.tip,j) : -1;
    const int cc=op.c<-1 ? b.tip(tc.tip,j) : -1;
    const int code=op.tip<0 ? -1 : b.tip(op.tip,j);
    int exp[4];
    #pragma unroll
    for (int c=0; c<4; ++c) {
        const int h=(4*S+c)*b.width;
        exp[c]=int((x ? x[h] : 0.0)+(y ? y[h] : 0.0)+(z ? z[h] : 0.0));
    }
    const int common=min(min(exp[0],exp[1]),min(exp[2],exp[3]));
    double den=0, num=0, shape=0;
    for (int c=0; c<4; ++c) {
        const double r=scale(common-exp[c]);
        double a[S];
        #pragma unroll
        for (int k=0; k<S; ++k)
            a[k]=x ? x[(c*S+k)*b.width] : (ca<S ? b.matrix[ta.matrix].a[c][k][ca] : 1.0);
        double g=0;
        #pragma unroll 4
        for (int i=0; i<S; ++i) {
            double change=0;
            if (code>=0) {
                if (code<S) {
                    if (column) {
                        #pragma unroll
                        for (int k=0; k<S; ++k)
                            change+=sq[i][k]*smat.a[c][k][code];
                    } else change=smat.a[c][i][code];
                }
            } else {
                #pragma unroll
                for (int k=0; k<S; ++k) change+=sq[i][k]*a[k];
            }
            const int h=(c*S+i)*b.width;
            const double vx=x ? x[h] : (ca<S ? b.matrix[ta.matrix].a[c][i][ca] : 1.0);
            const double vy=y ? y[h] : (cb<S ? b.matrix[tb.matrix].a[c][i][cb] : 1.0);
            const double vz=z ? z[h] : (cc<S ? b.matrix[tc.matrix].a[c][i][cc] : 1.0);
            const double rest=spi[i]*vy*vz;
            den+=vx*rest*r;
            g+=change*rest;
        }
        num+=srate[c]*g*r;
        shape+=sdr[c]*g*r;
    }
    const size_t offset=size_t(first+2*row)*b.width+j;
    b.raw[offset]=num/den;
    b.raw[offset+b.width]=shape/den;
}

// One warp per 64-site reduction, with the final sum explicitly ordered.
// Local and whole-tree derivatives use the same reduction as likelihoods.
template<int S>
__global__ void reduce(Batch<S> b, int scores, int rows, double *partial, double *delta, int firstRow=0) {
    int r=rowIndex(), lane=threadIdx.x%32;
    int start=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*group;
    if (start>=b.n || r>=rows) return;
    const int row=firstRow+r;
    // A short slab resumes the unfinished 64-pattern sum. Every
    // eight-wide tile is appended in order, including across launches.
    double sum=b.offset%group ? partial[r] : 0.;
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
    if (!lane) partial[size_t(start/group)*rows+r]=sum;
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

constexpr int walkChunkTarget = 65536;

// Topologically sort each walk by hop count, independent of the
// order of its priority queue. Only two successive frontiers are live.
// Partition massive walk forests into independent chunks so the scratch
// frontier and raw score table never collapse the site slab width.
struct Walks {
    struct Chunk {
        std::vector<int> begin;
        int walkOffset=0, count=0, frontierWidth=0;
    };
    std::vector<Chunk> chunks;
    std::vector<int> index;
    std::vector<Score> scores;
    int slots, maxRows;

    Walks(const Plan &plan, int compactBase, int compactSlots, bool allowChunk)
        : slots(compactSlots), maxRows(plan.rows()) {
        if (!plan.walks) return;
        const int n=int(plan.scores.size())-1;
        scores.push_back(plan.scores[0]);
        if (n<=0) {
            Chunk empty;
            empty.begin.push_back(0);
            chunks.push_back(std::move(empty));
            slots=compactBase;
            maxRows=1;
            return;
        }
        bool crossB=false;
        std::vector<int> rootOf(n);
        for (int i=0; i<n; ++i) {
            const int a=plan.sends[plan.prefix+i].a-plan.base;
            const int b=plan.sends[plan.prefix+i].b-plan.base;
            if (b>=0) crossB=true;
            rootOf[i]=a<0 ? i : rootOf[a];
        }
        std::vector<std::vector<int>> groups;
        if (!allowChunk || crossB || n<=walkChunkTarget) {
            groups.emplace_back(n);
            for (int i=0; i<n; ++i) groups[0][i]=i;
        } else {
            std::vector<int> rootToTree(n,-1);
            std::vector<std::vector<int>> trees;
            for (int i=0; i<n; ++i) {
                const int r=rootOf[i];
                if (rootToTree[r]<0) {
                    rootToTree[r]=int(trees.size());
                    trees.emplace_back();
                }
                trees[rootToTree[r]].push_back(i);
            }
            for (const auto &t : trees) {
                if (groups.empty() || (!groups.back().empty() && int(groups.back().size()+t.size())>walkChunkTarget))
                    groups.emplace_back();
                groups.back().insert(groups.back().end(),t.begin(),t.end());
            }
        }
        int maxFrontier=0, maxChunkCount=0;
        index.reserve(n);
        scores.reserve(n+1);
        std::vector<int> localPos(n,-1);
        for (const auto &grp : groups) {
            const int m=int(grp.size());
            Chunk ch;
            ch.walkOffset=int(index.size());
            ch.count=m;
            std::vector<int> depth(m);
            for (int u=0; u<m; ++u) localPos[grp[u]]=u;
            for (int u=0; u<m; ++u) {
                const int i=grp[u];
                const int a=plan.sends[plan.prefix+i].a-plan.base;
                const int b=plan.sends[plan.prefix+i].b-plan.base;
                const int da=a<0 ? 0 : depth[localPos[a]]+1;
                const int db=b<0 ? 0 : depth[localPos[b]]+1;
                const int d=depth[u]=std::max(da,db);
                if (d==int(ch.begin.size())) ch.begin.push_back(0);
                ++ch.begin[d];
            }
            for (int w : ch.begin) ch.frontierWidth=std::max(ch.frontierWidth,w);
            maxFrontier=std::max(maxFrontier,ch.frontierWidth);
            maxChunkCount=std::max(maxChunkCount,m);
            int first=0;
            for (int &sz : ch.begin) {
                const int cnt=sz;
                sz=first;
                first+=cnt;
            }
            std::vector<int> sorted(m);
            for (int u=0; u<m; ++u) sorted[ch.begin[depth[u]]++]=grp[u];
            ch.begin.insert(ch.begin.begin(),0);
            for (int i : sorted) {
                index.push_back(i);
                scores.push_back(plan.scores[i+1]);
            }
            chunks.push_back(std::move(ch));
        }
        slots=compactBase+2*maxFrontier;
        maxRows=1+maxChunkCount;
    }

    void append(const Plan &plan, int compactBase, const std::vector<int> &slotMap,
                std::vector<Send> &order) {
        std::vector<int> address(index.size(),-1);
        for (const auto &ch : chunks) {
            for (int d=0; d+1<int(ch.begin.size()); ++d) {
                for (int j=ch.begin[d]; j<ch.begin[d+1]; ++j) {
                    const int globalJ=ch.walkOffset+j;
                    const int i=index[globalJ];
                    Send op=plan.sends[plan.prefix+i];
                    op.a=op.a>=plan.base ? address[op.a-plan.base] : slotMap[op.a];
                    op.b=op.b<0 ? -1 : (op.b>=plan.base ? address[op.b-plan.base] : slotMap[op.b]);
                    op.out=address[i]=compactBase+(d%2)*ch.frontierWidth+(j-ch.begin[d]);
                    auto &sc=scores[1+globalJ];
                    sc.a=op.out;
                    sc.b=slotMap[sc.b];
                    sc.c=slotMap[sc.c];
                    sc.d=sc.d<0 ? -1 : slotMap[sc.d];
                    order.push_back(op);
                }
            }
        }
        auto &root=scores[0];
        root.a=slotMap[root.a];
        root.b=slotMap[root.b];
        root.c=slotMap[root.c];
        root.d=root.d<0 ? -1 : slotMap[root.d];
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
    Workspace<TipRef> tips;
    Workspace<double> clv, raw, partial, delta, sums, totals;
    Workspace<uint32_t> counts;
    DeviceBuffer<Model<S>> model{1};
    DeviceBuffer<unsigned char> code;
    DeviceBuffer<int> weights;
    std::vector<int> baseMap;
    int unique, cachedStride=0, cachedWidth=0, cachedFixed=0, cachedCompactBase=0, cachedSamples=0;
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
    const size_t n=weights.size(), tips=code.size();
    s.stream.upload(s.weights.data(),weights.data(),n);
    if (tips && n) {
        const size_t chunkRows=std::min(tips,std::max<size_t>(1,(32ULL<<20)/n));
        std::vector<unsigned char> packed(chunkRows*n);
        for (size_t first=0; first<tips; first+=chunkRows) {
            const size_t count=std::min(chunkRows,tips-first);
            for (size_t r=0; r<count; ++r)
                std::memcpy(packed.data()+r*n,code[first+r].data(),n);
            s.stream.upload(s.code.data()+first*n,packed.data(),count*n);
            s.stream.wait();
        }
    } else {
        s.stream.wait();
    }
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
    const int endSend=plan.walks ? plan.prefix : int(plan.sends.size());
    std::vector<int> tipIndex(plan.slots,-1);
    std::vector<TipRef> tipRefs;
    tipRefs.reserve(endSend);
    int tipBaseCount=0;
    for (int k=0; k<endSend; ++k) {
        const auto &op=plan.sends[k];
        if (op.matrix>=0 && op.tip>=0) {
            tipIndex[op.out]=-(int(tipRefs.size())+2);
            tipRefs.push_back({op.tip,op.matrix});
            if (op.out<plan.base) ++tipBaseCount;
        }
    }
    const int compactBase=plan.base-tipBaseCount;
    int compactSlots=compactBase;
    for (int sl=plan.base; sl<plan.slots; ++sl)
        if (tipIndex[sl]==-1) ++compactSlots;

    // Reserve model and contrast storage before sizing the arena.
    // A high-water mark from a different plan must not pin its scratch.
    const size_t deltaSize=size_t(contrasts)*s.unique;
    const size_t matrices=spectra ? spectra->size() : matrix.size();
    const size_t spectralBytes=spectra ? matrices*sizeof(Spectrum<S>) : 0;
    const size_t tipBytes=tipRefs.size()*sizeof(TipRef);
    const size_t control=(plan.sends.size()-tipRefs.size())*sizeof(Send)+plan.scores.size()*sizeof(Score)
                         +plan.gradients.size()*sizeof(Derivative)+tipBytes+size_t(rows)*sizeof(double);
    const size_t modelBytes=control+spectralBytes+matrices*sizeof(Matrix<S>)+deltaSize*sizeof(double);
    Walks walks(plan,compactBase,compactSlots,contrasts==0 && plan.gradients.empty());
    auto activeRows=[&]() { return size_t(walks.maxRows); };
    auto bytes=[&](size_t w) {
        const size_t perSite=size_t(walks.slots)*(4*S+4)+activeRows();
        return (perSite*w+activeRows()*((w+group-1)/group))*sizeof(double);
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
    auto pickWidth=[&]() {
        int w=std::min<size_t>((samples+group-1)/group,available/bytes(group))*group;
        const int padded=(samples+lanes-1)/lanes*lanes;
        if (w<samples && bytes(padded)<=available) w=padded;
        if (!w) {
            w=group/2;
            while (w>lanes && bytes(w)>available) w/=2;
        }
        return w;
    };
    int width=pickWidth();
    if (walks.chunks.size()>1 && width<group && width<samples) {
        walks=Walks(plan,compactBase,compactSlots,false);
        if (persistent+bytes(lanes)>s.capacity || bytes(lanes)>s.arenaLimit) return false;
        width=pickWidth();
    }
    // A local fit can keep its compact boundary across several slabs.
    // All other slots are scratch. Pick the widest complete group that
    // fits both the padded boundary and one slab of scratch.
    const bool local=plan.branches!=0;
    int fixed=0;
    size_t retained=0;

    if (local && width<samples) {
        for (int w=width; w>=group; w-=group) {
            const size_t extra=size_t(compactBase)*(4*S+4)*w*((samples-1)/w);
            if (bytes(w)+extra*sizeof(double)>available) continue;
            fixed=compactBase;
            width=w;
            retained=extra;
            break;
        }
    }
    size_t entries=size_t(walks.slots)*(4*S+4)*width+retained;
    const size_t rawSize=activeRows()*width;
    const size_t partialSize=size_t((width+group-1)/group)*activeRows();
    if (control+s.tips.required(tipBytes)+s.spectrum.required(spectralBytes)+s.matrix.required(matrices*sizeof(Matrix<S>))+s.qp.required(qpSize*sizeof(Matrix<S>))
        +s.clv.required(entries*sizeof(double))+s.raw.required(rawSize*sizeof(double))
        +s.partial.required(partialSize*sizeof(double))+s.delta.required(deltaSize*sizeof(double))>s.capacity) {
        if (s.tips.required(0)>tipBytes) s.tips.memory.reset();
        if (s.qp.required(0)>qpSize*sizeof(Matrix<S>)) s.qp.memory.reset();
        if (s.spectrum.required(0)>spectralBytes) s.spectrum.memory.reset();
        if (s.matrix.required(0)>matrices*sizeof(Matrix<S>)) s.matrix.memory.reset();
        if (s.clv.required(0)>entries*sizeof(double)) s.clv.memory.reset();
        if (s.raw.required(0)>rawSize*sizeof(double)) s.raw.memory.reset();
        if (s.partial.required(0)>partialSize*sizeof(double)) s.partial.memory.reset();
    }
    const bool sameArena=s.version && stride==s.cachedStride &&
                     width==s.cachedWidth && fixed==s.cachedFixed &&
                     compactBase==s.cachedCompactBase && int(s.baseMap.size())==plan.base &&
                     samples==s.cachedSamples &&
                     (entries==0 || (s.clv.memory && entries<=s.clv.memory->size()));
    const bool reuse=!plan.order && plan.prefix && s.version==version && sameArena;
    s.version=plan.prefix && ((local && width<samples ? fixed>0 || compactBase==0 : false) || width>=samples) ? version : 0;
    if (s.version) s.prefix.update(plan,sameArena);
    s.cachedStride=stride;
    s.cachedWidth=width;
    s.cachedFixed=fixed;
    s.cachedCompactBase=compactBase;
    s.cachedSamples=samples;

    std::vector<int> slotMap=tipIndex;
    if (sameArena) {
        std::vector<int> freed;
        for (int sl=0; sl<plan.base; ++sl) {
            if (slotMap[sl]<-1 && s.baseMap[sl]>=0) {
                freed.push_back(s.baseMap[sl]);
                s.baseMap[sl]=-1;
            }
        }
        for (int sl=0; sl<plan.base; ++sl) {
            if (slotMap[sl]==-1) {
                if (s.baseMap[sl]<0) {
                    s.baseMap[sl]=freed.back();
                    freed.pop_back();
                }
                slotMap[sl]=s.baseMap[sl];
            }
        }
    } else {
        s.baseMap.assign(plan.base,-1);
        int nextBase=0;
        for (int sl=0; sl<plan.base; ++sl) {
            if (slotMap[sl]==-1) {
                s.baseMap[sl]=nextBase;
                slotMap[sl]=nextBase++;
            }
        }
    }
    int nextSlot=compactBase;
    for (int sl=plan.base; sl<plan.slots; ++sl)
        if (slotMap[sl]==-1) slotMap[sl]=nextSlot++;

    std::vector<int> depth(walks.slots,0);
    std::vector<std::vector<Send>> levels;
    for (int k=reuse ? plan.prefix : 0; k<endSend; ++k) {
        const auto &rawOp=plan.sends[k];
        if (rawOp.matrix>=0 && rawOp.tip>=0) continue;
        if (s.version && plan.order && k<plan.prefix && !s.prefix.dirty[rawOp.out]) continue;
        Send op=rawOp;
        op.out=slotMap[op.out];
        op.a=slotMap[op.a];
        op.b=op.b<0 ? -1 : slotMap[op.b];
        const int da=op.a>=0 ? depth[op.a] : 0;
        const int db=op.b>=0 ? depth[op.b] : 0;
        const int h=std::max(da,db);
        if (h==int(levels.size())) levels.emplace_back();
        levels[h].push_back(op);
        depth[op.out]=h+1;
    }
    std::vector<Send> order;
    for (const auto &level : levels) order.insert(order.end(),level.begin(),level.end());
    std::vector<Score> mappedScores;
    if (plan.walks) {
        walks.append(plan,compactBase,slotMap,order);
    } else {
        mappedScores=plan.scores;
        for (auto &sc : mappedScores) {
            sc.a=slotMap[sc.a];
            sc.b=slotMap[sc.b];
            sc.c=slotMap[sc.c];
            sc.d=sc.d<0 ? -1 : slotMap[sc.d];
        }
    }
    std::vector<Derivative> mappedGrads=plan.gradients;
    for (auto &g : mappedGrads) {
        g.a=slotMap[g.a];
        g.b=slotMap[g.b];
        g.c=slotMap[g.c];
    }
    const auto *work=s.sends.upload(stream,order);
    const auto *score=s.scores.upload(stream,plan.walks ? walks.scores : mappedScores);
    const auto *deriv=s.derivatives.upload(stream,mappedGrads);
    const auto *tipsDev=s.tips.upload(stream,tipRefs);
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
               mat,q,tipsDev,arena ? arena+step+retained : nullptr,s.raw.reserve(rawSize),arena,fixed};
    double *out=s.partial.reserve(partialSize);
    double *d=s.delta.reserve(deltaSize);
    double *sum=s.totals.reserve(rows);
    cudaCheck(cudaMemsetAsync(sum,0,rows*sizeof(double),stream));
    for (b.offset=0; b.offset<samples; b.offset+=width) {
        b.n=std::min(width,samples-b.offset);
        b.boundary=arena ? arena+step*(b.offset/width) : nullptr;
        const int cta=b.n<=32 ? 32 : (b.n<=64 ? 64 : 128);
        const int strips=(b.n+cta-1)/cta;
        const int groups=(b.n+group-1)/group;
        const int end=b.offset+b.n;
        const bool flushGroups=(end%group==0 || end==samples);
        auto op=work;
        for (const auto &level : levels) {
            propagate<<<grid(strips,int(level.size())),cta,0,stream>>>(b,op,int(level.size()));
            op+=level.size();
        }
        if (!plan.walks) {
            likelihood<<<grid(strips,scores),cta,0,stream>>>(b,score,scores);
            if (deriv) {
                const int count=int(mappedGrads.size());
                const auto launch=grid(strips,count);
                if (column) differentiate<S,true><<<launch,cta,0,stream>>>(b,deriv,scores,count);
                else differentiate<S,false><<<launch,cta,0,stream>>>(b,deriv,scores,count);
            }
            reduce<<<grid((groups+3)/4,rows),128,0,stream>>>(b,scores,rows,out,d,0);
            cudaCheck(cudaGetLastError());
            if (flushGroups)
                accumulate<<<(rows+127)/128,128,0,stream>>>(out,rows,groups,sum);
        } else {
            likelihood<<<grid(strips,1),cta,0,stream>>>(b,score,1);
            for (size_t cIdx=0; cIdx<walks.chunks.size(); ++cIdx) {
                const auto &ch=walks.chunks[cIdx];
                const auto *chOp=op+ch.walkOffset;
                const auto *chScore=score+1+ch.walkOffset;
                for (int i=1; i<int(ch.begin.size()); ++i) {
                    const int first=ch.begin[i-1], count=ch.begin[i]-first;
                    walkStep<<<grid(strips,count),cta,0,stream>>>(b,chOp+first,chScore+first,1+first,count);
                }
                const int firstRow=cIdx==0 ? 0 : 1;
                const int cRows=(cIdx==0 ? 1 : 0)+ch.count;
                if (cRows>0) {
                    reduce<<<grid((groups+3)/4,cRows),128,0,stream>>>(b,1+ch.count,cRows,out,d,firstRow);
                    cudaCheck(cudaGetLastError());
                    if (flushGroups)
                        accumulate<<<(cRows+127)/128,128,0,stream>>>(out,cRows,groups,sum+(cIdx==0 ? 0 : 1+ch.walkOffset));
                }
            }
        }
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
