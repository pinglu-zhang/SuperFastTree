#include "../src/operations/CudaGamma.h"
#include "../src/operations/DeterministicMath.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace veryfasttree;
using namespace veryfasttree::g4;

void same(double a, double b) {
    if (math_detail::bits(a)!=math_detail::bits(b)) throw std::runtime_error("Gamma4 bit mismatch");
}

// Reference is scalar site-by-site pruning. Three leaves, a rolling send
// through a healed edge, and a change of one destination matrix exercise
// dependency ordering, missing data, gradient rows and cache invalidation.
template<int S> void check(int width) {
    const int n=139;
    std::vector<int> weights(n);
    std::vector<std::vector<unsigned char>> code(3,std::vector<unsigned char>(n));
    for (int j=0; j<n; ++j) {
        weights[j]=1+j%5;
        for (int i=0; i<3; ++i)
            code[i][j]=(j+i)%11 ? (j*7+i*3)%S : 127;
    }
    Model<S> m={};
    std::vector<Matrix<S>> p(5), qp(5);
    for (int i=0; i<S; ++i) {
        m.pi[i]=1./S;
        for (int k=0; k<S; ++k) m.q[i][k]=1./S-(i==k);
    }
    for (int c=0; c<4; ++c) {
        m.rate[c]=(c+1)*.4;
        m.dr[c]=(c-1.5)*.031;
        for (int h=0; h<5; ++h) {
            double e=std::exp(-m.rate[c]*(h+1)*.07);
            for (int i=0; i<S; ++i)
                for (int j=0; j<S; ++j) {
                    p[h].a[c][i][j]=(1-e)/S+(i==j ? e : 0);
                    qp[h].a[c][i][j]=e*m.q[i][j];
                }
        }
    }
    // Five unfactored messages, seven score rows and their group totals.
    size_t budget=sizeof(double)*((5*(4*S+4)+7)*width+7*((width+63)/64));
    size_t localBudget=sizeof(double)*((6*(4*S+4)+4)*width+4*((width+63)/64));
    Device<S> device(code,weights,budget), factored(code,weights,localBudget);
    Plan plan;
    for (int i=0; i<3; ++i) plan.add(-1,-1,i,i);
    plan.base=plan.prefix=plan.matrices=3;
    plan.add(0,-1,3);
    plan.add(3,1,4);
    plan.scores={{0,1,2,-1},{3,1,2,0},{4,0,2,-1}};
    plan.gradients={{0,1,2,0,0},{4,0,2,4,-1}};
    // Visit siblings in a different order from the depth schedule.
    // Compare all output rows across narrow and full-size slabs.
    {
        Plan walk=plan;
        walk.gradients.clear();
        walk.scores[2].d=0;
        walk.add(1,-1,3);
        walk.add(5,0,4);
        walk.add(4,1,4);
        walk.scores.push_back({5,0,2,1});
        walk.scores.push_back({6,1,2,0});
        walk.scores.push_back({7,0,1,2});
        std::vector<double> a(walk.rows()), b(walk.rows());
        Device<S> plain(code,weights), packed(code,weights,2*budget);
        if (!plain.evaluate(walk,m,p,qp,1,n,1,a.data(),0)) std::abort();
        walk.walks=true;
        if (!packed.evaluate(walk,m,p,qp,1,n,1,b.data(),0)) std::abort();
        for (size_t i=0; i<a.size(); ++i) same(a[i],b[i]);
    }
    // Compare the spectral path with independently expanded matrices.
    // Exercise both tip QP lookup and internal Q times message.
    {
        Model<S> model=m;
        std::vector<Matrix<S>> dense(5), derivative(5);
        std::vector<Spectrum<S>> spectra(5);
        for (int i=0; i<S; ++i)
            for (int k=0; k<S; ++k) model.basis[i][k]=((i==k)-1./S)/std::sqrt(double(S));
        for (int z=0; z<5; ++z) {
            spectra[z].tip=z<3;
            for (int c=0; c<4; ++c) {
                for (int k=0; k<S; ++k)
                    spectra[z].e[c][k]=std::expm1(-m.rate[c]*(z+1)*.07*(1+k*.0001));
                auto &a=dense[z].a[c];
                for (int i=0; i<S; ++i) {
                    double diag=1.;
                    for (int j=0; j<S; ++j) if (j!=i) {
                        for (int k=0; k<S; ++k) {
                            const double f=model.basis[i][k]*spectra[z].e[c][k]/m.pi[i];
                            a[i][j]+=f*model.basis[j][k];
                        }
                        diag-=a[i][j];
                    }
                    a[i][i]=diag;
                }
                for (int i=0; i<S; ++i)
                    for (int j=0; j<S; ++j)
                        for (int k=0; k<S; ++k) derivative[z].a[c][i][j]+=m.q[i][k]*a[k][j];
            }
        }
        // A one-tile arena cannot hold QP too. Compare column-at-a-time,
        // precomputed QP and the independent dense oracle at each width.
        Device<S> plain(code,weights,budget), spectral(code,weights,budget), full(code,weights);
        std::vector<double> a(plan.rows()), b(plan.rows()), c(plan.rows());
        if (!plain.evaluate(plan,model,dense,derivative,1,n,1,a.data(),0) ||
            !spectral.evaluate(plan,model,{}, {},1,n,1,b.data(),0,&spectra) ||
            !full.evaluate(plan,model,{}, {},1,n,1,c.data(),0,&spectra)) std::abort();
        for (size_t i=0; i<a.size(); ++i) {
            same(a[i],b[i]);
            same(a[i],c[i]);
        }
    }
    for (int pass=0; pass<3; ++pass) {
        if (pass==1) std::swap(p[3],p[4]);
        if (pass==2) {
            std::swap(p[0],p[1]);
            std::swap(qp[0],qp[1]);
        }
        std::vector<double> result(plan.rows()), delta(2*n), oracle(3*plan.rows());
        if (!device.evaluate(plan,m,p,qp,1,n,pass==2 ? 2 : 1,result.data(),2))
            throw std::runtime_error("valid tile did not fit");
        cudaMemcpy(delta.data(),device.contrasts(),2*n*sizeof(double),cudaMemcpyDeviceToHost);
        for (int first=0; first<n; first+=8) {
            double tile[7]={};
            for (int j=first; j<first+8 && j<n; ++j) {
                double den[2]={}, num[2]={}, shape[2]={}, lk[3]={};
                for (int c=0; c<4; ++c) {
                    double v[5][S]={}, g[2]={};
                    for (int i=0; i<S; ++i)
                        for (int t=0; t<3; ++t)
                            v[t][i]=code[t][j]<S ? p[t].a[c][i][code[t][j]] : 1;
                    for (int i=0; i<S; ++i)
                        for (int k=0; k<S; ++k)
                            v[3][i]+=p[3].a[c][i][k]*v[0][k];
                    for (int i=0; i<S; ++i)
                        for (int k=0; k<S; ++k)
                            v[4][i]+=p[4].a[c][i][k]*(v[3][k]*v[1][k]);
                    for (int i=0; i<S; ++i) {
                        lk[0]+=m.pi[i]*v[0][i]*v[1][i]*v[2][i];
                        lk[1]+=m.pi[i]*v[3][i]*v[1][i]*v[2][i]*v[0][i];
                        lk[2]+=m.pi[i]*v[4][i]*v[0][i]*v[2][i];
                        double change=0;
                        for (int k=0; k<S; ++k) change+=m.q[i][k]*v[4][k];
                        double r=m.pi[i]*v[1][i]*v[2][i], s=m.pi[i]*v[0][i]*v[2][i];
                        den[0]+=v[0][i]*r;
                        den[1]+=v[4][i]*s;
                        g[0]+=(code[0][j]<S ? qp[0].a[c][i][code[0][j]] : 0)*r;
                        g[1]+=change*s;
                    }
                    for (int t=0; t<2; ++t) {
                        num[t]+=m.rate[c]*g[t];
                        shape[t]+=m.dr[c]*g[t];
                    }
                }
                double root=deterministic_log(.25*lk[0]);
                tile[0]+=weights[j]*root;
                for (int t=0; t<2; ++t) {
                    double diff=deterministic_log(.25*lk[t+1])-root;
                    same(delta[t*n+j],diff);
                    tile[1+t]+=weights[j]*diff;
                    tile[3+2*t]+=weights[j]*(num[t]/den[t]);
                    tile[4+2*t]+=weights[j]*(shape[t]/den[t]);
                }
            }
            for (int k=0; k<7; ++k) oracle[first/group*7+k]+=tile[k];
        }
        for (size_t k=0; k<result.size(); ++k) same(result[k],oracle[k]+oracle[k+7]+oracle[k+14]);
        // Evaluate the same last send from an unscaled boundary product.
        // Slot 4 is transient. The root and product occupy slots 0..3.
        // Change the fitted matrix between calls, retaining that boundary.
        Plan local;
        local.slots=6;
        local.base=4;
        local.prefix=5;
        local.matrices=4;
        local.branches=1;
        local.sends={{0,-1,-1,0,0},{1,-1,-1,1,1},{2,-1,-1,2,2},
                     {4,0,-1,3,-1},{3,4,1,-1,-1},{5,3,-1,4,-1}};
        local.scores={{0,1,2,-1},{5,0,2,-1}};
        local.gradients={{5,0,2,4,-1}};
        std::vector<double> packed(local.rows());
        Device<S> direct(code,weights);
        for (int trial=0; trial<2; ++trial) {
            auto matrices=p;
            if (trial) matrices[4]=p[2];
            if (!direct.evaluate(plan,m,matrices,qp,1,n,1,result.data(),0) ||
                !factored.evaluate(local,m,matrices,qp,1,n,10+pass,packed.data(),0))
                std::abort();
            same(packed[0],result[0]);
            same(packed[1],result[2]);
            same(packed[2],result[5]);
            same(packed[3],result[6]);
        }
        std::vector<uint32_t> counts(n*32);
        std::vector<double> sums(64);
        for (size_t j=0; j<counts.size(); ++j) counts[j]=(j*13)%5;
        device.bootstrap(1,counts.data(),32,sums.data());
        for (int r=0; r<64; ++r) {
            double v=0;
            for (int j=0; j<n; ++j) v+=delta[r/32*n+j]*counts[j*32+r%32];
            same(v,sums[r]);
        }
    }
}

// The preferred categories in two opposing subtrees differ by 4096
// powers of two. Each category contributes equally once they meet.
// A single shared exponent yields zero on every category at the root.
void opposingRates() {
    constexpr int n=67;
    std::vector<std::vector<unsigned char>> code(3,std::vector<unsigned char>(n,127));
    std::fill(code[0].begin(),code[0].end(),0);
    std::fill(code[1].begin(),code[1].end(),1);
    std::vector<int> weights(n,1);
    Device<4> device(code,weights);
    Model<4> m={};
    std::vector<Matrix<4>> p(2), qp(2);
    for (int i=0; i<4; ++i) {
        m.pi[i]=.25;
        m.rate[i]=i+1.;
        m.q[i][i]=-1.;
        for (int c=0; c<4; ++c) {
            p[0].a[c][i][0]=c<2 ? .25 : .5;
            p[0].a[c][i][1]=c<2 ? .5 : .25;
            p[0].a[c][i][2]=.25;
            p[1].a[c][i][i]=1.;
        }
    }
    Plan plan;
    int a=plan.add(-1,-1,0,0), b=plan.add(-1,-1,0,1);
    int missing=plan.add(-1,-1,0,2);
    for (int j=0; j<12; ++j) {
        a=plan.add(a,a,1);
        b=plan.add(b,b,1);
    }
    plan.scores.push_back({a,b,missing,-1});
    plan.scores.push_back({a,b,missing,missing});
    plan.gradients.push_back({a,b,missing,1,-1});
    double sums[8]={}, delta[n];
    Device<4> tiny(code,weights,1);
    if (tiny.evaluate(plan,m,p,qp,1,n,1,sums,1))
        throw std::runtime_error("undersized arena");
    device.evaluate(plan,m,p,qp,1,n,1,sums,1);
    cudaMemcpy(delta,device.contrasts(),n*sizeof(double),cudaMemcpyDeviceToHost);
    for (double d : delta) same(d,0.);
    if (std::abs(sums[0]/n+12288*std::log(2.))>1e-10)
        throw std::runtime_error("lost rate category");
    same(sums[2],-2.5*n);
}

void chunkedWalks() {
    constexpr int n=67, roots=9000, depthLen=8;
    std::vector<std::vector<unsigned char>> code(3,std::vector<unsigned char>(n));
    std::vector<int> weights(n);
    for (int j=0; j<n; ++j) {
        weights[j]=1+j%3;
        for (int i=0; i<3; ++i) code[i][j]=(j+i)%7 ? (j*5+i)%4 : 127;
    }
    Model<4> m={};
    std::vector<Matrix<4>> p(4), qp(4);
    for (int i=0; i<4; ++i) {
        m.pi[i]=.25;
        m.rate[i]=(i+1)*.3;
        for (int k=0; k<4; ++k) m.q[i][k]=.25-(i==k);
        for (int c=0; c<4; ++c)
            for (int h=0; h<4; ++h) {
                double e=std::exp(-m.rate[c]*(h+1)*.05);
                for (int j=0; j<4; ++j) p[h].a[c][i][j]=(1-e)*.25+(i==j ? e : 0);
            }
    }
    Plan walk;
    for (int i=0; i<3; ++i) walk.add(-1,-1,i,i);
    walk.base=walk.prefix=walk.matrices=3;
    walk.scores.push_back({0,1,2,-1});
    for (int r=0; r<roots; ++r) {
        int cur=walk.add(r%3,-1,3);
        walk.scores.push_back({cur,(r+1)%3,(r+2)%3,r%3});
        for (int d=1; d<depthLen; ++d) {
            cur=walk.add(cur,(r+d)%3,3);
            walk.scores.push_back({cur,(r+1)%3,(r+2)%3,-1});
        }
    }
    std::vector<double> a(walk.rows()), b(walk.rows());
    Device<4> plain(code,weights), chunked(code,weights);
    if (!plain.evaluate(walk,m,p,qp,1,n,1,a.data(),0)) std::abort();
    walk.walks=true;
    if (!chunked.evaluate(walk,m,p,qp,1,n,1,b.data(),0)) std::abort();
    for (size_t i=0; i<a.size(); ++i) same(a[i],b[i]);
}

int main() {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
    // 139 patterns need just 144 slots when the entire pass fits.
    for (int width : {8,16,32,64,128,144,192}) {
        check<4>(width);
        check<20>(width);
    }
    opposingRates();
    chunkedWalks();
    std::cout << "Gamma4 CUDA, scalar and cached likelihoods agree\n";
}
