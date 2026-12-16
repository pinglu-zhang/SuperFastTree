#include "../src/GammaTree.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace veryfasttree;

void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

int main() {
    require(GammaTree::fits(25000,5000,20), "directional tiles");
    require(!GammaTree::fits(80000,500,20), "bound per-tile memory");
    require(!GammaTree::fits(20000,20000,4), "bound support storage");
    // For shape one the distribution is exponential, so the interval
    // boundaries and conditional means have a closed form.
    double rates[4];
    gammaMeans(1, rates);
    double last = 0;
    for (int c = 0; c < 4; ++c) {
        double tail = 1 - (c+1)*0.25;
        double moment = tail == 0 ? 1 : 1 - tail*(1-std::log(tail));
        require(std::abs(rates[c]-4*(moment-last)) < 1e-12, "exponential quartile mean");
        last = moment;
    }
    for (double shape : {0.02, 0.2, 2., 10., 100.}) {
        gammaMeans(shape, rates);
        double sum = 0;
        for (int k = 0; k < 4; ++k) {
            require(rates[k] > (k ? rates[k-1] : 0), "ordered positive rates");
            sum += rates[k];
        }
        require(std::abs(sum-4) < 1e-12, "mean rate");
    }

    // Independently sum over both internal states of a JC quartet. The
    // partial final SIMD tile includes duplicate and missing observations.
    const char rows[4][11] = {
        {0,0,1,2,3,127,0,1,1,2,0}, {0,0,1,2,0,127,0,1,1,3,0},
        {1,1,2,2,1,127,3,1,3,3,1}, {1,1,2,3,1,127,3,1,3,3,1}
    };
    GammaTree tree{};
    tree.states = 4;
    tree.root = 5;
    tree.sites = 11;
    for (int i = 0; i < 4; ++i) {
        tree.frequency[i] = 0.25;
        tree.eigenvalue[i] = i ? -4.0/3 : 0;
        for (int k = 0; k < 4; ++k) tree.basis[i][k] = ((i & k) == 1 || (i & k) == 2) ? -0.25 : 0.25;
        tree.leaves.push_back(rows[i]);
        tree.edges.push_back({i,i < 2 ? 4 : 5,0.1,0});
    }
    tree.edges.push_back({4,5,0.2,0});
    std::ostringstream out;
    tree.refine(0,0,0,out);
    auto report = out.str();
    require(report.find("G4 patterns 9/11") != std::string::npos, "multiplicities");
    auto final = report.find("G4 final LogLk ");
    require(final != std::string::npos, "joint likelihood");
    double fitted = std::stod(report.substr(final+15));
    gammaMeans(std::stod(report.substr(report.find("alpha ",final)+6)),rates);
    double length[5];
    for (auto &e : tree.edges) length[e.node] = e.length;
    double exact = 0;
    for (int pos = 0; pos < tree.sites; ++pos) {
        double site = 0;
        for (double r : rates) {
            auto p = [&](int a, int b, int k) {
                if (b == 127) return 1.0;
                return 0.25 + ((a == b) - 0.25)*std::exp(-4*r*length[k]/3);
            };
            for (int x = 0; x < 4; ++x)
                for (int y = 0; y < 4; ++y)
                    site += p(x,y,4)*p(x,rows[0][pos],0)*p(x,rows[1][pos],1)
                            *p(y,rows[2][pos],2)*p(y,rows[3][pos],3)/16;
        }
        exact += std::log(site);
    }
    require(std::abs(exact-fitted) < 1e-8, "weighted quartet likelihood");
    std::cout << report;

    // Every nontrivial split of a balanced octet gets informative
    // transversions. Start with four incompatible cherries. Verify the
    // unrooted bipartitions, including a split crossing the start root.
    std::array<std::vector<char>,8> seq;
    const std::set<int> target{3,12,15,48,63};
    for (int j=0; j<193; ++j) {
        int pattern=j%17;
        int mask=pattern<5 ? *std::next(target.begin(),pattern) :
                 pattern<13 ? 1<<(pattern-5) : 0;
        for (int i=0; i<8; ++i)
            seq[i].push_back(j%29==i ? 127 : ((j&3)^((mask>>i)&1)));
    }
    tree.sites=int(seq[0].size());
    tree.root=13;
    tree.leaves.clear();
    tree.edges.clear();
    for (int i=0; i<8; ++i) {
        tree.leaves.push_back(seq[i].data());
        tree.edges.push_back({i,8+i%4,.1,0});
    }
    for (int i=0; i<4; ++i) tree.edges.push_back({8+i,12+i/2,.1,0});
    tree.edges.push_back({12,13,.1,0});
    tree.refine(6,-1,17,out);
    int masks[14]={};
    for (int i=0; i<8; ++i) masks[i]=1<<i;
    std::set<int> found;
    for (auto i=tree.edges.rbegin(); i!=tree.edges.rend(); ++i) {
        int m=masks[i->node];
        masks[i->parent]|=m;
        require(std::isfinite(i->length) && i->length>0, "finite fitted length");
        if (i->node>=8) {
            require(i->support>=0 && i->support<=1, "split support");
            found.insert(std::min(m,255^m));
        }
    }
    require(masks[13]==255 && found==target, "octet topology");
}
