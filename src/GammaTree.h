#pragma once

#include <iosfwd>
#include <vector>

namespace veryfasttree {

// Exact equivalence classes of leaf-code columns, in first-occurrence
// order. Keep the inverse map to replay the original CAT reductions.
struct SitePatterns {
    std::vector<int> id, first, weight;
    SitePatterns(const std::vector<const char *> &leaves, int sites);
    bool repeated() const { return first.size()!=id.size(); }
};

// A reversible model and a bifurcating tree with one degree-three root.
// Codes are the same zero-based states and missing-data sentinel as the NJ leaves.
struct GammaTree {
    struct Edge { int node, parent; double length, support; };
    int states, root, sites;
    bool cuda = false;
    int badSplits = 0;
    double worstDelta = 0;
    double frequency[20], eigenvalue[20], basis[20][20];
    std::vector<const char *> leaves;
    std::vector<Edge> edges;
    const SitePatterns *columns=nullptr;

    void refine(int rounds, int radius, int replicates, std::ostream &log);
};

// Conditional mean rates on the four equal-probability intervals of Gamma(a,a).
void gammaMeans(double shape, double rates[4]);

}
