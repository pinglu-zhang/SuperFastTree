#pragma once

#include <iosfwd>
#include <vector>

namespace veryfasttree {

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

    // For a complete set of directed cuts, the cubic joining budget
    // also bounds two-sided walks and their shortlists.
    static int fullWalkLimit(int states);
    static bool fits(int tips, int sites, int states);
    void refine(int rounds, int radius, int replicates, std::ostream &log);
};

// Conditional mean rates on the four equal-probability intervals of Gamma(a,a).
void gammaMeans(double shape, double rates[4]);

}
