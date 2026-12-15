#if USE_CUDA
#include <limits>

AbsNeighbourJoining(veryfasttree::CudaModel)::cudaModel() const {
    CudaModel m;
    m.exact = options.exactML;
    for (int i = 0; i < 20; ++i) {
        m.eigen[i] = transmat.eigenval[i];
        m.statinv[i] = transmat.statinv[i];
        m.freq[20][i] = transmat.codeFreq[NOCODE][i];
        for (int j = 0; j < 20; ++j) {
            m.freq[i][j] = transmat.codeFreq[i][j];
            m.inverse[i][j] = transmat.eigeninvT[j][i];
            m.nearP[i][j] = transmat.nearP[i][j];
            m.nearFreq[i][j] = transmat.nearFreq[i][j];
        }
    }
    return m;
}

AbsNeighbourJoining(veryfasttree::CudaLikelihood &)::cudaLikelihood() {
    if (!likelihood) {
        std::vector<const char *> codes(nSeqs);
        for (int64_t i = 0; i < nSeqs; ++i) codes[i] = profiles[i].codes;
        likelihood.reset(new CudaLikelihood(nSeqs, nPos, options.nRateCats, options.MLMinRelBranchLength,
                                            cudaModel(), codes));
    }
    return *likelihood;
}

AbsNeighbourJoining(std::vector<veryfasttree::CudaBranch>)::cudaBranches() {
    TreeLikelihoodWork work;
    collectLikelihoodNodes(work);
    std::vector<CudaBranch> result;
    result.reserve(work.nodes.size());
    for (int node : work.nodes) {
        const auto &c = child[node];
        const int a = c.child[0], b = c.child[1], third = c.nChild == 3 ? c.child[2] : -1;
        const double la = branchlength[a], lb = branchlength[b];
        // posteriorProfile clamps each length. pairLogLk uses the unclamped sum.
        result.push_back({node, a, b, third, int(result.size()),
                          std::max(la, options.MLMinBranchLength), std::max(lb, options.MLMinBranchLength),
                          la + lb, third < 0 ? 0.0 : double(branchlength[third])});
    }
    return result;
}

// Upload exactly the profiles used by the current host traversal, including
// any updates made while optimizing the topology or branch lengths.
AbsNeighbourJoining(veryfasttree::CudaTree)::cudaTree() {
    auto &engine = cudaLikelihood();
    double *buffer = engine.stage();
    for (int64_t first = nSeqs; first < maxnode; first += engine.chunk()) {
        const int rows = std::min<int64_t>(engine.chunk(), maxnode - first);
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < rows; ++j) {
            if (first + j == root) continue;
            const auto &p = profiles[first + j];
            double *out = buffer + j * nPos * 20;
            int64_t packed = 0;
            for (int64_t pos = 0; pos < nPos; ++pos, out += 20) {
                if (p.weights[pos] == 0) out[0] = std::numeric_limits<double>::quiet_NaN();
                else std::copy_n(p.vectors + (packed++) * nCodeSize, 20, out);
            }
        }
        engine.transfer(first, rows, true);
    }
    return engine.tree();
}

AbsNeighbourJoining(bool)::cudaSweep(const std::vector<numeric_t, typename op_t::Allocator> &categories,
                                     std::vector<double> &site_loglk) {
    if (options.extension != "CUDA" || sizeof(numeric_t) != sizeof(double) || !transmat ||
        options.nCodes != 20 || options.fastexp || options.verbose > 1 || nSeqs < 2) return false;
    const std::vector<double> values(categories.begin(), categories.end());
    site_loglk.resize(values.size() * nPos);
    cudaLikelihood().sweep(cudaBranches(), values.data(), values.size(), site_loglk.data());
    return true;
}

AbsNeighbourJoining(bool)::cudaRecomputeML() {
    if (options.extension != "CUDA" || sizeof(numeric_t) != sizeof(double) || !transmat ||
        options.nCodes != 20 || options.fastexp || options.verbose > 1 || nSeqs < 2 ||
        nCons || options.diskComputing) return false;
    auto &engine = cudaLikelihood();
    const std::vector<double> values(rates.rates.begin(), rates.rates.end());
    if (!engine.recompute(cudaBranches(), values.data(), values.size(), rates.ratecat.data()))
        return false;
    cudaDownloadProfiles();
    return true;
}

AbsNeighbourJoining(void)::cudaDownloadProfiles() {
    auto &engine = cudaLikelihood();
    const double *buffer = engine.stage();
    for (int64_t first = nSeqs; first < maxnode; first += engine.chunk()) {
        const int rows = std::min<int64_t>(engine.chunk(), maxnode - first);
        engine.transfer(first, rows, false);
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < rows; ++j) {
            if (first + j == root) continue;
            auto &p = profiles[first + j];
            const double *src = buffer + j * nPos * 20;
            std::fill_n(p.codes, nPos, NOCODE);
            p.nVectors = 0;
            for (int64_t pos = 0; pos < nPos; ++pos) {
                const bool present = src[pos * 20] == src[pos * 20];
                p.weights[pos] = present;
                p.nVectors += present;
            }
            const size_t required = p.nVectors * nCodeSize;
            if (p.vectorsSize != required) p.setVectorSize(required, 0, true);
            int64_t packed = 0;
            for (int64_t pos = 0; pos < nPos; ++pos)
                if (p.weights[pos]) std::copy_n(src + pos * 20, 20, p.vectors + (packed++) * nCodeSize);
        }
    }
}
#endif
