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

// Keep the CPU's packed representation at the boundary only. On the
// initial length pass an unresolved sibling may still be a distance-model
// profile. Match posteriorProfile's gap mixing for its constant sites.
AbsNeighbourJoining(void)::transferML(const std::vector<int> &nodes, bool upload) {
    auto &engine = *likelihood;
    auto *buffer = engine.stage();
    for (int first = 0; first < int(nodes.size()); first += engine.chunk()) {
        const int count = std::min(engine.chunk(), int(nodes.size()) - first);
        const int *ids = nodes.data() + first;
        if (!upload) engine.transfer(ids, count, false);
        #pragma omp parallel for schedule(static) if(count >= 16)
        for (int j = 0; j < count; ++j) {
            auto &p = profiles[ids[j]];
            double *row = buffer + j * nPos * 20;
            int64_t packed = 0;
            if (upload) {
                for (int64_t i = 0; i < nPos; ++i, row += 20) {
                    const double w = p.weights[i];
                    const auto *v = getFreq(p, i, packed);
                    if (v) std::copy_n(v, 20, row);
                    else if (p.codes[i] == NOCODE) row[0] = std::numeric_limits<double>::quiet_NaN();
                    else {
                        const auto *f = transmat.codeFreq[int(p.codes[i])];
                        if (w > 0 && w < 1) {
                            for (int k = 0; k < 20; ++k)
                                row[k] = w * f[k] + (1.0 - w) * transmat.codeFreq[NOCODE][k];
                        } else std::copy_n(f, 20, row);
                    }
                }
            } else {
                std::fill_n(p.codes, nPos, NOCODE);
                p.nVectors = 0;
                for (int64_t i = 0; i < nPos; ++i) {
                    p.weights[i] = row[i * 20] == row[i * 20];
                    p.nVectors += p.weights[i] != 0;
                }
                const size_t required = p.nVectors * nCodeSize;
                if (p.vectorsSize != required) p.setVectorSize(required, 0, true);
                for (int64_t i = 0; i < nPos; ++i)
                    if (p.weights[i]) std::copy_n(row + i * 20, 20, p.vectors + (packed++) * nCodeSize);
            }
            // The mapped bank owns these profiles once staged. Release
            // their packed ME buffers as the import progresses.
            const bool release=upload && !deviceML && engine.spilled();
            if (release) p.reset();
            staleML[ids[j]]=release;
        }
        if (upload) engine.transfer(ids, count, true);
    }
}

AbsNeighbourJoining(veryfasttree::CudaTree)::cudaTree() {
    auto &engine = cudaLikelihood();
    if (!deviceML) {
        std::vector<int> nodes;
        for (int i = nSeqs; i < maxnode; ++i)
            if (i != root) nodes.push_back(i);
        staleML.assign(maxnode, false);
        transferML(nodes, true);
        deviceML = true;
    }
    return engine.tree();
}

// A CPU-only pass can follow a GPU round when the frontier is too narrow.
AbsNeighbourJoining(void)::hostML() {
    if (!deviceML) return;
    std::vector<int> nodes;
    for (int i = nSeqs; i < maxnode; ++i)
        if (i != root && staleML[i]) nodes.push_back(i);
    transferML(nodes, false);
    deviceML = false;
}

// The serial postorder can see the unvisited collar and the first
// already-visited node on each path. It never descends beyond that node.
AbsNeighbourJoining(void)::fetchCollar(const std::vector<ibool> &traversal) {
    std::vector<int> stack{int(root)}, missing;
    while (!stack.empty()) {
        const int i = stack.back();
        stack.pop_back();
        if (i != root && staleML[i]) missing.push_back(i);
        if (traversal[i]) continue;
        if (i != root) collarML.push_back(i);
        for (int k = 0; k < child[i].nChild; ++k) {
            const int c = child[i].child[k];
            if (c >= nSeqs) stack.push_back(c);
        }
    }
    transferML(missing, false);
}

AbsNeighbourJoining(void)::publishCollar() {
    if (collarML.empty()) return;
    transferML(collarML, true);
    collarML.clear();
}

AbsNeighbourJoining(veryfasttree::CudaQuartets &)::cudaQuartets(int capacity, int upCapacity) {
    const auto tree = cudaTree();
    if (!waveSearch) {
        // Cover both the partition planner's frontier and support's 64 MiB queue.
        const int64_t bytes = nPos * ((nCodeSize + 1) * sizeof(numeric_t) + sizeof(char));
        const int supportWidth = std::min<int64_t>(1024, (64 << 20) / bytes);
        const int limit = likelihood->spilled() ? likelihood->waveCapacity() : quartetBatchLimit();
        const int planned = std::min(limit, 259 + options.particioningTendencyWindow);
        const int width = std::max(capacity, std::max(supportWidth, planned));
        const std::vector<double> cat(rates.rates.begin(), rates.rates.end());
        waveSearch.reset(new CudaQuartets(tree, cat.size(), cat.data(), rates.ratecat.data(),
                                         options.mlAccuracy, width, upCapacity));
    } else waveSearch->reserveUp(upCapacity);
    return *waveSearch;
}

AbsNeighbourJoining(bool)::cudaSweep(const std::vector<numeric_t, typename op_t::Allocator> &categories,
                                     std::vector<double> &site_loglk) {
    if (options.extension != "CUDA" || sizeof(numeric_t) != sizeof(double) || !transmat ||
        options.nCodes != 20 || options.fastexp || options.verbose > 1 || nSeqs < 2) return false;
    const std::vector<double> values(categories.begin(), categories.end());
    site_loglk.resize(values.size() * nPos);
    deviceML = false; // The sweep reuses the downward storage for uniform-rate trees.
    if (columns && columns->repeated()) {
        const size_t count=columns->first.size();
        std::vector<double> compact(values.size()*count);
        cudaLikelihood().sweep(cudaBranches(),values.data(),values.size(),compact.data(),columns->first);
        #pragma omp parallel for schedule(static)
        for (int c=0; c<int(values.size()); ++c)
            for (int64_t p=0; p<nPos; ++p)
                site_loglk[c*nPos+p]=compact[c*count+columns->id[p]];
    } else cudaLikelihood().sweep(cudaBranches(), values.data(), values.size(), site_loglk.data());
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
    staleML.assign(maxnode, true);
    deviceML = true;
    if (waveSearch) waveSearch->setRates(values.size(), values.data(), rates.ratecat.data());
    return true;
}
#endif
