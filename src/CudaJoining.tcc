// CUDA-specific batch boundaries. The same host functions apply diameter,
// constraint and stale-out corrections in every backend.
AbsNeighbourJoining(void)::finishCudaHit(Besthit &hit, const CudaDistance &d, int64_t active) {
    const bool leaf = hit.i < nSeqs && hit.j < nSeqs;
    hit.weight = d.weight || leaf ? d.weight : 0.01;
    hit.dist = d.weight ? d.top / d.weight : 1.0;
    if (!leaf) hit.dist -= diameter[hit.i] + diameter[hit.j];
    hit.dist += options.constraintWeight * (double) joinConstraintPenalty(hit.i, hit.j);
    setCriterion(active, hit);
}

AbsNeighbourJoining(void)::batchCandidates(std::vector<Besthit> &hits, int64_t active, bool changedOnly) {
    auto &ids = gpu->cols;
    ids.clear();
    const auto needsDistance = [&](const Besthit &h) {
        return changedOnly ? h.dist == (numeric_t) -1e20 : h.dist < 0;
    };
    const int64_t stale = active + (int64_t) (active * options.staleOutLimit);
    for (auto &h : hits) if (nOutDistActive[h.j] > stale) ids.push_back(h.j);
    int out = -1;
    if (!ids.empty()) {
        const auto *distances = gpu->pairs(&out, 1, ids.data(), ids.size());
        for (int j : ids) {
            const auto &d = *distances++;
            Besthit hit{};
            hit.weight = d.weight ? d.weight : 0.01;
            hit.dist = d.weight ? d.top / d.weight : 1.0;
            finishOutDistance(j, active, hit);
        }
    }
    ids.clear();
    for (auto &h : hits) if (needsDistance(h)) ids.push_back(h.j);
    int node = hits.front().i;
    const auto *distances = ids.empty() ? nullptr : gpu->pairs(&node, 1, ids.data(), ids.size());
    for (auto &h : hits) {
        if (needsDistance(h)) finishCudaHit(h, *distances++, active);
        else setCriterion(active, h);
    }
}

AbsNeighbourJoining(void)::refreshDistances(int64_t node, int64_t active, std::vector<Besthit> &all) {
    auto &ids = gpu->cols;
    ids.clear();
    for (int j = 0; j < maxnode; ++j) {
        if (parent[j] < 0) ids.push_back(j);
        else all[j] = {-1, -1, 0, (numeric_t) 1e20, (numeric_t) 1e20};
    }
    int out = -1;
    const auto *distances = gpu->pairs(&out, 1, ids.data(), ids.size());
    for (int j : ids) {
        const auto &d = *distances++;
        if (nOutDistActive[j] == active) continue;
        Besthit hit{};
        hit.weight = d.weight ? d.weight : 0.01;
        hit.dist = d.weight ? d.top / d.weight : 1.0;
        finishOutDistance(j, active, hit);
    }
    int query = node;
    distances = gpu->pairs(&query, 1, ids.data(), ids.size());
    for (int j : ids) {
        all[j].i = node;
        all[j].j = j;
        finishCudaHit(all[j], *distances++, active);
    }
}
