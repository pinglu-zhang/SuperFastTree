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

AbsNeighbourJoining(void)::finishCudaOut(int node, const CudaDistance &d, int64_t active) {
    Besthit hit{};
    hit.weight = d.weight ? d.weight : 0.01;
    hit.dist = d.weight ? d.top / d.weight : 1.0;
    finishOutDistance(node, active, hit);
}

AbsNeighbourJoining(bool)::batchCandidates(std::vector<Besthit> &hits, int64_t active, bool changedOnly) {
    if (!queueCandidates(hits, active, changedOnly)) return false;
    finishCandidates(hits, active, changedOnly);
    return true;
}

AbsNeighbourJoining(bool)::queueCandidates(const std::vector<Besthit> &hits, int64_t active, bool changedOnly) {
    gpu->outCount = -1;
    if (hits.size() < 32) return false;
    const auto needsDistance = [&](const Besthit &h) {
        return changedOnly ? h.dist == (numeric_t) -1e20 : h.dist < 0;
    };
    const int64_t stale = active + (int64_t) (active * options.staleOutLimit);
    // Pack two unequal rows into one queue. In a long join list even a
    // handful of stale partners used to force serial CPU profile scans.
    auto &ids = gpu->cols;
    ids.clear();
    for (const auto &h : hits)
        if (nOutDistActive[h.j] > stale) ids.push_back(h.j);
    const int expired = ids.size();
    for (const auto &h : hits)
        if (needsDistance(h)) ids.push_back(h.j);
    if (ids.size() < 32) return false;
    gpu->outCount = expired;
    gpu->submitCandidates(hits.front().i, expired);
    return true;
}

AbsNeighbourJoining(void)::finishCandidates(std::vector<Besthit> &hits, int64_t active, bool changedOnly) {
    const auto *result = gpu->collect();
    for (int k = 0; k < gpu->outCount; ++k)
        finishCudaOut(gpu->cols[k], *result++, active);
    for (auto &h : hits) {
        if (changedOnly ? h.dist == (numeric_t) -1e20 : h.dist < 0)
            finishCudaHit(h, *result++, active);
        else setCriterion(active, h);
    }
}

AbsNeighbourJoining(void)::refreshDistances(int64_t node, int64_t active, std::vector<Besthit> &all) {
    auto &ids = gpu->cols;
    ids.clear();
    for (int j = 0; j < maxnode; ++j)
        if (parent[j] < 0) ids.push_back(j);
    const int rows[] = {-1, int(node)};
    const auto *distances = gpu->pairs(rows, 2, ids.data(), ids.size());
    for (int j : ids) {
        const auto &d = *distances++;
        if (nOutDistActive[j] == active) continue;
        finishCudaOut(j, d, active);
    }
    // Only the active prefix participates in the subsequent top-k
    // selection. Preserve node order and a sentinel tail for short lists.
    all.resize(active);
    for (int i = 0; i < active; ++i) {
        all[i].i = node;
        all[i].j = ids[i];
        finishCudaHit(all[i], *distances++, active);
    }
}
