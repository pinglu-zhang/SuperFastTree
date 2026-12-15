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
    auto &rows = gpu->rows;
    rows.clear();
    if (hits.size() < 64) return false;
    const auto needsDistance = [&](const Besthit &h) {
        return changedOnly ? h.dist == (numeric_t) -1e20 : h.dist < 0;
    };
    const int64_t stale = active + (int64_t) (active * options.staleOutLimit);
    int changed = 0, expired = 0;
    for (const auto &h : hits) {
        changed += needsDistance(h);
        expired += nOutDistActive[h.j] > stale;
    }
    // Only actual scans count toward the offload threshold. Small rows use
    // the host profiles, which the join maintains for BIONJ in any case.
    // Piggyback a few stale partners when both rows fit the short-pair kernel.
    const bool scan = changed >= 64;
    const bool refresh = expired >= 64 || (scan && expired && changed + expired < 256);
    if (!scan && !refresh) return false;
    auto &ids = gpu->cols;
    ids.clear();
    for (const auto &h : hits)
        if ((scan && needsDistance(h)) || (refresh && nOutDistActive[h.j] > stale)) ids.push_back(h.j);
    if (refresh) rows.push_back(-1);
    if (scan) rows.push_back(hits.front().i);
    gpu->submit(rows.data(), rows.size(), ids.data(), ids.size());
    return true;
}

AbsNeighbourJoining(void)::finishCandidates(std::vector<Besthit> &hits, int64_t active, bool changedOnly) {
    const bool refresh = gpu->rows.front() == -1, scan = gpu->rows.back() >= 0;
    const int64_t stale = active + (int64_t) (active * options.staleOutLimit);
    const auto *distances = gpu->collect();
    const auto *scores = distances + (refresh ? gpu->cols.size() : 0);
    int k = 0;
    for (auto &h : hits) {
        const bool update = refresh && nOutDistActive[h.j] > stale;
        const bool score = changedOnly ? h.dist == (numeric_t) -1e20 : h.dist < 0;
        if (update) finishCudaOut(h.j, distances[k], active);
        if (scan && score) finishCudaHit(h, scores[k], active);
        else if (score) setDistCriterion(active, h);
        else setCriterion(active, h);
        k += update || (scan && score);
    }
}

AbsNeighbourJoining(void)::refreshDistances(int64_t node, int64_t active, std::vector<Besthit> &all) {
    auto &ids = gpu->cols;
    ids.clear();
    for (int j = 0; j < maxnode; ++j) {
        if (parent[j] < 0) ids.push_back(j);
        else all[j] = {-1, -1, 0, (numeric_t) 1e20, (numeric_t) 1e20};
    }
    const int rows[] = {-1, int(node)};
    const auto *distances = gpu->pairs(rows, 2, ids.data(), ids.size());
    for (int j : ids) {
        const auto &d = *distances++;
        if (nOutDistActive[j] == active) continue;
        finishCudaOut(j, d, active);
    }
    for (int j : ids) {
        all[j].i = node;
        all[j].j = j;
        finishCudaHit(all[j], *distances++, active);
    }
}
