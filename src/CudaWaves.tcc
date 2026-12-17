AbsNeighbourJoining(veryfasttree::CudaDistanceMatrix)::cudaDistanceMatrix() const {
    CudaDistanceMatrix matrix;
    for (int i = 0; i < 20; ++i) {
        matrix.eigen[i] = distanceMatrix.eigenval[i];
        matrix.total[i] = distanceMatrix.eigentot[i];
        std::copy_n(distanceMatrix.distances[i], 20, matrix.distance[i]);
        std::copy_n(distanceMatrix.codeFreq[i], 20, matrix.freq[i]);
    }
    return matrix;
}

AbsNeighbourJoining(void)::transferMinimum(CudaMinimum &engine, bool upload) {
    auto *staging = engine.stage();
    for (int first = nSeqs; first < maxnode; first += engine.chunk()) {
        int count = std::min<int64_t>(engine.chunk(), maxnode - first);
        if (!upload) engine.transfer(first, count, false);
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < count; ++j) {
            if (first + j == root) continue;
            auto &p = profiles[first + j];
            auto *sites = staging + j * nPos;
            int64_t packed = 0;
            if (upload) {
                for (int64_t i = 0; i < nPos; ++i) {
                    sites[i].code = p.codes[i];
                    sites[i].weight = p.weights[i];
                    const auto *v = getFreq(p, i, packed);
                    if (v) std::copy_n(v, 20, sites[i].freq);
                }
            } else {
                p.nVectors = 0;
                for (int64_t i = 0; i < nPos; ++i) {
                    p.codes[i] = sites[i].code;
                    p.weights[i] = sites[i].weight;
                    p.nVectors += sites[i].code == NOCODE && sites[i].weight > 0;
                }
                size_t needed = p.nVectors * nCodeSize;
                if (p.vectorsSize != needed) p.setVectorSize(needed, 0, true);
                for (int64_t i = 0; i < nPos; ++i) {
                    auto *v = getFreq(p, i, packed);
                    if (v) std::copy_n(sites[i].freq, 20, v);
                }
            }
        }
        if (upload) engine.transfer(first, count, true);
    }
}

// One cursor per independent cut. A pass advances each cursor to the next
// postorder event before submitting a batch, preserving the serial visit order
// inside a cut even when a swap moves an unvisited branch.
AbsNeighbourJoining(bool)::cudaWaves(const std::vector<int64_t> &cuts, std::vector<ibool> &traversal,
                                      bool ml, std::vector<NNIStats> *stats, int64_t &done,
                                      int64_t &changes, double &maxDelta) {
    const bool nni = stats != nullptr;
    // Keep verbose > 1 on the CPU path so detailed per-operation counters stay exact.
    if (options.extension != "CUDA" || sizeof(numeric_t) != sizeof(double) || nCons ||
        options.nCodes != 20 || options.diskComputing || options.verbose > 1 ||
        options.slow || cuts.empty()) return false;
    // The frontier is fixed by the topology, independent of OpenMP.
    if (cuts.size() < 16) return false;
    if (ml) {
        if (!transmat || options.fastexp || rates.rates.size() > CudaQuartets::maxRateCategories) return false;
        // An off-device CAT tail is already mapped into host memory.
        // Stream independent cuts through the available quartet scratch.
        // The collar stays frozen across batches just as in one wide wave.
        if (cudaLikelihood().spilled()) {
            runCudaCuts(cuts, traversal, true, stats, done, changes, maxDelta, likelihood->waveCapacity());
            fetchCollar(traversal);
            return true;
        }
        // Each wave needs a dependent round trip, even when a single cut
        // remains. Estimate its useful width from the unpruned subtrees.
        // Choose the backend before allocating ancestor slots so a change
        // of backend never discards a live up-profile after a swap.
        const size_t minWidth = std::max(16, 8 * options.threads);
        if (cuts.size() < minWidth || cuts.size() > size_t(quartetBatchLimit())) return false;
        // A pruned round with a resident tree only exchanges the collar.
        // Switching to CPU here would download every stale profile and
        // upload the entire tree on the next unpruned round.
        if (nni && options.fastNNI && !deviceML) {
            size_t active = 0;
            for (int cut : cuts) {
                bool ready = false;
                for (int j = 0; j < child[cut].nChild; ++j) {
                    const auto &direct = child[child[cut].child[j]];
                    for (int k = 0; k < direct.nChild; ++k) {
                        const int branch = direct.child[k];
                        ready |= branch >= nSeqs && !traversal[branch];
                    }
                }
                active += ready;
            }
            if (active < minWidth) return false;
        }
    } else {
        if (!distanceMatrix || options.bionj || options.threads >= 8) return false;
        // ME scores just six distances per quartet and transfers both
        // directions of the dense tree. Thin or pruned rounds favor SIMD.
        if (cuts.size() < 128 || std::count(traversal.begin(), traversal.end(), ibool(true)) * 4 > nSeqs)
            return false;
        if (!CudaMinimum::fits(nSeqs, nPos)) return false;
    }

    // Whole subtrees are independent up to the frozen cut. Give long
    // dependency chains to host workers and leave the wider, shorter
    // batches on the device. Sparse passes keep their resident profiles.
    if (!ml || options.threads < 4 ||
        (nni && std::count(traversal.begin(), traversal.end(), ibool(true)) * 2 > nSeqs)) {
        runCudaCuts(cuts, traversal, ml, stats, done, changes, maxDelta);
        if (ml) fetchCollar(traversal);
        return true;
    }

    // The planner already orders cuts by descending work. Collect all
    // profiles under each selected cut, including pruned siblings that
    // might be visited later after a swap. The boundary is read-only.
    cudaTree();
    std::vector<int> owned, missing;
    std::vector<ibool> seen(maxnode);
    const int workers = options.threads - 1;
    // Balance host and device work across independent cuts: NNI evaluates up to
    // three trial topologies per wave on GPU while CPU workers can exit early,
    // so device work is weighted conservatively relative to regular length sweeps.
    constexpr int kDeviceNniWorkerEquiv = 4;
    constexpr int kDeviceLenWorkerEquiv = 12;
    const int deviceWorkers = nni ? kDeviceNniWorkerEquiv : kDeviceLenWorkerEquiv;
    const int64_t target = nSeqs * workers / (workers + deviceWorkers);
    int count = 0;
    while (count + 1 < int(cuts.size()) && int64_t(owned.size()) < target) {
        const int cut = cuts[count++];
        const size_t first = owned.size();
        auto append = [&](int node) {
            for (int j = 0; j < child[node].nChild; ++j) {
                const int v = child[node].child[j];
                if (v >= nSeqs) owned.push_back(v);
            }
        };
        append(cut);
        for (size_t j = first; j < owned.size(); ++j) append(owned[j]);
        for (int p = parent[cut]; p >= 0 && !seen[p]; p = parent[p]) {
            seen[p] = true;
            for (int j = 0; j < child[p].nChild; ++j) {
                const int v = child[p].child[j];
                if (v >= nSeqs && staleML[v]) missing.push_back(v);
            }
        }
    }
    for (int v : owned) if (staleML[v]) missing.push_back(v);
    transferML(missing, false);
    std::vector<int64_t> deviceCuts(cuts.begin() + count, cuts.end());
    int64_t hostDone = 0, hostChanges = 0;
    double hostMax = 0;
    #pragma omp parallel
    {
        // No barrier after master. Each worker owns a private ancestor
        // cache and writes only descendants of its current cut.
        #pragma omp master
        { runCudaCuts(deviceCuts, traversal, true, stats, done, changes, maxDelta); }
        std::vector<std::unique_ptr<Profile>> up(maxnodes);
        int64_t completed = 0, pending = 0, swaps = 0;
        double gain = 0;
        #pragma omp for schedule(dynamic, 1)
        for (int s = 0; s < count; ++s) {
            const int cut = cuts[s];
            for (int j = 0; j < child[cut].nChild; ++j) {
                const int below = child[cut].child[j];
                if (nni) {
                    for (int k = 0; k < child[below].nChild; ++k) {
                        traverseNNI(completed, 0, 0, swaps, true, *stats, gain, child[below].child[k],
                                    up.data(), traversal, []{});
                    }
                } else {
                    traverseOptimizeAllBranchLengths(completed, pending, below, up.data(), traversal);
                }
            }
            for (int p = cut; p >= 0; p = parent[p]) up[p].reset();
        }
        #pragma omp critical
        {
            hostDone += completed + pending;
            hostChanges += swaps;
            hostMax = std::max(hostMax, gain);
        }
    }
    done += hostDone;
    changes += hostChanges;
    maxDelta = std::max(maxDelta, hostMax);
    transferML(owned, true);
    fetchCollar(traversal);
    return true;
}

AbsNeighbourJoining(void)::runCudaCuts(const std::vector<int64_t> &cuts, std::vector<ibool> &traversal,
                                        bool ml, std::vector<NNIStats> *stats, int64_t &done,
                                        int64_t &changes, double &maxDelta, int maxActive) {
    const bool nni = stats != nullptr;
    struct Cursor {
        int cut, next, branch, current;
        explicit Cursor(int c) : cut(c), next(0), branch(-1), current(-1) {}
    };
    const int width = maxActive > 0 ? std::min<int>(maxActive, cuts.size()) : int(cuts.size());
    std::vector<Cursor> cursors;
    cursors.reserve(width);
    for (int i = 0; i < width; ++i) cursors.emplace_back(cuts[i]);
    size_t nextCut = width;
    int capacity = std::min<int64_t>(nSeqs, 16 * width);
    CudaQuartets *search = nullptr;
    std::unique_ptr<CudaMinimum> minimum;
    if (ml) {
        search = &cudaQuartets(width, capacity);
    } else {
        std::vector<const char *> leaves(nSeqs);
        for (int i = 0; i < nSeqs; ++i) leaves[i] = profiles[i].codes;
        minimum.reset(new CudaMinimum(nSeqs, nPos, cudaDistanceMatrix(), leaves, width, capacity));
        transferMinimum(*minimum, true);
    }
    auto *jobs = ml ? search->jobs() : minimum->jobs();
    auto prepare = [&](int count) {
        if (ml) search->prepareUp(count);
        else minimum->prepareUp(count);
    };
    // Negative job IDs refer to live ancestor slots. Recycle on exactly the
    // same invalidations as getUpProfile(), including holes after a swap.
    std::vector<int> slots(maxnode), freeSlots;
    int allocated = 0;
    auto release = [&](int node) {
        if (slots[node]) {
            freeSlots.push_back(slots[node]);
            slots[node] = 0;
        }
    };
    std::vector<int> work, rising, refresh, ancestors;
    std::vector<int> level(maxnode);
    std::vector<std::vector<int>> levels;
    auto rebuild = [&](const std::vector<int> &nodes) {
        int j = 0;
        for (int node : nodes) {
            auto &q = jobs[j++];
            q.node[0] = node;
            if (ml) staleML[node] = true;
            for (int k = 0; k < 2; ++k) {
                int id = child[node].child[k];
                q.node[k + 2] = id;
                q.length[k + 2] = branchlength[id];
            }
        }
        if (j) prepare(j);
    };
    auto advance = [&](Cursor &c, bool &rises) {
        while (true) {
            if (c.current < 0) {
                if (!nni) {
                    if (c.next == child[c.cut].nChild) return false;
                    c.branch = child[c.cut].child[c.next++];
                } else {
                    // A direct child may have swapped its two children since
                    // the last call. Read its next child from the live topology.
                    while (c.next < 2 * child[c.cut].nChild) {
                        const int k = c.next++;
                        int direct = child[c.cut].child[k / 2];
                        if (child[direct].nChild) {
                            c.branch = child[direct].child[k % 2];
                            break;
                        }
                    }
                    if (c.branch < 0) return false;
                }
                c.current = c.branch;
            }
            c.current = traversePostorder(c.current, traversal, nni ? &rises : nullptr, c.branch);
            if (c.current < 0) c.branch = -1;
            if (c.current >= nSeqs) return true;
        }
    };

    for (;;) {
        work.clear();
        rising.clear();
        for (auto &cursor : cursors) {
            bool rises = false;
            while (!advance(cursor, rises)) {
                if (nextCut >= cuts.size()) {
                    cursor.current = -1;
                    break;
                }
                for (int j = 0; j < child[cursor.cut].nChild; ++j)
                    release(child[cursor.cut].child[j]);
                release(cursor.cut);
                cursor = Cursor(cuts[nextCut++]);
                rises = false;
            }
            if (cursor.current < nSeqs) continue;
            int node = cursor.current;
            if (rises) {
                for (int k = 0; k < 2; ++k) release(child[node].child[k]);
                release(node);
                rising.push_back(node);
            } else work.push_back(node);
        }
        if (work.empty() && rising.empty()) break;
        rebuild(rising);
        if (work.empty()) continue;

        // Cache the same holes as getUpProfile(), including holes above an
        // existing cache entry. Paths in the frozen collar can share entries.
        ancestors.clear();
        for (int node : work) {
            int p = nni ? parent[node] : node;
            if (slots[p]) continue;
            const auto start = ancestors.size();
            for (; p != root; p = parent[p]) {
                if (slots[p]) continue;
                if (freeSlots.empty()) slots[p] = -(++allocated);
                else {
                    slots[p] = freeSlots.back();
                    freeSlots.pop_back();
                }
                ancestors.push_back(p);
            }
            std::reverse(ancestors.begin() + start, ancestors.end());
        }
        if (allocated > capacity) {
            capacity = std::min<int64_t>(nSeqs, std::max(allocated, capacity + capacity / 2));
            if (ml) search->reserveUp(capacity);
            else minimum->reserveUp(capacity);
        }
        // Depth buckets are short lived, their backing storage is reusable.
        int depthCount = 0;
        for (int p : ancestors) {
            int depth = level[parent[p]];
            if (depth == int(levels.size())) levels.emplace_back();
            levels[depth].push_back(p);
            level[p] = depth + 1;
            depthCount = std::max(depthCount, depth + 1);
        }
        for (int d = 0; d < depthCount; ++d) {
            auto &batch = levels[d];
            int j = 0;
            for (int node : batch) {
                int64_t ids[4];
                setupABCD(node, nullptr, nullptr, ids, ml);
                auto &q = jobs[j++];
                q.node[0] = slots[node];
                q.node[2] = ids[2];
                q.node[3] = parent[node] == root ? int(ids[3]) : slots[ids[3]];
                q.length[2] = branchlength[ids[2]];
                q.length[3] = branchlength[ids[3]];
                level[node] = 0;
                if (j == width) {
                    prepare(j);
                    j = 0;
                }
            }
            if (j) prepare(j);
            batch.clear();
        }

        const int count = work.size();
        for (int j = 0; j < count; ++j) {
            int node = work[j];
            auto &q = jobs[j];
            const int a = child[node].child[0], b = child[node].child[1];
            q.node[0] = a;
            q.node[1] = b;
            q.length[0] = branchlength[a];
            q.length[1] = branchlength[b];
            if (nni) {
                const int c = sibling(node);
                q.node[2] = c;
                q.node[3] = slots[parent[node]];
                q.length[2] = branchlength[c];
                q.length[3] = branchlength[parent[node]];
                q.length[4] = branchlength[node];
                if (ml) {
                    const int64_t ids[] = {a, b, c, parent[node]};
                    gapScores(node, ids, q.votes);
                }
            } else {
                q.node[2] = slots[node];
                q.node[3] = node;
                q.length[2] = branchlength[node];
            }
        }
        done += count;
        if (!nni) {
            search->optimizeLengths(count);
            for (int j = 0; j < count; ++j) {
                int node = work[j];
                auto &q = jobs[j];
                branchlength[q.node[0]] = q.length[0];
                branchlength[q.node[1]] = q.length[1];
                branchlength[node] = q.length[2];
                staleML[node] = true;
                release(node);
            }
            continue;
        }
        const CudaDistance *dist = nullptr;
        if (ml) search->optimizeNNI(count);
        else dist = minimum->distances(count);
        refresh.clear();
        for (int j = 0; j < count; ++j) {
            const int node = work[j];
            const auto &q = jobs[j];
            int64_t ids[4] = {q.node[0], q.node[1], q.node[2], parent[node]};
            double criteria[3];
            numeric_t lengths[5];
            NNI choice;
            if (ml) {
                choice = NNI(q.choice);
                std::copy_n(q.loglk, 3, criteria);
                std::copy_n(q.length, 5, lengths);
            } else {
                Besthit hit[6];
                for (int k = 0; k < 6; ++k) {
                    const auto &d = dist[6 * j + k];
                    hit[k].weight = d.weight ? d.weight : 0.01;
                    hit[k].dist = d.weight ? d.top / d.weight : 1.0;
                }
                double d[6];
                finishPairDistances(hit, 4, d);
                choice = scoreNNI(nullptr, d, criteria);
                for (double &v : criteria) v = -v;
            }
            applyNNI(node, ids, choice, ml, lengths, criteria, *stats, changes, maxDelta);
            for (int k = 0; k < 3; ++k) release(ids[k]);
            if (choice != ABvsCD) {
                release(node);
                release(ids[3]);
                const int uncle = sibling(ids[3]);
                if (uncle >= 0) release(uncle);
                refresh.push_back(ids[3]);
            }
        }
        rebuild(work);
        rebuild(refresh);
    }
    if (ml) search->wait();
    else transferMinimum(*minimum, false);
}
