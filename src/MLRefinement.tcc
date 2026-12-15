// Fitch sets for internal gap boundaries. Both ends count equally so reversing
// the columns leaves the evidence unchanged. A run contributes at most two bits.
// Both bits clear means unknown (terminal missing data, extension or tie).
AbsNeighbourJoining(void)::gapProfiles() {
    const int64_t stride = (nPos + 63) / 64;
    if (gapDown.empty()) {
        gapDown.resize(maxnode * stride);
        gapUp.resize((maxnode - nSeqs) * stride);
        for (int64_t leaf = 0; leaf < nSeqs; ++leaf) {
            const char *c = profiles[leaf].codes;
            int64_t last = nPos;
            while (last && c[last - 1] == NOCODE) --last;
            int64_t first = 0;
            while (first < last && c[first] == NOCODE) ++first;
            for (int64_t p = first + 1; p < last; ++p) {
                const bool left = c[p - 1] == NOCODE, right = c[p] == NOCODE;
                if (left && right) continue;
                auto &block = gapDown[leaf * stride + p / 64];
                (left != right ? block.boundary : block.match) |= uint64_t(1) << (p % 64);
            }
        }
    }
    auto down = [&](int64_t node) { return gapDown.data() + node * stride; };
    auto up = [&](int64_t node) { return gapUp.data() + (node - nSeqs) * stride; };
    auto merge = [&](GapBlock *dest, const GapBlock *a, const GapBlock *b) {
        for (int64_t k = 0; k < stride; ++k) {
            const uint64_t x = a[k].boundary | b[k].boundary, y = a[k].match | b[k].match;
            dest[k] = {x & ~y, y & ~x};
        }
    };
    TreeLikelihoodWork work;
    collectLikelihoodNodes(work);
    work.nodes.pop_back(); // exclude the three-way root
    for (auto node : work.nodes) {
        merge(down(node), down(child[node].child[0]), down(child[node].child[1]));
    }
    for (auto it = work.nodes.rbegin(); it != work.nodes.rend(); ++it) {
        int64_t ids[4];
        setupABCD(*it, nullptr, nullptr, ids, true);
        merge(up(*it), down(ids[2]), parent[*it] == root ? down(ids[3]) : up(ids[3]));
    }
}

AbsNeighbourJoining(void)::gapScores(int64_t node, const int64_t ids[4], double votes[3]) const {
    std::fill_n(votes, 3, 0.0);
    if (gapDown.empty()) return;
    const int64_t stride = (nPos + 63) / 64;
    const auto *a = gapDown.data() + ids[0] * stride, *b = gapDown.data() + ids[1] * stride;
    const auto *c = gapDown.data() + ids[2] * stride;
    const auto *d = parent[node] == root ? gapDown.data() + ids[3] * stride
                                         : gapUp.data() + (ids[3] - nSeqs) * stride;
    for (int64_t k = 0; k < stride; ++k) {
        auto count = [](GapBlock w, GapBlock x, GapBlock y, GapBlock z) {
            const uint64_t split = (w.boundary & x.boundary & y.match & z.match) |
                                   (w.match & x.match & y.boundary & z.boundary);
            return std::bitset<64>(split).count();
        };
        votes[0] += count(a[k], b[k], c[k], d[k]);
        votes[1] += count(a[k], c[k], b[k], d[k]);
        votes[2] += count(a[k], d[k], b[k], c[k]);
    }
    // A 2:2 character favors one split by a single parsimony step. Cap the
    // total bonus below the existing threshold for a significant ML move.
    for (int j = 0; j < 3; ++j)
        votes[j] = Constants::treeLogLkDelta * votes[j] / (1.0 + votes[j]);
}

// Radius-two SPR on (((A,B),C),D),E. First force AC or CB together,
// then let a quartet search move the displaced clade to either D or E.
// Neither intermediate NNI has to improve the score on its own.
AbsNeighbourJoining(void)::tryMLReattachments(const std::vector<NNIStats> &stats) {
    // The five-clade comparison uses unconstrained protein likelihoods.
    if (nCons || options.nCodes != 20 || rates.rates.size() == 1) return;
    PhaseTimer timer(timing.ml_nni);
    // u joins a,b. v joins u,c. d is the sibling of v, e is the outside.
    // Each group of three compares the original cherry with both alternatives.
    struct Trial {
        int64_t a, b, c, d, e, u, v;
        double cherry, score[3];
        numeric_t lengths[5];
        NNI choice;
    };
    std::vector<Trial> trials;
    for (int64_t u = nSeqs; u < maxnode; ++u) {
        if (u == root || parent[u] == root) continue;
        const int64_t v = parent[u];
        const double x = stats[u].support, y = stats[v].support;
        if (std::max(x, y) > Constants::closeLogLkLimit) continue;
        int64_t ids[4];
        setupABCD(v, nullptr, nullptr, ids, true);
        const int64_t a = child[u].child[0], b = child[u].child[1], c = sibling(u);
        // Inside the tree, two adjacent weak splits can mask one another.
        // Allow them to share one likelihood budget when all five flanking
        // groups are internal. Keep the unresolved-edge test near the tips.
        if (std::min(x, y) > Constants::treeLogLkDelta &&
            (x + y > Constants::closeLogLkLimit || std::min({a, b, c, ids[2], ids[3]}) < nSeqs)) continue;
        trials.push_back({a, b, c, ids[2], ids[3], u, v});
        trials.push_back({a, c, b, ids[2], ids[3], u, v});
        trials.push_back({c, b, a, ids[2], ids[3], u, v});
    }
    if (trials.empty()) return;

    // Evaluate a read-only snapshot. Only build ancestors of targeted nodes.
    recomputeMLProfiles();
    std::vector<std::vector<int64_t>> levels;
    std::vector<int> depth(maxnode), slot(maxnode);
    int slots = 0;
    for (size_t i = 0; i < trials.size(); i += 3) {
        std::vector<int64_t> path;
        for (int64_t p = parent[trials[i].v]; p != root && !slot[p]; p = parent[p])
            path.push_back(p);
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            const int64_t p = *it;
            const int level = depth[parent[p]];
            if (level == (int) levels.size()) levels.emplace_back();
            levels[level].push_back(p);
            depth[p] = level + 1;
            slot[p] = -(++slots);
        }
    }
    for (auto &t : trials) {
        t.lengths[0] = branchlength[t.u];
        t.lengths[1] = branchlength[t.c];
        t.lengths[2] = branchlength[t.d];
        t.lengths[3] = branchlength[t.e];
        t.lengths[4] = branchlength[t.v];
    }
#if USE_CUDA
    if (deviceML && nPos + 40 * rates.rates.size() + 1 <= 6144) {
        // Temporary cherries live after all ancestor slots in the quartet arena.
        const int width = std::min<size_t>(256, trials.size());
        auto &search = cudaQuartets(width, slots + width);
        auto *jobs = search.jobs();
        for (const auto &level : levels) {
            int n = 0;
            for (int64_t p : level) {
                int64_t ids[4];
                setupABCD(p, nullptr, nullptr, ids, true);
                auto &q = jobs[n++];
                q.node[0] = slot[p];
                q.node[2] = ids[2];
                q.node[3] = parent[p] == root ? int(ids[3]) : slot[ids[3]];
                q.length[2] = branchlength[ids[2]];
                q.length[3] = branchlength[ids[3]];
                if (n == width) {
                    search.prepareUp(n);
                    n = 0;
                }
            }
            if (n) search.prepareUp(n);
        }
        for (size_t first = 0; first < trials.size(); first += width) {
            const int count = std::min<size_t>(width, trials.size() - first);
            for (int i = 0; i < count; ++i) {
                const auto &t = trials[first + i];
                auto &q = jobs[i];
                std::fill_n(q.votes, 3, 0.0);
                q.node[0] = -(slots + i + 1);
                q.node[2] = t.a;
                q.node[3] = t.b;
                q.length[2] = branchlength[t.a];
                q.length[3] = branchlength[t.b];
            }
            search.scoreCherries(count);
            for (int i = 0; i < count; ++i) {
                auto &t = trials[first + i];
                auto &q = jobs[i];
                t.cherry = q.loglk[0];
                q.node[1] = t.c;
                q.node[2] = t.d;
                q.node[3] = parent[t.v] == root ? int(t.e) : slot[t.e];
                std::copy_n(t.lengths, 5, q.length);
            }
            search.optimizeNNI(count);
            for (int i = 0; i < count; ++i) {
                auto &t = trials[first + i];
                t.choice = NNI(jobs[i].choice);
                std::copy_n(jobs[i].loglk, 3, t.score);
                std::copy_n(jobs[i].length, 5, t.lengths);
            }
        }
    } else
#endif
    {
#if USE_CUDA
        hostML();
#endif
        std::vector<std::unique_ptr<Profile>> up(maxnodes);
        #pragma omp parallel if(options.threadsLevel && options.verbose <= 1)
        {
            for (const auto &level : levels) {
                #pragma omp for schedule(static)
                for (int64_t i = 0; i < (int64_t) level.size(); ++i) {
                    int64_t p = level[i], ids[4];
                    Profile *q[4];
                    setupABCD(p, q, up.data(), ids, true);
                    up[p] = make_unique2<Profile>(nPos, 0);
                    posteriorProfile(*up[p], *q[2], *q[3], branchlength[ids[2]], branchlength[ids[3]]);
                }
            }
            Profile cherry(nPos, 0, nPos * nCodeSize);
            #pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < (int64_t) trials.size(); ++i) {
                auto &t = trials[i];
                const double la = branchlength[t.a], lb = branchlength[t.b];
                posteriorProfile(cherry, profiles[t.a], profiles[t.b], la, lb);
                t.cherry = pairLogLk(profiles[t.a], profiles[t.b], la + lb, nullptr);
                Profile *q[4] = {&cherry, &profiles[t.c], &profiles[t.d],
                                 parent[t.v] == root ? &profiles[t.e] : up[t.e].get()};
                const double noBonus[3] = {};
                t.choice = MLQuartetNNI(q, t.score, t.lengths, false, noBonus);
            }
        }
    }

    // Include the likelihood of the collapsed pair. The winner must beat
    // the current arrangement and every evaluated single NNI on either edge.
    std::vector<std::pair<double, size_t>> offers;
    for (size_t i = 0; i < trials.size(); i += 3) {
        const auto &original = trials[i];
        double best = original.cherry + *std::max_element(original.score, original.score + 3);
        for (size_t j = i + 1; j < i + 3; ++j)
            best = std::max(best, trials[j].cherry + trials[j].score[ABvsCD]);
        for (size_t j = i + 1; j < i + 3; ++j) {
            const auto &t = trials[j];
            const double gain = t.cherry + t.score[t.choice] - best;
            if (t.choice != ABvsCD && gain > Constants::treeLogLkDelta)
                offers.emplace_back(-gain, j);
        }
    }
    if (offers.empty()) {
        if (options.verbose) log << "ML radius-2: " << trials.size() / 3 << " targets, no offers\n";
        return;
    }

    const double before = treeLogLk(nullptr);
    // Retain only mutually disjoint proposals, breaking ties by trial order.
    auto oldChild = child;
    auto oldParent = parent;
    auto oldLength = branchlength;
    std::sort(offers.begin(), offers.end());
    std::vector<ibool> used(maxnode);
    int64_t moves = 0;
    for (const auto &offer : offers) {
        const auto &t = trials[offer.second];
        if (used[t.a] || used[t.b] || used[t.c] || used[t.d] || used[t.e] ||
            used[t.u] || used[t.v]) continue;
        for (auto p : {t.a, t.b, t.c, t.d, t.e, t.u, t.v}) used[p] = true;
        const int64_t c = sibling(t.u);
        replaceChild(t.u, t.c, c);
        replaceChild(t.v, c, t.c);
        const int64_t swap = t.choice == ACvsBD ? t.c : t.u;
        replaceChild(t.v, swap, t.d);
        replaceChild(parent[t.v], t.d, swap);
        // MLQuartetNNI gives the winning lengths in its own A,B,C,D order.
        branchlength[t.u] = t.lengths[0];
        branchlength[t.c] = t.lengths[t.choice == ACvsBD ? 2 : 3];
        branchlength[t.d] = t.lengths[t.choice == ACvsBD ? 1 : 2];
        branchlength[t.e] = t.lengths[t.choice == ACvsBD ? 3 : 1];
        branchlength[t.v] = t.lengths[4];
        ++moves;
    }
    // Approximate posterior profiles and disjoint edits can still interact.
    // Commit the batch only if the full tree improves at the same CAT rates.
    recomputeMLProfiles();
    const double after = treeLogLk(nullptr);
    if (!(after > before)) {
        child.swap(oldChild);
        parent.swap(oldParent);
        branchlength.swap(oldLength);
        recomputeMLProfiles();
        moves = 0;
    }
    if (options.verbose) log << "ML radius-2: " << trials.size() / 3 << " targets, "
                             << moves << " kept, proposed delta " << after - before << "\n";
}
