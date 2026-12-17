// Fitch sets for internal gap boundaries. Both ends count equally so reversing
// the columns leaves the evidence unchanged. A run contributes at most two bits.
// Both bits clear means unknown (terminal missing data, extension or tie).
AbsNeighbourJoining(void)::gapProfiles() {
    const int64_t stride = (nPos + 63) / 64;
    if (gapDown.empty()) {
        gapDown.resize(maxnode * stride);
        gapUp.resize((maxnode - nSeqs) * stride);
        #pragma omp parallel for schedule(static) if(options.verbose <= 1 && nSeqs * nPos >= 65536 && !omp_in_parallel())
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

// Collapse a path starting at a weak edge into a quartet. At each depth compare the
// original path to pruning either child of its first node and attaching it
// at the far end. No intermediate swap has to improve the likelihood.
AbsNeighbourJoining(void)::tryMLReattachments(const std::vector<NNIStats> &stats) {
    // Path comparisons use unconstrained protein likelihoods.
    if (nCons || options.nCodes != 20 || rates.rates.size() == 1) return;
    PhaseTimer timer(timing.ml_nni);
    struct Trial {
        int64_t a, b, c, d, e, u, v;
        double cherry, score[3];
        numeric_t lengths[5];
        NNI choice;
    };
    constexpr int radius = 10;
    struct Route {
        int depth;
        int64_t node[radius - 1], side[radius - 1];
    };
    // Count both sides of the central splits. A chain of tiny pendant
    // groups is already covered by the two-edge search and the final NNI.
    TreeLikelihoodWork order;
    collectLikelihoodNodes(order);
    std::vector<int64_t> size(maxnode, 1);
    for (auto p : order.nodes)
        if (p != root) size[p] = size[child[p].child[0]] + size[child[p].child[1]];
    constexpr int64_t minSide = 2 * radius;
    std::vector<Route> routes;
    std::vector<Trial> trials;
    for (int depth = 1; depth < radius; ++depth) {
        for (int64_t start = nSeqs; start < maxnode; ++start) {
            if (start == root || (depth > 1 && size[start] < minSide)) continue;
            const int64_t a = child[start].child[0], b = child[start].child[1];
            // Only the attachment needs to be ambiguous. A subtree in the
            // wrong place can be separated from its destination by a run
            // of well-supported edges in the remaining tree.
            if (stats[start].support > Constants::closeLogLkLimit) continue;
            Route path{depth};
            int64_t v = start;
            int k = 0;
            for (; k < depth && parent[v] != root; ++k) {
                path.node[k] = v;
                path.side[k] = sibling(v);
                v = parent[v];
                if (depth == 1 && stats[v].support > Constants::closeLogLkLimit) break;
            }
            if (k != depth) continue;
            const int64_t u = path.node[depth - 1], c = path.side[depth - 1];
            int64_t ids[4];
            setupABCD(v, nullptr, nullptr, ids, true);
            if (depth == 1) {
                // Keep the original two-edge test for unresolved splits near tips.
                const double x = stats[u].support, y = stats[v].support;
                if (std::min(x, y) > Constants::treeLogLkDelta &&
                    (x + y > Constants::closeLogLkLimit || std::min({a, b, c, ids[2], ids[3]}) < nSeqs)) continue;
            } else if (nSeqs - size[v] < minSide ||
                       std::min(size[a], size[b]) + size[path.side[0]] < minSide) continue;
            routes.push_back(path);
            trials.push_back({a, b, c, ids[2], ids[3], u, v});
            trials.push_back({a, path.side[0], b, ids[2], ids[3], u, v});
            trials.push_back({b, path.side[0], a, ids[2], ids[3], u, v});
        }
    }
    // A pruned path omits the first internal node, so its two incident
    // lengths add. The remaining side branches shift down by one slot.
    auto merge = [&](size_t i, int k, int64_t &right, double &length) {
        const auto &r = routes[i / 3];
        const bool shifted = (i % 3 != 0 && r.depth > 1);
        if (k == 0) {
            right = trials[i].b;
            length = branchlength[trials[i].a];
            if (shifted) length += branchlength[r.node[0]];
        } else {
            const int j = k - 1 + shifted;
            right = r.side[j];
            length = branchlength[r.node[j]];
        }
    };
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
    if (deviceML && rates.rates.size() <= CudaQuartets::maxRateCategories) {
        // Temporary cherries live after all ancestor slots in the quartet arena.
        const int width = std::min<size_t>(std::min(256, quartetBatchLimit()), trials.size());
        auto &search = cudaQuartets(width, slots + 2 * width);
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
        for (size_t first = 0; first < trials.size();) {
            const int depth = routes[first / 3].depth;
            int count = 1;
            while (count < width && first + count < trials.size() &&
                   routes[(first + count) / 3].depth == depth) ++count;
            // Alternate two rows of temporary profiles as each path
            // grows. All candidates see the same input tree.
            for (int k = 0; k < depth; ++k) {
                for (int i = 0; i < count; ++i) {
                    auto &q = jobs[i];
                    int64_t right;
                    merge(first + i, k, right, q.length[2]);
                    q.node[2] = k ? q.node[0] : int(trials[first + i].a);
                    q.node[0] = -(slots + (k % 2) * width + i + 1);
                    q.node[3] = right;
                    q.length[3] = branchlength[right];
                }
                search.scoreCherries(count);
                for (int i = 0; i < count; ++i) trials[first + i].cherry += jobs[i].loglk[0];
            }
            for (int i = 0; i < count; ++i) {
                auto &t = trials[first + i];
                auto &q = jobs[i];
                std::fill_n(q.votes, 3, 0.0);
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
            first += count;
        }
    } else
#endif
    {
#if USE_CUDA
        hostML();
#endif
        std::vector<std::unique_ptr<Profile>> up(maxnodes);
        #pragma omp parallel if(options.threadsLevel && options.verbose <= 1 && !parallelSites())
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
            Profile even(nPos, 0, nPos * nCodeSize), odd(nPos, 0, nPos * nCodeSize);
            #pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < (int64_t) trials.size(); ++i) {
                auto &t = trials[i];
                Profile *left = &profiles[t.a];
                for (int k = 0; k < routes[i / 3].depth; ++k) {
                    int64_t right;
                    double length;
                    merge(i, k, right, length);
                    auto &out = k % 2 ? odd : even;
                    posteriorProfile(out, *left, profiles[right], length, branchlength[right]);
                    t.cherry += pairLogLk(*left, profiles[right], length + branchlength[right], nullptr);
                    left = &out;
                }
                Profile *q[4] = {left, &profiles[t.c], &profiles[t.d],
                                 parent[t.v] == root ? &profiles[t.e] : up[t.e].get()};
                const double noBonus[3] = {};
                t.choice = MLQuartetNNI(q, t.score, t.lengths, false, noBonus);
            }
        }
    }

    // Include the collapsed path. Each proposal must beat every NNI
    // at the original endpoint and both unexchanged reattachments.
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
        if (options.verbose) log << "ML reattachments: " << trials.size() / 3 << " targets, no offers\n";
        return;
    }

    const double before = treeLogLk(nullptr);
    // Retain only mutually disjoint proposals, breaking ties by trial order.
    auto oldChild = child;
    auto oldParent = parent;
    auto oldLength = branchlength;
    std::sort(offers.begin(), offers.end());
    std::vector<ibool> used(maxnode);
    int64_t moves = 0, wider = 0;
    for (const auto &offer : offers) {
        const auto &t = trials[offer.second];
        const auto &r = routes[offer.second / 3];
        bool overlap = used[t.a] || used[t.c] || used[t.d] || used[t.e] || used[t.v];
        for (int k = 0; k < r.depth; ++k) overlap |= used[r.node[k]] || used[r.side[k]];
        if (overlap) continue;
        for (auto p : {t.a, t.c, t.d, t.e, t.v}) used[p] = true;
        if (r.depth > 1) branchlength[t.a] += branchlength[r.node[0]];
        int64_t old = t.c;
        for (int k = 0; k < r.depth; ++k) {
            used[r.node[k]] = used[r.side[k]] = true;
            replaceChild(r.node[k], old, r.side[k]);
            if (k + 1 < r.depth) branchlength[r.node[k]] = branchlength[r.node[k+1]];
            old = r.side[k];
        }
        replaceChild(t.v, old, t.c);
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
        wider += r.depth > 1;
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
        moves = wider = 0;
    }
    if (options.verbose) log << "ML reattachments: " << trials.size() / 3 << " targets, "
                             << moves << " kept (" << wider << " beyond radius 2), proposed delta " << after - before << "\n";
}
