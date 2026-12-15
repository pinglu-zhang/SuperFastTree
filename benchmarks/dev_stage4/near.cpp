// Measure the minimum number of misplaced leaves for each reference split.
// This diagnostic shares the scorer's parsing and identity checks only.
#define main score_main
#include "../dev_largescale/score/fast_score_unified.cpp"
#undef main

int main(int argc, char **argv) {
    File truth(argv[1]);
    Reference ref{Tree(truth)};
    for (int i = 2; i < argc; ++i) {
        File input(argv[i]);
        Tree pred(input);
        Phyla ph;
        compare(ref, pred, ph);
        vector<int> rank;
        for (auto name : pred.labels) rank.push_back(ref.names.lookup(name));
        vector<int> prefix(ref.n + 1);
        for (auto s : ref.splits) {
            int n = s.hi + 1 - s.lo;
            if (!s.hi || min(n, ref.n - n) < (ref.n < 20000 ? 250 : 1000)) continue;
            for (int j = 0; j < ref.n; ++j)
                prefix[j+1] = prefix[j] + (rank[j] >= s.lo && rank[j] <= s.hi);
            int distance = ref.n, conflicts = 0;
            for (auto [a,b] : pred.edges) {
                const int count = b - a;
                if (count < 2 || count > ref.n - 2) continue;
                const int both = prefix[b] - prefix[a];
                const int diff = count + n - 2 * both;
                distance = min({distance, diff, ref.n - diff});
                conflicts += both > 0 && both < count && both < n && ref.n - count > n - both;
            }
            cout << path(argv[i]).stem().string() << '\t' << s.lo << '\t' << s.hi << '\t'
                 << min(n,ref.n-n) << '\t' << distance << '\t' << conflicts << '\n';
        }
    }
}
