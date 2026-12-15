// Compare unrooted splits by exact intervals in the reference DFS leaf order.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string_view>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

using namespace std;
using filesystem::path;

struct File {
    string_view text;
    explicit File(const path &file) {
        size_t size = filesystem::file_size(file);
        int fd = open(file.c_str(), O_RDONLY);
        if (fd < 0) throw runtime_error("cannot open " + file.string());
        auto data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (data == MAP_FAILED) throw runtime_error("cannot map " + file.string());
        text = {static_cast<const char *>(data), size};
    }
    File(const File &) = delete;
    File &operator=(const File &) = delete;
    ~File() { munmap(const_cast<char *>(text.data()), text.size()); }
    operator string_view() const { return text; }
};

string_view take(string_view &s, char sep) {
    auto i = s.find(sep);
    auto head = s.substr(0, i);
    s = i == s.npos ? string_view{} : s.substr(i + 1);
    return head;
}

string_view trim(string_view s) {
    auto skip = [](char c) { return static_cast<unsigned char>(c) <= ' ' || c == '\'' || c == '"'; };
    while (!s.empty() && skip(s.front())) s.remove_prefix(1);
    while (!s.empty() && skip(s.back())) s.remove_suffix(1);
    return s;
}

// The staged Newicks have unescaped labels. Skip lengths and support values.
struct Tree {
    vector<string_view> labels;
    vector<pair<int, int>> edges;

    explicit Tree(string_view s) {
        // Bound initial reservations by the input size and grow on demand.
        labels.reserve(s.size() / sizeof(string_view));
        edges.reserve(labels.capacity());
        constexpr auto separator = [] {
            array<bool, 256> table{};
            table[','] = table[')'] = table[';'] = true;
            return table;
        }();
        vector<int> start;
        while (!s.empty() && s[0] != ';') {
            if (s[0] == '(') {
                start.push_back(labels.size());
                s.remove_prefix(1);
            } else if (s[0] == ',' || s[0] <= ' ') {
                s.remove_prefix(1);
            } else {
                size_t i = 1;
                while (i < s.size() && !separator[static_cast<unsigned char>(s[i])]) ++i;
                if (s[0] == ')') {
                    edges.emplace_back(start.back(), labels.size());
                    start.pop_back();
                } else {
                    auto colon = static_cast<const char *>(memrchr(s.data(), ':', i));
                    labels.push_back(trim(s.substr(0, colon ? colon - s.data() : i)));
                }
                s.remove_prefix(i);
            }
        }
    }
};

size_t capacity(size_t n) {
    size_t result = 2;
    while (result < 2 * n) result *= 2;
    return result;
}

struct Names {
    vector<string_view> labels;
    // Reject probing collisions by tag before touching a distant label.
    struct Bucket {
        int id = -1;
        unsigned tag = 0;
    };
    vector<Bucket> index;

    Bucket &find(string_view name, size_t hash) {
        auto i = hash & (index.size() - 1);
        while (index[i].id >= 0) {
            auto &slot = index[i];
            if (slot.tag == (hash >> 32) && labels[slot.id] == name) break;
            i = (i + 1) & (index.size() - 1);
        }
        return index[i];
    }

    int lookup(string_view name) {
        return find(name, hash<string_view>{}(name)).id;
    }

    void build() {
        index.resize(capacity(labels.size()));
        for (int i = 0; i < int(labels.size()); ++i) {
            size_t h = hash<string_view>{}(labels[i]);
            Bucket &slot = find(labels[i], h);
            if (slot.id >= 0) throw runtime_error("duplicate reference leaf");
            slot = {i, unsigned(h >> 32)};
        }
    }
};

struct Span {
    int lo = numeric_limits<int>::max(), hi = -1, count = 0;
    void add(Span s) {
        lo = min(lo, s.lo);
        hi = max(hi, s.hi);
        count += s.count;
    }
};

struct Split {
    int lo = 0, hi = 0;
    bool hit = false, boundary = false, backbone = false;
    bool covers(int l, int r) const { return lo == l && hi == r; }
};

struct Reference {
    Names names;
    int n;
    vector<Split> splits;

    // Store each clade at one of its endpoints. If it is the last child,
    // its parent closes immediately and shares the right endpoint. Hence
    // it uses its left endpoint, otherwise its right. The intervals are
    // nested or disjoint, so no other clade can claim that endpoint.
    explicit Reference(Tree truth) {
        names.labels = move(truth.labels);
        auto indexing = async(launch::async, [&] { names.build(); });
        n = names.labels.size();
        splits.resize(n);
        for (size_t i = 0; i + 1 < truth.edges.size(); ++i) {
            auto [l, r] = truth.edges[i];
            if (r - l <= 1 || r - l >= n - 1) continue;
            // A binary root's left and right subtrees define one split.
            if (r == n && splits[l - 1].covers(0, l - 1)) continue;
            auto [nextL, nextR] = truth.edges[i + 1];
            if (l == nextL && r == nextR) continue;
            int slot = r == nextR ? l : r - 1;
            splits[slot] = {l, r - 1};
        }
        indexing.get();
    }

    void mark(Span s, bool Split::*field) {
        if (s.count <= 1 || s.count >= n - 1 || s.hi - s.lo + 1 != s.count) return;
        auto &left = splits[s.lo], &right = splits[s.hi];
        if (left.covers(s.lo, s.hi)) left.*field = true;
        else if (right.covers(s.lo, s.hi)) right.*field = true;
        else if (s.hi == n - 1) {
            // The reference may contain the complementary prefix instead.
            auto &prefix = splits[s.lo - 1];
            if (prefix.covers(0, s.lo - 1)) prefix.*field = true;
        }
    }
};

using Counts = array<int, 5>;

struct Phyla {
    vector<int> ids;
    Counts total{};
    array<double, 5> best{};

    void load(Reference &ref, const path &file) {
        constexpr string_view order[] = {"Lenarviricota", "Pisuviricota", "Kitrinoviricota",
                                         "Negarnaviricota", "Duplornaviricota"};
        ids.resize(ref.n, -1);
        File data(file);
        string_view rows(data);
        while (!rows.empty()) {
            auto row = take(rows, '\n');
            int id = ref.names.lookup(take(row, '\t'));
            if (id < 0) continue;
            auto name = trim(take(row, '\t'));
            for (int i = 0; i < 5; ++i) if (name == order[i]) ids[id] = i;
        }
        for (int id : ids) if (id >= 0) ++total[id];
    }

    void score(const Counts &counts, int c, int n) {
        for (int i = 0; i < 5; ++i) {
            int tp = counts[i], t = total[i];
            best[i] = max({best[i], 2.0 * tp / (c + t), 2.0 * (t - tp) / (n - c + t)});
        }
    }
};

// A postorder stack combines adjacent child clades. Edges on the path from
// leaf zero to the root have to be checked from the other side, so collect
// their off-path siblings and fold them in reverse order.
void compare(Reference &ref, const Tree &pred, Phyla &phy) {
    vector<int> ids(pred.labels.size());
    array<future<void>, 4> workers;
    for (size_t t = 0; t < workers.size(); ++t) {
        workers[t] = async(launch::async, [&, t] {
            for (size_t i = t * ids.size() / workers.size(); i < (t + 1) * ids.size() / workers.size(); ++i)
                ids[i] = ref.names.lookup(pred.labels[i]);
        });
    }
    for (auto &worker : workers) worker.get();

    struct Node {
        Span span;
        Counts counts{};
    };
    vector<Node> stack;
    vector<Span> path;
    vector<bool> seen(ref.n);
    int k = 0;
    for (auto [l, r] : pred.edges) {
        while (k < r) {
            int id = ids[k++];
            if (id < 0 || seen[id]) throw runtime_error("unknown or duplicate predicted leaf");
            seen[id] = true;
            stack.push_back({{id, id, 1}});
            if (!phy.ids.empty() && phy.ids[id] >= 0) ++stack.back().counts[phy.ids[id]];
        }
        Node node;
        Span siblings;
        while (node.span.count < r - l) {
            auto &child = stack.back();
            node.span.add(child.span);
            if (child.span.lo) siblings.add(child.span);
            if (!phy.ids.empty())
                for (int i = 0; i < 5; ++i) node.counts[i] += child.counts[i];
            stack.pop_back();
        }
        stack.push_back(node);
        if (node.span.lo) ref.mark(node.span, &Split::hit);
        else path.push_back(siblings);
        if (!phy.ids.empty() && r - l > 1 && r - l < ref.n - 1)
            phy.score(node.counts, r - l, ref.n);
    }
    if (k != int(ids.size()) || stack.size() != 1 || stack.front().span.count != ref.n)
        throw runtime_error("prediction does not cover the reference leaves");
    Span complement;
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        complement.add(*it);
        ref.mark(complement, &Split::hit);
    }
}

int column(string_view header, string_view name) {
    for (int i = 0; !header.empty(); ++i)
        if (trim(take(header, '\t')) == name) return i;
    throw runtime_error("missing TSV column");
}

string_view field(string_view row, int i) {
    while (i--) take(row, '\t');
    return trim(take(row, '\t'));
}

void groups(Reference &ref, const path &dir) {
    if (!exists(dir / "leaf_meta.tsv")) return;
    File data(dir / "leaf_meta.tsv");
    string_view rows(data), header = take(rows, '\n');
    int leaf = column(header, "leaf_id"), sg = column(header, "supergroup");
    map<string_view, Span> spans;
    string_view current;
    Span *span = nullptr;
    int cursor = 0;
    while (!rows.empty()) {
        auto row = take(rows, '\n');
        auto name = field(row, leaf);
        int id = cursor < ref.n && ref.names.labels[cursor] == name ? cursor : ref.names.lookup(name);
        cursor = id + 1;
        if (id < 0) throw runtime_error("unknown metadata leaf");
        auto group = field(row, sg);
        if (!span || group != current) {
            current = group;
            span = &spans[group];
        }
        span->add({id, id, 1});
    }
    if (spans.size() < 2) return;
    auto mark = [&](Span side, const vector<string_view> &names, bool Split::*flag) {
        if (!side.lo) {
            side = {};
            for (auto &[name, span] : spans)
                if (find(names.begin(), names.end(), name) == names.end()) side.add(span);
        }
        ref.mark(side, flag);
    };
    for (auto &[name, span] : spans) mark(span, {name}, &Split::boundary);
    if (!exists(dir / "backbone_splits.tsv")) return;
    File bb(dir / "backbone_splits.tsv");
    rows = bb;
    int side = column(take(rows, '\n'), "side_sg");
    while (!rows.empty()) {
        auto list = field(take(rows, '\n'), side);
        vector<string_view> names;
        Span selected;
        while (!list.empty()) {
            auto name = trim(take(list, ','));
            auto it = spans.find(name);
            if (it != spans.end()) {
                selected.add(it->second);
                names.push_back(name);
            }
        }
        mark(selected, names, &Split::backbone);
    }
}

struct Rate {
    int hit = 0, total = 0;
    void add(bool match) { hit += match; ++total; }
    void print(string name) const {
        cout << ",\"" << name << (name == "tree" ? "_acc" : "") << "\":";
        if (total || name == "tree") cout << 100.0 * hit / max(1, total);
        else cout << "null";
        cout << ",\"" << name << "_hit\":\"";
        if (total || (name != "boundary" && name != "backbone")) cout << hit << '/' << total;
        cout << '"';
    }
};

int main(int argc, char **argv) try {
    if (argc != 4 || (string_view(argv[3]) != "rvmt" && string_view(argv[3]) != "lucaprot"))
        throw runtime_error("usage: fast_score_unified PRED_NWK DS_DIR rvmt|lucaprot");
    path dir = argv[2];
    File input(argv[1]);
    auto parser = async(launch::async, [&] { return Tree(input); });
    File truth(dir / "true_tree.nwk");
    Reference ref{Tree(truth)};
    Phyla phy;
    future<void> metadata;
    if (string_view(argv[3]) == "rvmt") phy.load(ref, dir / ".." / "rdrp.taxALL.220102.mod.tab");
    else metadata = async(launch::async, [&] { groups(ref, dir); });
    compare(ref, parser.get(), phy);
    if (metadata.valid()) metadata.get();

    Rate tree, shallow, mid, deep, backbone, boundary;
    int midCut = ref.n < 20000 ? 50 : 100, deepCut = ref.n < 20000 ? 250 : 1000;
    for (auto &s : ref.splits) {
        if (!s.hi) continue;
        int n = s.hi - s.lo + 1;
        int size = min(n, ref.n - n);
        tree.add(s.hit);
        (size < midCut ? shallow : size < deepCut ? mid : deep).add(s.hit);
        if (s.boundary) boundary.add(s.hit);
        if (s.backbone) backbone.add(s.hit);
    }
    cout << setprecision(17) << "{\"n_seqs\":" << ref.n;
    tree.print("tree");
    shallow.print("shallow");
    mid.print("mid");
    deep.print("deep");
    backbone.print("backbone");
    boundary.print("boundary");
    double sum = 0;
    int k = 0;
    for (int i = 0; i < 5; ++i) if (phy.total[i]) { sum += phy.best[i]; ++k; }
    cout << ",\"phy_f1\":";
    if (k) cout << 100.0 * sum / k;
    else cout << "null";
    cout << "}\n";
} catch (const exception &err) {
    cerr << err.what() << '\n';
    return 1;
}
