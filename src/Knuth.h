
#ifndef FASTTREE_KNUTH_H
#define FASTTREE_KNUTH_H

namespace veryfasttree {

    void knuth_seed(long seed);
    double knuth_rand();

    // Replay the same draws for each independent batch of split rows.
    struct KnuthCheckpoint {
        KnuthCheckpoint();
        void restore() const;
    private:
        long state[100], buffer[1009];
        long *cursor;
    };

}
#endif
