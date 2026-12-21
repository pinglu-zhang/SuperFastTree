#ifdef __AVX512F__
#include "../Utils.h"
#include "../operations/AVX512Operations.h"
#include "../VeryFastTreeImpl.h"

template class veryfasttree::VeryFastTreeImpl<float, veryfasttree::AVX512Operations>;

#endif

