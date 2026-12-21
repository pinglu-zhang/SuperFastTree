#ifdef __AVX__
#include "../Utils.h"
#include "../operations/AVX256Operations.h"
#include "../VeryFastTreeImpl.h"

template class veryfasttree::VeryFastTreeImpl<float, veryfasttree::AVX256Operations>;

#endif

