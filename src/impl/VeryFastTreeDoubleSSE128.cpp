#if (defined __SSE2__) || (defined __AVX__)
#include "../Utils.h"
#include "../operations/SSE128Operations.h"
#include "../VeryFastTreeImpl.h"

template class veryfasttree::VeryFastTreeImpl<double, veryfasttree::SSE128Operations>;

#endif
