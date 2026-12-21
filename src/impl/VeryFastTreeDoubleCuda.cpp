#if USE_CUDA
#include "../Utils.h"
#include "../operations/CudaOperations.h"
#include "../VeryFastTreeImpl.h"

template class veryfasttree::VeryFastTreeImpl<double, veryfasttree::CudaOperations>;

#endif
