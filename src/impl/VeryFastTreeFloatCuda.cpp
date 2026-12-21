#if USE_CUDA
#include "../Utils.h"
#include "../operations/CudaOperations.h"
#include "../VeryFastTreeImpl.h"

template class veryfasttree::VeryFastTreeImpl<float, veryfasttree::CudaOperations>;

#endif
