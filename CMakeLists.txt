cmake_minimum_required(VERSION 3.5...3.27)
project(superFastTree VERSION 1.0.0)

set(CMAKE_CXX_STANDARD 11)

option(USE_SHARED "enable/disable linking of system shared libraries" OFF)
option(PORTABLE "enable portable AVX2/FMA (-march=x86-64-v3) and multi-arch CUDA build" OFF)
option(USE_NATIVE "enable/disable system's processor architecture optimization (linux)" ON)
option(USE_SSE2 "enable/disable SSE2 in windows (linux default)" ON)
option(USE_SSE4 "enable/disable SSE4.1" OFF)
# Legacy upstream option aliases preserved for backward compatibility
option(USE_SEE2 "legacy alias for USE_SSE2" OFF)
option(USE_SEE4 "legacy alias for USE_SSE4" OFF)
option(USE_AVX "enable/disable AVX" OFF)
option(USE_AVX2 "enable/disable AVX2" OFF)
option(USE_AVX512 "enable/disable AVX512" OFF)
option(USE_CUDA "enable/disable CUDA" OFF)
set(CUDA_ARCH "" CACHE STRING "CUDA architecture(s), e.g. 80, 120, or '75;80;86;89;90' (empty = default)")

if (PORTABLE)
    set(USE_NATIVE OFF)
endif ()

add_definitions(-DCLI11_BOOST_OPTIONAL=0)
add_definitions(-DNDEBUG)

ADD_SUBDIRECTORY("libs/CLI11")
ADD_SUBDIRECTORY("libs/bxzstr")
if (USE_SHARED AND NOT MSVC)
    set(LIBRARIES z bz2)
else ()
    ADD_SUBDIRECTORY("libs/boost-align")
    ADD_SUBDIRECTORY("libs/boost-core")
    ADD_SUBDIRECTORY("libs/boost-sort")
    ADD_SUBDIRECTORY("libs/bzip2")
    ADD_SUBDIRECTORY("libs/zlib")
    ADD_SUBDIRECTORY("libs/robin-map")
    ADD_SUBDIRECTORY("libs/xxhash")
    set(LIBRARIES boost-core boost-sort boost-align robin_map xxhash zlibstatic bzip2static)
endif ()

set(LIBRARIES CLI11 bxzstr ${LIBRARIES})

set(SOURCE_FILES
        src/operations/BasicOperations.tcc
        src/operations/BasicOperations.h
        src/operations/SSE128Operations.tcc
        src/operations/SSE128Operations.h
        src/operations/AVX256Operations.tcc
        src/operations/AVX256Operations.h
        src/operations/AVX512Operations.tcc
        src/operations/AVX512Operations.h
        src/impl/VeryFastTreeDouble.cpp
        src/impl/VeryFastTreeDoubleAVX256.cpp
        src/impl/VeryFastTreeDoubleAVX512.cpp
        src/impl/VeryFastTreeDoubleCuda.cpp
        src/impl/VeryFastTreeDoubleSSE128.cpp
        src/impl/VeryFastTreeFloat.cpp
        src/impl/VeryFastTreeFloatAVX256.cpp
        src/impl/VeryFastTreeFloatAVX512.cpp
        src/impl/VeryFastTreeFloatCuda.cpp
        src/impl/VeryFastTreeFloatSSE128.cpp
        src/Knuth.cpp
        src/Knuth.h
        src/Options.h
        src/Constants.h
        src/Debug.h
        src/DiskMemory.cpp
        src/DiskMemory.h
        src/Utils.h
        src/HashTable.h
        src/DistanceMatrix.tcc
        src/DistanceMatrix.h
        src/TransitionMatrix.tcc
        src/TransitionMatrix.h
        src/NeighbourJoining.tcc
        src/GammaTree.h
        src/GammaTree.cpp
        src/NeighbourJoining.h
        src/Alignment.cpp
        src/Alignment.h
        src/VeryFastTreeImpl.tcc
        src/VeryFastTree.cpp
        src/VeryFastTree.h
        main.cpp
        )

if (USE_CUDA)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --fmad=false -Xcompiler=-ffp-contract=off")
    if (CUDA_ARCH STREQUAL "")
        if (PORTABLE)
            set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
        else ()
            set(CMAKE_CUDA_ARCHITECTURES "80")
        endif ()
    else ()
        set(CMAKE_CUDA_ARCHITECTURES "${CUDA_ARCH}")
    endif ()
    set(USE_CUDA 1)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(SOURCE_FILES
            ${SOURCE_FILES}
            src/operations/CudaOperations.h
            src/operations/CudaOperations.cu
            src/operations/CudaSupport.cu
            src/operations/CudaLikelihood.cu
            src/operations/CudaGamma.cu
            src/operations/CudaMinimum.cu
            )

    set(LIBRARIES ${LIBRARIES} CUDA::cudart)
else ()
    set(USE_CUDA 0)
endif ()

if (MSVC)
    ADD_SUBDIRECTORY("libs/mman-win32")
    set(LIBRARIES ${LIBRARIES} mman-win32)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W2 /O2 /fp:precise /EHsc /bigobj /DUSE_CUDA=${USE_CUDA}")
    if (USE_AVX512)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX512 /D__AVX512F__=1 /D__AVX2__=1 /D__AVX__=1")
    elseif (USE_AVX2 OR PORTABLE)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX2 /D__AVX2__=1 /D__AVX__=1")
    elseif (USE_AVX)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX /D__AVX__=1")
    elseif (USE_SSE4 OR USE_SEE4)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /arch:SSE2 /D__SSE4_1__=1 /D__SSE2__=1")
    elseif (USE_SSE2 OR USE_SEE2)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /arch:SSE2 /D__SSE2__=1")
    endif ()
else ()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -O3 -ffp-contract=off -DUSE_CUDA=${USE_CUDA}")
    if (PORTABLE)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=x86-64-v3")
    else ()
        if (USE_AVX512)
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx512f")
        elseif (USE_AVX2)
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2")
        elseif (USE_AVX)
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx")
        elseif (USE_SSE4 OR USE_SEE4)
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -msse4.1")
        endif ()
        if (USE_NATIVE)
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native")
        endif ()
    endif ()
endif ()

find_package(OpenMP)
if(NOT TARGET OpenMP::OpenMP_CXX)
    find_package(Threads REQUIRED)
    add_library(OpenMP::OpenMP_CXX IMPORTED INTERFACE)
    set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_COMPILE_OPTIONS ${OpenMP_CXX_FLAGS})
    set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_LINK_LIBRARIES ${OpenMP_CXX_FLAGS} Threads::Threads)
endif()

add_executable(${PROJECT_NAME} ${SOURCE_FILES})
target_link_libraries(${PROJECT_NAME} OpenMP::OpenMP_CXX ${LIBRARIES})

install(TARGETS ${PROJECT_NAME} DESTINATION bin)
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/man/superFastTree.1")
    install(FILES man/superFastTree.1 DESTINATION share/man/man1)
endif ()

enable_testing()
add_executable(profile_reductions tests/profile_reductions.cpp)
target_link_libraries(profile_reductions PRIVATE OpenMP::OpenMP_CXX ${LIBRARIES})
add_test(NAME profile_reductions COMMAND profile_reductions)
add_executable(deterministic_math tests/deterministic_math.cpp)
add_test(NAME deterministic_math COMMAND deterministic_math)
find_package(Python3 COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND AND USE_AVX512)
    add_test(NAME determinism COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/determinism.py
             $<TARGET_FILE:superFastTree> 1 4 8 16 32)
endif ()
if (USE_CUDA)
    add_executable(cuda_parity tests/cuda_parity.cu)
    target_link_libraries(cuda_parity PRIVATE ${LIBRARIES})
    if (PORTABLE AND NOT MSVC)
        target_compile_options(cuda_parity PRIVATE -Xcompiler=-march=x86-64-v3)
    elseif (USE_NATIVE AND NOT MSVC)
        target_compile_options(cuda_parity PRIVATE -Xcompiler=-march=native)
    endif ()
    add_executable(cuda_likelihood tests/cuda_likelihood.cu src/operations/CudaLikelihood.cu)
    add_executable(cuda_minimum tests/cuda_minimum.cu src/operations/CudaMinimum.cu)
    add_executable(cuda_joining tests/cuda_joining.cu src/operations/CudaOperations.cu)
    add_executable(cuda_quartets tests/cuda_quartets.cpp src/operations/CudaSupport.cu)
    add_executable(cuda_gamma tests/cuda_gamma.cpp src/operations/CudaGamma.cu)
    foreach (unit cuda_gamma cuda_likelihood cuda_minimum cuda_joining cuda_quartets cuda_parity)
        target_link_libraries(${unit} PRIVATE CUDA::cudart)
        add_test(NAME ${unit} COMMAND ${unit})
        set_tests_properties(${unit} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach ()
endif ()

add_executable(gamma_tree tests/gamma_tree.cpp src/GammaTree.cpp src/Knuth.cpp)
target_link_libraries(gamma_tree PRIVATE OpenMP::OpenMP_CXX ${LIBRARIES})
if (USE_CUDA)
    target_sources(gamma_tree PRIVATE src/operations/CudaGamma.cu)
    target_link_libraries(gamma_tree PRIVATE CUDA::cudart)
endif ()
add_test(NAME gamma_tree COMMAND gamma_tree)
