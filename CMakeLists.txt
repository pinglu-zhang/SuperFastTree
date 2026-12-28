cmake_minimum_required(VERSION 3.5...3.27)
project(SuperFastTree VERSION 1.0.0)

set(CMAKE_CXX_STANDARD 11)

option(USE_SHARED "enable/disable linking of system shared libraries" OFF)
option(PORTABLE "use the x86-64-v3 CPU baseline and multi-architecture CUDA defaults" OFF)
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
        src/VeryFastTreeImpl.h
        src/VeryFastTreeImpl.tcc
        src/VeryFastTree.cpp
        src/VeryFastTree.h
        main.cpp
        )

if (USE_CUDA)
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

    if (TARGET CUDA::cudart_static)
        set(SFT_CUDA_RUNTIME_LIBS CUDA::cudart_static)
        if (UNIX AND NOT APPLE)
            list(APPEND SFT_CUDA_RUNTIME_LIBS ${CMAKE_DL_LIBS} rt)
        endif ()
    else ()
        set(SFT_CUDA_RUNTIME_LIBS CUDA::cudart)
    endif ()
    set(LIBRARIES ${LIBRARIES} ${SFT_CUDA_RUNTIME_LIBS})
else ()
    set(USE_CUDA 0)
endif ()

# Use the same floating-point and architecture options for the program and tests.
# Keep these flags local to first-party targets.
add_library(sft_build_options INTERFACE)
target_compile_definitions(sft_build_options INTERFACE CLI11_BOOST_OPTIONAL=0 NDEBUG
        "$<$<COMPILE_LANGUAGE:CXX>:USE_CUDA=${USE_CUDA}>")
if (USE_CUDA)
    if (MSVC)
        target_compile_options(sft_build_options INTERFACE
                "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;-Xcompiler=/fp:precise>")
    else ()
        target_compile_options(sft_build_options INTERFACE
                "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;-Xcompiler=-ffp-contract=off>")
    endif ()
endif ()

set(SFT_IS_X86_64 FALSE)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(SFT_IS_X86_64 TRUE)
endif ()

if (MSVC)
    ADD_SUBDIRECTORY("libs/mman-win32")
    set(LIBRARIES ${LIBRARIES} mman-win32)
    set(sft_cxx_options /W2 /O2 /fp:precise /EHsc /bigobj)
    if (USE_AVX512)
        list(APPEND sft_cxx_options /arch:AVX512 /D__AVX512F__=1 /D__AVX2__=1 /D__AVX__=1)
    elseif (USE_AVX2 OR PORTABLE)
        list(APPEND sft_cxx_options /arch:AVX2 /D__AVX2__=1 /D__AVX__=1)
    elseif (USE_AVX)
        list(APPEND sft_cxx_options /arch:AVX /D__AVX__=1)
    elseif (USE_SSE4 OR USE_SEE4)
        list(APPEND sft_cxx_options /arch:SSE2 /D__SSE4_1__=1 /D__SSE2__=1)
    elseif (USE_SSE2 OR USE_SEE2)
        list(APPEND sft_cxx_options /arch:SSE2 /D__SSE2__=1)
    endif ()
else ()
    set(sft_cxx_options -Wall -O3 -ffp-contract=off)
    if (PORTABLE)
        if (SFT_IS_X86_64)
            list(APPEND sft_cxx_options -march=x86-64-v3)
        endif ()
    else ()
        if (SFT_IS_X86_64)
            if (USE_AVX512)
                list(APPEND sft_cxx_options -mavx512f)
            elseif (USE_AVX2)
                list(APPEND sft_cxx_options -mavx2)
            elseif (USE_AVX)
                list(APPEND sft_cxx_options -mavx)
            elseif (USE_SSE4 OR USE_SEE4)
                list(APPEND sft_cxx_options -msse4.1)
            endif ()
        endif ()
        if (USE_NATIVE AND (SFT_IS_X86_64 OR NOT APPLE))
            list(APPEND sft_cxx_options -march=native)
        endif ()
    endif ()
endif ()

target_compile_options(sft_build_options INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:${sft_cxx_options}>")

if (APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT OpenMP_CXX_FLAGS)
    foreach (_omp_prefix "/opt/homebrew/opt/libomp" "/usr/local/opt/libomp")
        if (EXISTS "${_omp_prefix}/include/omp.h")
            set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${_omp_prefix}/include" CACHE STRING "" FORCE)
            set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "" FORCE)
            find_library(OpenMP_omp_LIBRARY NAMES omp HINTS "${_omp_prefix}/lib" NO_DEFAULT_PATH)
            break()
        endif ()
    endforeach ()
endif ()

find_package(OpenMP)
if(NOT TARGET OpenMP::OpenMP_CXX)
    find_package(Threads REQUIRED)
    add_library(OpenMP::OpenMP_CXX IMPORTED INTERFACE)
    set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_COMPILE_OPTIONS ${OpenMP_CXX_FLAGS})
    set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_LINK_LIBRARIES ${OpenMP_CXX_FLAGS} Threads::Threads)
elseif (MSVC)
    set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_COMPILE_OPTIONS "/openmp:experimental")
endif()

add_executable(superfasttree ${SOURCE_FILES})
target_link_libraries(superfasttree PRIVATE sft_build_options OpenMP::OpenMP_CXX ${LIBRARIES})

install(TARGETS superfasttree DESTINATION bin)
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/man/superfasttree.1")
    install(FILES man/superfasttree.1 DESTINATION share/man/man1)
endif ()

include(CTest)
if (BUILD_TESTING)
    add_executable(profile_reductions tests/profile_reductions.cpp)
    target_link_libraries(profile_reductions PRIVATE sft_build_options OpenMP::OpenMP_CXX ${LIBRARIES})
    add_test(NAME profile_reductions COMMAND profile_reductions)
    add_executable(deterministic_math tests/deterministic_math.cpp)
    target_link_libraries(deterministic_math PRIVATE sft_build_options)
    add_test(NAME deterministic_math COMMAND deterministic_math)
    find_package(Python3 COMPONENTS Interpreter)
    if (Python3_Interpreter_FOUND AND USE_AVX512)
        add_test(NAME determinism COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/determinism.py
                 $<TARGET_FILE:superfasttree> 1 4 8 16 32)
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
            target_link_libraries(${unit} PRIVATE sft_build_options ${SFT_CUDA_RUNTIME_LIBS})
            add_test(NAME ${unit} COMMAND ${unit})
            set_tests_properties(${unit} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach ()
    endif ()

    add_executable(gamma_tree tests/gamma_tree.cpp src/GammaTree.cpp src/Knuth.cpp)
    target_link_libraries(gamma_tree PRIVATE sft_build_options OpenMP::OpenMP_CXX ${LIBRARIES})
    if (USE_CUDA)
        target_sources(gamma_tree PRIVATE src/operations/CudaGamma.cu)
        target_link_libraries(gamma_tree PRIVATE ${SFT_CUDA_RUNTIME_LIBS})
    endif ()
    add_test(NAME gamma_tree COMMAND gamma_tree)
endif ()
