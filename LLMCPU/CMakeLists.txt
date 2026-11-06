# LLMCPU - kernel numerici CPU puri (C99), deterministici. Progetto AUTONOMO (come LLMCodec):
# solo libm (+ OpenMP opzionale). NON e' agganciato al superbuild LLMEnv: per ora si compila
# standalone (`cmake -S LLMCPU -B build`). L'aggancio al CMake radice richiede il permesso
# esplicito di chi mantiene l'infrastruttura di build.
cmake_minimum_required(VERSION 3.16)
project(llmcpu C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(llmcpu STATIC src/llmcpu_kernels.c)
target_include_directories(llmcpu PUBLIC include)

# CONTRATTO NUMERICO: niente contrazione FMA implicita, niente fast-math. Senza questo i
# percorsi scalare/SIMD non sono piu' bit-identici (il test run_bitexact.sh lo rileva).
target_compile_options(llmcpu PRIVATE -ffp-contract=off)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  target_compile_options(llmcpu PRIVATE -Wall -Wextra)
  include(CheckCCompilerFlag)
  check_c_compiler_flag(-mcpu=native HAVE_MCPU_NATIVE)
  check_c_compiler_flag(-march=native HAVE_MARCH_NATIVE)
  option(LLMCPU_NATIVE "Ottimizza per la CPU di build (-mcpu/-march=native)" ON)
  if(LLMCPU_NATIVE)
    if(HAVE_MCPU_NATIVE)
      target_compile_options(llmcpu PRIVATE -mcpu=native)
    elseif(HAVE_MARCH_NATIVE)
      target_compile_options(llmcpu PRIVATE -march=native)
    endif()
  endif()
endif()
find_library(LLMCPU_M m)
if(LLMCPU_M)
  target_link_libraries(llmcpu PUBLIC ${LLMCPU_M})
endif()
find_package(OpenMP QUIET COMPONENTS C)
if(OpenMP_C_FOUND)
  target_link_libraries(llmcpu PUBLIC OpenMP::OpenMP_C)
endif()

add_executable(test_llmcpu tests/test_llmcpu.c)
target_link_libraries(test_llmcpu PRIVATE llmcpu)
target_compile_options(test_llmcpu PRIVATE -ffp-contract=off)
enable_testing()
add_test(NAME llmcpu_conformance COMMAND test_llmcpu)
add_test(NAME llmcpu_bitexact COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_bitexact.sh)
