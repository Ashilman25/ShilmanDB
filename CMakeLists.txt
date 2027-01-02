cmake_minimum_required(VERSION 3.24)
project(shilmandb LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Options 
option(SHILMANDB_ENABLE_ML "Build with LibTorch for learned components" OFF)
option(SHILMANDB_BUILD_TESTS "Build unit and integration tests" ON)
option(SHILMANDB_BUILD_BENCH "Build benchmark tools" ON)

# LibTorch 
if(SHILMANDB_ENABLE_ML)
    list(APPEND CMAKE_PREFIX_PATH "${CMAKE_SOURCE_DIR}/third_party/libtorch")
    find_package(Torch REQUIRED)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
    add_compile_definitions(SHILMANDB_HAS_LIBTORCH)
endif()

# Sanitizers: thread = TSan, address = ASan + UBSan. Empty builds as usual.
set(SHILMANDB_SANITIZER "" CACHE STRING "Sanitizer build: thread or address (empty = none)")
set_property(CACHE SHILMANDB_SANITIZER PROPERTY STRINGS "" thread address)

if(NOT SHILMANDB_SANITIZER STREQUAL "")
    if(SHILMANDB_SANITIZER STREQUAL "thread")
        set(SANITIZER_FLAGS -fsanitize=thread)
    elseif(SHILMANDB_SANITIZER STREQUAL "address")
        set(SANITIZER_FLAGS -fsanitize=address,undefined -fno-sanitize-recover=undefined)
    else()
        message(FATAL_ERROR "SHILMANDB_SANITIZER must be thread or address")
    endif()
    list(APPEND SANITIZER_FLAGS -fno-omit-frame-pointer)
    add_compile_options(${SANITIZER_FLAGS})
    add_link_options(${SANITIZER_FLAGS})

    # Clang may leave a 128-bit overflow multiply to compiler-rt's builtins,
    # which the default runtime library doesn't have. Link them only when needed.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        include(CheckCXXSourceCompiles)
        set(MUL128_PROBE "
            int main(int argc, char**) {
                __int128 a = argc, out;
                return __builtin_mul_overflow(a, a << 70, &out) ? 1 : 0;
            }")
        set(CMAKE_REQUIRED_FLAGS "${SANITIZER_FLAGS}")
        list(JOIN CMAKE_REQUIRED_FLAGS " " CMAKE_REQUIRED_FLAGS)
        set(CMAKE_REQUIRED_LINK_OPTIONS ${SANITIZER_FLAGS})
        set(CMAKE_REQUIRED_QUIET ON)
        check_cxx_source_compiles("${MUL128_PROBE}" SHILMANDB_MUL128_LINKS_${SHILMANDB_SANITIZER})

        if(NOT SHILMANDB_MUL128_LINKS_${SHILMANDB_SANITIZER})
            execute_process(
                COMMAND ${CMAKE_CXX_COMPILER} --rtlib=compiler-rt -print-libgcc-file-name
                OUTPUT_VARIABLE BUILTINS_ARCHIVE
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
            if(NOT EXISTS "${BUILTINS_ARCHIVE}")
                message(FATAL_ERROR "SHILMANDB_SANITIZER=${SHILMANDB_SANITIZER}: a 128-bit overflow "
                    "multiply doesn't link, and compiler-rt's builtins archive wasn't found "
                    "(the compiler said '${BUILTINS_ARCHIVE}')")
            endif()
            set(CMAKE_REQUIRED_LIBRARIES "${BUILTINS_ARCHIVE}")
            check_cxx_source_compiles("${MUL128_PROBE}" SHILMANDB_MUL128_LINKS_WITH_BUILTINS_${SHILMANDB_SANITIZER})
            if(NOT SHILMANDB_MUL128_LINKS_WITH_BUILTINS_${SHILMANDB_SANITIZER})
                message(FATAL_ERROR "SHILMANDB_SANITIZER=${SHILMANDB_SANITIZER}: a 128-bit overflow "
                    "multiply doesn't link, even with ${BUILTINS_ARCHIVE}")
            endif()
            message(STATUS "Sanitizer build links compiler-rt's builtins: ${BUILTINS_ARCHIVE}")
            string(STRIP "${CMAKE_CXX_STANDARD_LIBRARIES} ${BUILTINS_ARCHIVE}" CMAKE_CXX_STANDARD_LIBRARIES)
        endif()
        unset(CMAKE_REQUIRED_FLAGS)
        unset(CMAKE_REQUIRED_LINK_OPTIONS)
        unset(CMAKE_REQUIRED_LIBRARIES)
        unset(CMAKE_REQUIRED_QUIET)
    endif()
endif()

# Core library 
file(GLOB_RECURSE CORE_SOURCES
    src/common/*.cpp
    src/storage/*.cpp
    src/buffer/buffer_pool_manager.cpp
    src/buffer/lru_eviction_policy.cpp
    src/buffer/clock_eviction_policy.cpp
    src/buffer/lru2_eviction_policy.cpp
    src/buffer/arc_eviction_policy.cpp
    src/buffer/lirs_eviction_policy.cpp
    src/buffer/timed_eviction_policy.cpp
    src/buffer/eviction_policy_factory.cpp
    src/index/*.cpp
    src/catalog/*.cpp
    src/types/*.cpp
    src/parser/*.cpp
    src/planner/planner.cpp
    src/planner/expression_binder.cpp
    src/planner/column_usage.cpp
    src/planner/join_order_optimizer.cpp
    src/planner/join_graph.cpp
    src/planner/cost_model.cpp
    src/planner/index_selector.cpp
    src/planner/or_factoring.cpp
    src/planner/nullability.cpp
    src/planner/name_resolver.cpp
    src/planner/row_counts.cpp
    src/planner/constant_folder.cpp
    src/planner/type_unify.cpp
    src/planner/outer_joins.cpp
    src/planner/subqueries.cpp
    src/planner/windows.cpp
    src/planner/expression_types.cpp
    src/executor/*.cpp
    src/engine/*.cpp
)

add_library(shilmandb_core STATIC ${CORE_SOURCES})
target_include_directories(shilmandb_core PUBLIC ${CMAKE_SOURCE_DIR}/src)

# The columnar bulk loader runs worker threads
find_package(Threads REQUIRED)
target_link_libraries(shilmandb_core PUBLIC Threads::Threads)

if(SHILMANDB_ENABLE_ML)
    # ML source files
    target_sources(shilmandb_core PRIVATE
        src/planner/learned_join_optimizer.cpp
        src/buffer/learned_eviction_policy.cpp
        src/buffer/learned_eviction_policy_v2.cpp
    )
    target_link_libraries(shilmandb_core PUBLIC "${TORCH_LIBRARIES}")
    target_include_directories(shilmandb_core PUBLIC "${TORCH_INCLUDE_DIRS}")
endif()


if(SHILMANDB_BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    include(GoogleTest)
    add_subdirectory(test)
endif()

# Benchmark stuff
if(SHILMANDB_BUILD_BENCH)
    add_subdirectory(bench)
endif()