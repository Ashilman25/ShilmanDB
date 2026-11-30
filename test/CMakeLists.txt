# Helper macro: define a test executable, link it, and register with CTest
macro(shilmandb_add_test TEST_NAME TEST_SOURCE)
    add_executable(${TEST_NAME} ${TEST_SOURCE})
    target_link_libraries(${TEST_NAME} PRIVATE shilmandb_core GTest::gtest_main)
    target_include_directories(${TEST_NAME} PRIVATE ${CMAKE_SOURCE_DIR}/test)
    gtest_discover_tests(${TEST_NAME})
endmacro()

# SQLite's committed TPC-H answers at SF=0.01, for the tests that check against them
set(TPCH_SQLITE_ANSWERS_DIR "${CMAKE_SOURCE_DIR}/test/integration/data/tpch_sqlite_sf0.01")

# The parallel executor's reference in tests: a frozen copy of the old tuple executor.
# Its objects go into each test that links it.
add_library(shilmandb_reference OBJECT
    reference/aggregate_executor.cpp
    reference/aggregate_state.cpp
    reference/columnar_scan_executor.cpp
    reference/executor_factory.cpp
    reference/expression_evaluator.cpp
    reference/filter_executor.cpp
    reference/hash_join_executor.cpp
    reference/index_scan_executor.cpp
    reference/limit_executor.cpp
    reference/nested_loop_join_executor.cpp
    reference/profiling_executor.cpp
    reference/projection_executor.cpp
    reference/reference.cpp
    reference/sort_executor.cpp
)
# Those tests link the core already, and linking it twice makes Apple's linker warn,
# so where CMake can, the reference takes only the core's compile settings.
if(CMAKE_VERSION VERSION_LESS 3.27)
    target_link_libraries(shilmandb_reference PUBLIC shilmandb_core)
else()
    target_link_libraries(shilmandb_reference PRIVATE $<COMPILE_ONLY:shilmandb_core>)
endif()
target_include_directories(shilmandb_reference PUBLIC ${CMAKE_SOURCE_DIR}/test)

# Uncomment each line as you create the corresponding test file:

# Types tests
shilmandb_add_test(value_test types/value_test.cpp)
shilmandb_add_test(tuple_test types/tuple_test.cpp)
shilmandb_add_test(column_type_test types/column_type_test.cpp)

# Storage tests
shilmandb_add_test(disk_manager_test storage/disk_manager_test.cpp)
shilmandb_add_test(slotted_page_test storage/slotted_page_test.cpp)
shilmandb_add_test(table_heap_test         storage/table_heap_test.cpp)
shilmandb_add_test(column_vector_test storage/columnar/column_vector_test.cpp)
shilmandb_add_test(field_parser_test storage/columnar/field_parser_test.cpp)
shilmandb_add_test(crc32c_test storage/columnar/crc32c_test.cpp)
shilmandb_add_test(encoding_test storage/columnar/encoding_test.cpp)
shilmandb_add_test(encoding_rows_test storage/columnar/encoding_rows_test.cpp)
shilmandb_add_test(catalog_codec_test storage/columnar/catalog_codec_test.cpp)
shilmandb_add_test(superblock_test storage/columnar/superblock_test.cpp)
shilmandb_add_test(columnar_file_test storage/columnar/columnar_file_test.cpp)
shilmandb_add_test(hyperloglog_test storage/columnar/hyperloglog_test.cpp)
shilmandb_add_test(columnar_table_test storage/columnar/columnar_table_test.cpp)
shilmandb_add_test(bulk_loader_test storage/columnar/bulk_loader_test.cpp)
shilmandb_add_test(columnar_crash_test storage/columnar/columnar_crash_test.cpp)
target_include_directories(columnar_crash_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
# The kill test runs this helper and kills it partway through its replaces
add_executable(columnar_crash_helper storage/columnar/columnar_crash_helper.cpp)
target_link_libraries(columnar_crash_helper PRIVATE shilmandb_core)
target_include_directories(columnar_crash_helper PRIVATE ${CMAKE_SOURCE_DIR}/bench)
add_dependencies(columnar_crash_test columnar_crash_helper)
target_compile_definitions(columnar_crash_test PRIVATE CRASH_HELPER_PATH="$<TARGET_FILE:columnar_crash_helper>")

# Buffer tests
shilmandb_add_test(lru_eviction_policy_test buffer/lru_eviction_policy_test.cpp)
shilmandb_add_test(clock_eviction_policy_test buffer/clock_eviction_policy_test.cpp)
shilmandb_add_test(lru2_eviction_policy_test buffer/lru2_eviction_policy_test.cpp)
shilmandb_add_test(arc_eviction_policy_test buffer/arc_eviction_policy_test.cpp)
shilmandb_add_test(lirs_eviction_policy_test buffer/lirs_eviction_policy_test.cpp)
shilmandb_add_test(timed_eviction_policy_test buffer/timed_eviction_policy_test.cpp)
shilmandb_add_test(eviction_policy_factory_test buffer/eviction_policy_factory_test.cpp)
shilmandb_add_test(buffer_pool_manager_test buffer/buffer_pool_manager_test.cpp)
shilmandb_add_test(buffer_pool_concurrent_test buffer/buffer_pool_concurrent_test.cpp)

# Index tests
shilmandb_add_test(btree_internal_page_test index/btree_internal_page_test.cpp)
shilmandb_add_test(btree_leaf_page_test index/btree_leaf_page_test.cpp)
shilmandb_add_test(btree_index_test index/btree_index_test.cpp)

# Catalog tests
shilmandb_add_test(catalog_test catalog/catalog_test.cpp)

# Parser tests
shilmandb_add_test(lexer_test parser/lexer_test.cpp)
shilmandb_add_test(parser_test parser/parser_test.cpp)
shilmandb_add_test(between_in_test parser/between_in_test.cpp)
shilmandb_add_test(case_test parser/case_test.cpp)
shilmandb_add_test(between_in_case_test parser/between_in_case_test.cpp)
shilmandb_add_test(like_test parser/like_test.cpp)

# Planner tests
shilmandb_add_test(join_order_optimizer_test planner/join_order_optimizer_test.cpp)
shilmandb_add_test(join_graph_test planner/join_graph_test.cpp)
shilmandb_add_test(planner_test planner/planner_test.cpp)
shilmandb_add_test(forced_join_order_test planner/forced_join_order_test.cpp)
shilmandb_add_test(expression_binder_test planner/expression_binder_test.cpp)
shilmandb_add_test(column_usage_test planner/column_usage_test.cpp)
shilmandb_add_test(index_selection_test planner/index_selection_test.cpp)
shilmandb_add_test(selectivity_test planner/selectivity_test.cpp)
shilmandb_add_test(nested_aggregate_test planner/nested_aggregate_test.cpp)
shilmandb_add_test(read_columns_test planner/read_columns_test.cpp)
target_include_directories(read_columns_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(may_match_test planner/may_match_test.cpp)
shilmandb_add_test(plan_dump_test planner/plan_dump_test.cpp)
target_include_directories(plan_dump_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(plan_dump_test PRIVATE PLAN_DUMP_GOLDEN_PATH="${CMAKE_SOURCE_DIR}/test/planner/golden/tpch_plans.txt")
shilmandb_add_test(or_factoring_test planner/or_factoring_test.cpp)
target_include_directories(or_factoring_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(or_factoring_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
shilmandb_add_test(columnar_scan_cost_test planner/columnar_scan_cost_test.cpp)

# Executor tests
shilmandb_add_test(seq_scan_executor_test executor/seq_scan_executor_test.cpp)
shilmandb_add_test(index_scan_executor_test executor/index_scan_executor_test.cpp)
shilmandb_add_test(filter_executor_test executor/filter_executor_test.cpp)
shilmandb_add_test(hash_join_executor_test executor/hash_join_executor_test.cpp)
shilmandb_add_test(nested_loop_join_executor_test executor/nested_loop_join_executor_test.cpp)
shilmandb_add_test(sort_executor_test executor/sort_executor_test.cpp)
shilmandb_add_test(aggregate_executor_test executor/aggregate_executor_test.cpp)
shilmandb_add_test(projection_executor_test executor/projection_executor_test.cpp)
shilmandb_add_test(limit_executor_test executor/limit_executor_test.cpp)
shilmandb_add_test(data_chunk_test executor/data_chunk_test.cpp)
shilmandb_add_test(data_chunk_column_fill_test executor/data_chunk_column_fill_test.cpp)
shilmandb_add_test(columnar_scan_executor_test executor/columnar_scan_executor_test.cpp)
shilmandb_add_test(columnar_skip_test executor/columnar_skip_test.cpp)
shilmandb_add_test(expression_row_test executor/expression_row_test.cpp)
shilmandb_add_test(vectorized_seq_scan_executor_test executor/vectorized_seq_scan_executor_test.cpp)
shilmandb_add_test(vectorized_filter_executor_test executor/vectorized_filter_executor_test.cpp)
shilmandb_add_test(vectorized_projection_aggregate_parity_test executor/vectorized_projection_aggregate_parity_test.cpp)
shilmandb_add_test(batch_to_tuple_adapter_test executor/batch_to_tuple_adapter_test.cpp)
shilmandb_add_test(vectorized_hybrid_pipeline_parity_test executor/vectorized_hybrid_pipeline_parity_test.cpp)
shilmandb_add_test(case_expression_test executor/case_expression_test.cpp)
shilmandb_add_test(like_expression_test executor/like_expression_test.cpp)
shilmandb_add_test(profiling_executor_test executor/profiling_executor_test.cpp)
shilmandb_add_test(parallel_vector_test executor/parallel/vector_test.cpp)
shilmandb_add_test(parallel_decimal_test executor/parallel/decimal_test.cpp)
shilmandb_add_test(parallel_expression_test executor/parallel/expression_test.cpp)
shilmandb_add_test(parallel_expression_differential_test executor/parallel/expression_differential_test.cpp)
shilmandb_add_test(parallel_pipeline_test executor/parallel/pipeline_test.cpp)
shilmandb_add_test(parallel_scan_source_test executor/parallel/scan_source_test.cpp)
target_include_directories(parallel_scan_source_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(parallel_sort_test executor/parallel/sort_test.cpp)
shilmandb_add_test(parallel_nested_loop_join_test executor/parallel/nested_loop_join_test.cpp)
shilmandb_add_test(parallel_hash_aggregate_test executor/parallel/hash_aggregate_test.cpp)
target_include_directories(parallel_hash_aggregate_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(parallel_hash_aggregate_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
shilmandb_add_test(parallel_hash_join_test executor/parallel/hash_join_test.cpp)
target_include_directories(parallel_hash_join_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(parallel_hash_join_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
shilmandb_add_test(parallel_worker_pool_test executor/parallel/worker_pool_test.cpp)
shilmandb_add_test(parallel_index_scan_source_test executor/parallel/index_scan_source_test.cpp)
target_include_directories(parallel_index_scan_source_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(parallel_index_scan_source_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
shilmandb_add_test(parallel_memory_budget_test executor/parallel/memory_budget_test.cpp)
shilmandb_add_test(parallel_temp_file_test executor/parallel/temp_file_test.cpp)
shilmandb_add_test(parallel_spill_writer_test executor/parallel/spill_writer_test.cpp)

# Integration tests
shilmandb_add_test(end_to_end_test integration/end_to_end_test.cpp)
shilmandb_add_test(sqlite_comparison_test integration/sqlite_comparison_test.cpp)
target_include_directories(sqlite_comparison_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(sqlite_comparison_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
shilmandb_add_test(vectorized_database_parity_test integration/vectorized_database_parity_test.cpp)
shilmandb_add_test(vectorized_tpch_parity_test integration/vectorized_tpch_parity_test.cpp)
target_include_directories(vectorized_tpch_parity_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(vectorized_tpch_parity_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
shilmandb_add_test(query_profile_test integration/query_profile_test.cpp)
shilmandb_add_test(join_predicate_placement_test integration/join_predicate_placement_test.cpp)
shilmandb_add_test(join_order_parity_test integration/join_order_parity_test.cpp)
target_include_directories(join_order_parity_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(tpch_estimates_test integration/tpch_estimates_test.cpp)
target_include_directories(tpch_estimates_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(tpch_streams_test integration/tpch_streams_test.cpp)
target_include_directories(tpch_streams_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(columnar_database_test integration/columnar_database_test.cpp)
shilmandb_add_test(columnar_index_test integration/columnar_index_test.cpp)
shilmandb_add_test(columnar_tpch_test integration/columnar_tpch_test.cpp)
target_include_directories(columnar_tpch_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(columnar_tpch_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
shilmandb_add_test(parallel_basic_test integration/parallel_basic_test.cpp)
shilmandb_add_test(parallel_tpch_test integration/parallel_tpch_test.cpp)
target_include_directories(parallel_tpch_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(parallel_tpch_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
shilmandb_add_test(parallel_differential_test integration/parallel_differential_test.cpp)
target_include_directories(parallel_differential_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(parallel_threads_test integration/parallel_threads_test.cpp)
target_include_directories(parallel_threads_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(parallel_analyze_test integration/parallel_analyze_test.cpp)
target_include_directories(parallel_analyze_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(parallel_big_values_test integration/parallel_big_values_test.cpp)
shilmandb_add_test(parallel_spill_test integration/parallel_spill_test.cpp)
target_include_directories(parallel_spill_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(page_owners_test integration/page_owners_test.cpp)
target_include_directories(page_owners_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(eviction_sim_test integration/eviction_sim_test.cpp)
target_include_directories(eviction_sim_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
if(APPLE)
    target_link_libraries(eviction_sim_test PRIVATE "-framework Accelerate")
endif()
shilmandb_add_test(eviction_switch_test integration/eviction_switch_test.cpp)
target_include_directories(eviction_switch_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
if(APPLE)
    target_link_libraries(eviction_switch_test PRIVATE "-framework Accelerate")
endif()
shilmandb_add_test(eviction_learned_test integration/eviction_learned_test.cpp)
target_include_directories(eviction_learned_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
if(APPLE)
    target_link_libraries(eviction_learned_test PRIVATE "-framework Accelerate")
endif()
shilmandb_add_test(engine_eviction_match_test integration/engine_eviction_match_test.cpp)
target_include_directories(engine_eviction_match_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
if(APPLE)
    target_link_libraries(engine_eviction_match_test PRIVATE "-framework Accelerate")
endif()
shilmandb_add_test(eviction_policy_tpch_test integration/eviction_policy_tpch_test.cpp)
target_include_directories(eviction_policy_tpch_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)

# The reference's own tests
shilmandb_add_test(reference_plans_test reference/reference_plans_test.cpp)
target_link_libraries(reference_plans_test PRIVATE shilmandb_reference)
target_include_directories(reference_plans_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(reference_plans_test PRIVATE REFERENCE_PLANS_PATH="${CMAKE_SOURCE_DIR}/test/reference/tuple_plans.txt")
shilmandb_add_test(reference_identity_test reference/reference_identity_test.cpp)
target_link_libraries(reference_identity_test PRIVATE shilmandb_reference)
target_include_directories(reference_identity_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
shilmandb_add_test(reference_case_expression_test reference/case_expression_test.cpp)
target_link_libraries(reference_case_expression_test PRIVATE shilmandb_reference)
shilmandb_add_test(reference_like_expression_test reference/like_expression_test.cpp)
target_link_libraries(reference_like_expression_test PRIVATE shilmandb_reference)
shilmandb_add_test(reference_expression_row_test reference/expression_row_test.cpp)
target_link_libraries(reference_expression_row_test PRIVATE shilmandb_reference)

# Tests that check the parallel executor against the reference
foreach(reference_user
        parallel_expression_test parallel_expression_differential_test parallel_scan_source_test
        parallel_sort_test parallel_nested_loop_join_test parallel_hash_aggregate_test
        parallel_hash_join_test parallel_index_scan_source_test parallel_basic_test
        parallel_differential_test parallel_threads_test parallel_analyze_test parallel_spill_test
        or_factoring_test plan_dump_test join_order_parity_test planner_test columnar_scan_cost_test)
    target_link_libraries(${reference_user} PRIVATE shilmandb_reference)
endforeach()
