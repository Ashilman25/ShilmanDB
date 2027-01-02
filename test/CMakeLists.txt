# Helper macro: define a test executable, link it, and register with CTest
macro(shilmandb_add_test TEST_NAME TEST_SOURCE)
    add_executable(${TEST_NAME} ${TEST_SOURCE})
    target_link_libraries(${TEST_NAME} PRIVATE shilmandb_core GTest::gtest_main)
    target_include_directories(${TEST_NAME} PRIVATE ${CMAKE_SOURCE_DIR}/test)
    gtest_discover_tests(${TEST_NAME})
endmacro()

# SQLite's committed TPC-H answers at SF=0.01, for the tests that check against them
set(TPCH_SQLITE_ANSWERS_DIR "${CMAKE_SOURCE_DIR}/test/integration/data/tpch_sqlite_sf0.01")

# The NULL oracle: small tables, queries and Postgres's committed answers
set(NULL_ORACLE_DIR "${CMAKE_SOURCE_DIR}/test/integration/data/null_oracle")

# The SQL harness's .test files and fixture tables
set(SQL_TEST_DIR "${CMAKE_SOURCE_DIR}/test/sql")

# The parallel executor's reference in tests: frozen copies of the old tuple executor
# and the planner it ran with. Its objects go into each test that links it.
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
    reference/planner/column_usage.cpp
    reference/planner/cost_model.cpp
    reference/planner/expression_binder.cpp
    reference/planner/index_selector.cpp
    reference/planner/join_graph.cpp
    reference/planner/join_order_optimizer.cpp
    reference/planner/name_resolver.cpp
    reference/planner/nullability.cpp
    reference/planner/planner.cpp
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
# The frozen evaluator's switch has no case for newer expression kinds; it throws on them
target_compile_options(shilmandb_reference PRIVATE -Wno-switch)

# Uncomment each line as you create the corresponding test file:

# Error codes
shilmandb_add_test(sql_state_test common/sql_state_test.cpp)

# Types tests
shilmandb_add_test(value_test types/value_test.cpp)
shilmandb_add_test(tuple_test types/tuple_test.cpp)
shilmandb_add_test(column_type_test types/column_type_test.cpp)

# Storage tests
shilmandb_add_test(disk_manager_test storage/disk_manager_test.cpp)
shilmandb_add_test(slotted_page_test storage/slotted_page_test.cpp)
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
shilmandb_add_test(query_parser_test parser/query_parser_test.cpp)
shilmandb_add_test(join_syntax_test parser/join_syntax_test.cpp)
shilmandb_add_test(subquery_parser_test parser/subquery_parser_test.cpp)
shilmandb_add_test(window_syntax_test parser/window_syntax_test.cpp)

# Planner tests
shilmandb_add_test(join_order_optimizer_test planner/join_order_optimizer_test.cpp)
shilmandb_add_test(join_graph_test planner/join_graph_test.cpp)
shilmandb_add_test(planner_test planner/planner_test.cpp)
target_include_directories(planner_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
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
shilmandb_add_test(nullability_test planner/nullability_test.cpp)
shilmandb_add_test(left_join_placement_test planner/left_join_placement_test.cpp)
target_compile_definitions(left_join_placement_test PRIVATE JOIN_MODEL_PATH="${CMAKE_SOURCE_DIR}/ml/join_optimizer/models/join_order_model.pt")
shilmandb_add_test(name_resolver_test planner/name_resolver_test.cpp)
shilmandb_add_test(correlated_names_test planner/correlated_names_test.cpp)
shilmandb_add_test(window_names_test planner/window_names_test.cpp)
shilmandb_add_test(window_plan_test planner/window_plan_test.cpp)
target_compile_definitions(window_plan_test PRIVATE SQL_TEST_DIR="${SQL_TEST_DIR}")
shilmandb_add_test(subquery_plan_test planner/subquery_plan_test.cpp)
target_compile_definitions(subquery_plan_test PRIVATE SQL_TEST_DIR="${SQL_TEST_DIR}")
shilmandb_add_test(using_natural_test planner/using_natural_test.cpp)
shilmandb_add_test(outer_join_order_test planner/outer_join_order_test.cpp)
target_include_directories(outer_join_order_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(outer_join_order_test PRIVATE JOIN_MODEL_PATH="${CMAKE_SOURCE_DIR}/ml/join_optimizer/models/join_order_model.pt")
shilmandb_add_test(order_group_test planner/order_group_test.cpp)
shilmandb_add_test(distinct_aggregate_plan_test planner/distinct_aggregate_plan_test.cpp)
shilmandb_add_test(constant_folder_test planner/constant_folder_test.cpp)
shilmandb_add_test(derived_table_test planner/derived_table_test.cpp)
target_compile_definitions(derived_table_test PRIVATE JOIN_MODEL_PATH="${CMAKE_SOURCE_DIR}/ml/join_optimizer/models/join_order_model.pt")
shilmandb_add_test(cte_plan_test planner/cte_plan_test.cpp)
target_compile_definitions(cte_plan_test PRIVATE JOIN_MODEL_PATH="${CMAKE_SOURCE_DIR}/ml/join_optimizer/models/join_order_model.pt" SQL_TEST_DIR="${SQL_TEST_DIR}")
shilmandb_add_test(join_edge_list_test planner/join_edge_list_test.cpp)
target_include_directories(join_edge_list_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(join_edge_list_test PRIVATE JOIN_MODEL_PATH="${CMAKE_SOURCE_DIR}/ml/join_optimizer/models/join_order_model.pt")
shilmandb_add_test(reference_planner_refusals_test planner/reference_planner_refusals_test.cpp)
target_link_libraries(reference_planner_refusals_test PRIVATE shilmandb_reference)

# Parallel executor tests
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
shilmandb_add_test(parallel_distinct_test executor/parallel/parallel_distinct_test.cpp)
shilmandb_add_test(parallel_paging_test executor/parallel/parallel_paging_test.cpp)
shilmandb_add_test(parallel_distinct_aggregate_test executor/parallel/parallel_distinct_aggregate_test.cpp)
shilmandb_add_test(parallel_constant_where_test executor/parallel/parallel_constant_where_test.cpp)
shilmandb_add_test(parallel_materialize_test executor/parallel/parallel_materialize_test.cpp)
shilmandb_add_test(parallel_set_op_test executor/parallel/parallel_set_op_test.cpp)
shilmandb_add_test(parallel_outer_join_test executor/parallel/parallel_outer_join_test.cpp)
shilmandb_add_test(parallel_semi_join_test executor/parallel/parallel_semi_join_test.cpp)
shilmandb_add_test(parallel_mark_join_test executor/parallel/parallel_mark_join_test.cpp)
shilmandb_add_test(parallel_domain_join_test executor/parallel/parallel_domain_join_test.cpp)
target_compile_definitions(parallel_domain_join_test PRIVATE SQL_TEST_DIR="${SQL_TEST_DIR}")
shilmandb_add_test(parallel_nan_test executor/parallel/parallel_nan_test.cpp)
shilmandb_add_test(parallel_window_test executor/parallel/parallel_window_test.cpp)
shilmandb_add_test(parallel_window_spill_test executor/parallel/parallel_window_spill_test.cpp)

# Integration tests
shilmandb_add_test(end_to_end_test integration/end_to_end_test.cpp)
shilmandb_add_test(sqlite_comparison_test integration/sqlite_comparison_test.cpp)
target_include_directories(sqlite_comparison_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(sqlite_comparison_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
shilmandb_add_test(parallel_tpch_sqlite_test integration/parallel_tpch_sqlite_test.cpp)
target_include_directories(parallel_tpch_sqlite_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(parallel_tpch_sqlite_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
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
shilmandb_add_test(null_oracle_reader_test integration/null_oracle_reader_test.cpp)
target_compile_definitions(null_oracle_reader_test PRIVATE NULL_ORACLE_DIR="${NULL_ORACLE_DIR}")
shilmandb_add_test(parallel_null_oracle_test integration/parallel_null_oracle_test.cpp)
target_compile_definitions(parallel_null_oracle_test PRIVATE NULL_ORACLE_DIR="${NULL_ORACLE_DIR}")
# The SQL harness: .test files with Postgres's recorded answers, one test per file and setting.
# CONFIGURE_DEPENDS: the next build notices an added or removed .test file and re-configures.
file(GLOB_RECURSE SQL_TEST_PATHS CONFIGURE_DEPENDS RELATIVE "${SQL_TEST_DIR}" "${SQL_TEST_DIR}/*.test")
list(SORT SQL_TEST_PATHS)
string(JOIN "," SQL_TEST_FILES ${SQL_TEST_PATHS})
shilmandb_add_test(sql_test_file_reader_test sql/sql_test_file_reader_test.cpp)
target_compile_definitions(sql_test_file_reader_test PRIVATE SQL_TEST_DIR="${SQL_TEST_DIR}")
shilmandb_add_test(parallel_sql_file_test sql/parallel_sql_file_test.cpp)
target_include_directories(parallel_sql_file_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(parallel_sql_file_test PRIVATE SQL_TEST_DIR="${SQL_TEST_DIR}" SQL_TEST_FILES="${SQL_TEST_FILES}"
                           SQL_TPCH_DIR="${CMAKE_SOURCE_DIR}/bench/tpch_data/sf0.01")
shilmandb_add_test(parallel_left_join_tpch_test integration/parallel_left_join_tpch_test.cpp)
target_include_directories(parallel_left_join_tpch_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(parallel_left_join_tpch_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}")
shilmandb_add_test(parallel_tpch_subquery_test integration/parallel_tpch_subquery_test.cpp)
target_include_directories(parallel_tpch_subquery_test PRIVATE ${CMAKE_SOURCE_DIR}/bench)
target_compile_definitions(parallel_tpch_subquery_test PRIVATE TPCH_SQLITE_ANSWERS_DIR="${TPCH_SQLITE_ANSWERS_DIR}" SQL_TEST_DIR="${SQL_TEST_DIR}"
                           SQL_TPCH_DIR="${CMAKE_SOURCE_DIR}/bench/tpch_data/sf0.01")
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
        or_factoring_test plan_dump_test join_order_parity_test planner_test columnar_scan_cost_test
        join_predicate_placement_test columnar_database_test)
    target_link_libraries(${reference_user} PRIVATE shilmandb_reference)
endforeach()
