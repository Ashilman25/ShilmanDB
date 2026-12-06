#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "engine/database.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

// SELECT DISTINCT and DISTINCT ON over tables of five row groups: the same rows
// at one and 18 threads, spilled, and squeezed to the floors, where every query spills.
namespace shilmandb {
namespace {

constexpr size_t kRows = 4 * 65536 + 4000;  // five row groups
constexpr unsigned kThreads = 18;
constexpr size_t kKeys = 40000;    // g_k's values, besides NULL
constexpr size_t kStrings = 30000;  // g_s's values, besides NULL
constexpr size_t kMarks = 50;       // g_m's values

// One generated row; a key or string that is NULL is empty.
struct Row {
    int id{0};
    std::optional<int> k;
    std::optional<std::string> s;
    int64_t m{0};
};

// Row r of g. g_k and g_s repeat with different periods, so (g_k, g_s) pairs
// repeat across row groups; each has its own NULLs.
Row RowAt(size_t r) {
    Row row;
    row.id = static_cast<int>(r);
    if (r % 101 != 0) row.k = static_cast<int>((r * 7) % kKeys);
    if (r % 89 != 0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "value-%05zu-padded-out-to-a-wider-string", (r * 13) % kStrings);
        row.s = buf;
    }
    row.m = static_cast<int64_t>((r * 31) % kMarks);
    return row;
}

// Writes every row as a .tbl line, \N for NULL.
void WriteRows(const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    for (size_t r = 0; r < kRows; ++r) {
        const Row row = RowAt(r);
        out << row.id << '|' << (row.k ? std::to_string(*row.k) : "\\N") << '|' << (row.s ? *row.s : "\\N") << '|' << row.m << "|\n";
    }
}

// One row of d: money keys in narrow and wide NUMERIC, and a DOUBLE key.
struct NumberRow {
    int id{0};
    std::optional<int64_t> narrow;    // NUMERIC(15,2), in cents
    std::optional<int64_t> wide;      // NUMERIC(24,2), in cents
    std::optional<int64_t> quarters;  // the DOUBLE key, in quarters
};

// Row r of d: each key repeats 10 to 13 times, with its own NULLs.
NumberRow NumberRowAt(size_t r) {
    NumberRow row;
    row.id = static_cast<int>(r);
    if (r % 97 != 0) row.narrow = static_cast<int64_t>((r * 17) % 20000) - 7000;
    if (r % 83 != 0) row.wide = static_cast<int64_t>((r * 19) % 25000) * 7 - 50000;
    if (r % 79 != 0) row.quarters = static_cast<int64_t>((r * 23) % 22000) - 4000;
    return row;
}

// Cents as a NUMERIC literal, such as -70.05.
std::string CentsText(int64_t cents) {
    const long long magnitude = cents < 0 ? -cents : cents;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%lld.%02lld", cents < 0 ? "-" : "", magnitude / 100, magnitude % 100);
    return buf;
}

// Row id's padding string in d, wide enough that squeezed sorts spill.
std::string PadText(int id) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "row-%07d-padded-out-to-a-wider-string", id);
    return buf;
}

// Writes every row of d as a .tbl line, \N for NULL.
void WriteNumberRows(const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    for (size_t r = 0; r < kRows; ++r) {
        const NumberRow row = NumberRowAt(r);
        out << row.id << '|' << (row.narrow ? CentsText(*row.narrow) : "\\N") << '|' << (row.wide ? CentsText(*row.wide) : "\\N") << '|'
            << (row.quarters ? CentsText(*row.quarters * 25) : "\\N") << '|' << PadText(row.id) << "|\n";
    }
}

// Each key's kept row as "key|id", in the query's order: keys descending or not,
// NULL first or last, keeping the largest id or the smallest.
template <typename Key, typename Text>
std::vector<std::string> KeptPerKey(const std::vector<std::pair<std::optional<Key>, int>>& rows, bool descending, bool nulls_first, bool largest_id,
                                    Text text) {
    std::map<Key, int> best;
    std::optional<int> null_best;
    const auto better = [largest_id](int id, int kept) { return largest_id ? id > kept : id < kept; };
    for (const auto& [key, id] : rows) {
        if (!key) {
            if (!null_best || better(id, *null_best)) null_best = id;
            continue;
        }
        auto [it, added] = best.emplace(*key, id);
        if (!added && better(id, it->second)) it->second = id;
    }
    std::vector<std::string> out;
    for (const auto& [key, id] : best) out.push_back(text(key) + "|" + std::to_string(id));
    if (descending) std::reverse(out.begin(), out.end());
    if (null_best) out.insert(nulls_first ? out.begin() : out.end(), "NULL|" + std::to_string(*null_best));
    return out;
}

// Appends each "key|id" row's padding string, as d_p.
std::vector<std::string> WithPad(std::vector<std::string> rows) {
    for (std::string& row : rows) row += "|" + PadText(std::stoi(row.substr(row.rfind('|') + 1)));
    return rows;
}

// A cell as text, NULL as NULL.
std::string Cell(const std::optional<int>& v) { return v ? std::to_string(*v) : "NULL"; }
std::string Cell(const std::optional<std::string>& v) { return v ? *v : "NULL"; }

// Every floor and `grants` of shared room; with no grants nothing is left to share.
QueryOptions Squeezed(unsigned threads, size_t grants) {
    QueryOptions options;
    options.threads = threads;
    options.memory_limit = threads * parallel::kWorkerMinimumBytes + grants * parallel::kGrantBytes;
    return options;
}

// One way to run a query.
struct RunConfig {
    std::string name;
    QueryOptions options;
    bool squeezed{false};
};

// One thread, 18 threads, 18 spilling everything, and 18 with only their floors.
std::vector<RunConfig> Configs() {
    QueryOptions one;
    one.threads = 1;
    QueryOptions many;
    many.threads = kThreads;
    QueryOptions spilled = many;
    spilled.spill_everything = true;
    return {{"one thread", one, false}, {"18 threads", many, false}, {"spilled", spilled, false}, {"squeezed", Squeezed(kThreads, 0), true}};
}

// A row's bytes, then one flag per column: a NULL equals only a NULL.
std::string RowBytes(const Tuple& t, uint32_t columns) {
    std::string out(t.GetData(), t.GetLength());
    for (uint32_t c = 0; c < columns; ++c) out += t.IsNull(c) ? '1' : '0';
    return out;
}

// Every row's bytes, in order or sorted.
std::vector<std::string> RowsOf(const QueryResult& result, bool ordered) {
    std::vector<std::string> rows;
    rows.reserve(result.tuples.size());
    for (const Tuple& t : result.tuples) rows.push_back(RowBytes(t, result.schema.GetColumnCount()));
    if (!ordered) std::sort(rows.begin(), rows.end());
    return rows;
}

// Every row as text, cells split by '|', NULL as NULL.
std::vector<std::string> TextRows(const QueryResult& result) {
    std::vector<std::string> rows;
    rows.reserve(result.tuples.size());
    for (const Tuple& t : result.tuples) {
        std::string row;
        for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) {
            row += (c > 0 ? "|" : "") + (t.IsNull(c) ? std::string("NULL") : t.GetValue(result.schema, c).ToString());
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

// The column types, so two results compare as the same columns.
std::vector<TypeId> TypesOf(const QueryResult& result) {
    std::vector<TypeId> types;
    for (const Column& c : result.schema.GetColumns()) types.push_back(c.type);
    return types;
}

// The plan's node lines, indented by depth, without their details.
std::vector<std::string> NodeLines(const PlanNode& plan) {
    std::vector<std::string> lines;
    std::istringstream in(test::DumpPlan(plan));
    for (std::string line; std::getline(in, line);) {
        if (line.find("| ") == std::string::npos) lines.push_back(line);
    }
    return lines;
}

// The generated table, loaded once for the suite.
class ParallelDistinctTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;
    static std::vector<Row> rows_;
    static std::vector<NumberRow> numbers_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_distinct_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 4096);
        db_->SetTempDirectory(file_ + "_spill");

        const std::string path = file_ + "_g.tbl";
        WriteRows(path);
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable("g",
                       Schema({Column("g_id", TypeId::INTEGER), Column("g_k", TypeId::INTEGER, true), Column("g_s", ColumnType::Varchar(48), true),
                               Column("g_m", TypeId::BIGINT)}),
                       path, options);
        std::filesystem::remove(path);
        for (size_t r = 0; r < kRows; ++r) rows_.push_back(RowAt(r));

        const std::string number_path = file_ + "_d.tbl";
        WriteNumberRows(number_path);
        db_->LoadTable("d",
                       Schema({Column("d_id", TypeId::INTEGER), Column("d_n", ColumnType::Numeric(15, 2), true),
                               Column("d_w", ColumnType::Numeric(24, 2), true), Column("d_f", ColumnType::Double(), true),
                               Column("d_p", ColumnType::Varchar(48))}),
                       number_path, options);
        std::filesystem::remove(number_path);
        for (size_t r = 0; r < kRows; ++r) numbers_.push_back(NumberRowAt(r));
    }

    // Also runs when the setup threw part way, so db_ may be empty.
    static void TearDownTestSuite() {
        const std::string temp_dir = db_ ? db_->GetTempDirectory() : file_ + "_spill";
        db_.reset();
        std::filesystem::remove(file_);
        std::filesystem::remove_all(temp_dir);
        rows_.clear();
        numbers_.clear();
    }

    // Runs sql every way and expects the same bytes each time; returns the one-thread result.
    // With squeeze_spills, the squeezed run must reach the floors and spill.
    static QueryResult SameEverywhere(const std::string& sql, bool ordered, bool squeeze_spills) {
        SCOPED_TRACE(sql);
        std::optional<QueryResult> first;
        for (const RunConfig& config : Configs()) {
            SCOPED_TRACE(config.name);
            QueryResult result = db_->ExecuteSQL(sql, config.options);
            if (config.squeezed && squeeze_spills) {
                EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << "the squeezed run should spill";
            }
            if (!first) {
                first = std::move(result);
                continue;
            }
            EXPECT_EQ(TypesOf(result), TypesOf(*first));
            EXPECT_EQ(result.tuples.size(), first->tuples.size());
            EXPECT_TRUE(RowsOf(result, ordered) == RowsOf(*first, ordered)) << "rows differ from one thread's";
        }
        return std::move(*first);
    }

    // The database's plan for sql, as ExecuteSQL makes it.
    static std::unique_ptr<PlanNode> PlanOf(const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        return planner.Plan(std::move(*Parser(sql).Parse()));
    }

    // Each g_k's row with the largest g_id, keys ascending and NULL last.
    static std::vector<std::string> LastIdPerKey() {
        std::map<int, int> best;
        int null_best = -1;
        for (const Row& row : rows_) {
            if (!row.k) {
                null_best = std::max(null_best, row.id);
                continue;
            }
            auto [it, added] = best.emplace(*row.k, row.id);
            if (!added) it->second = std::max(it->second, row.id);
        }
        std::vector<std::string> out;
        for (const auto& [k, id] : best) out.push_back(std::to_string(k) + "|" + std::to_string(id));
        if (null_best >= 0) out.push_back("NULL|" + std::to_string(null_best));
        return out;
    }
};

std::unique_ptr<Database> ParallelDistinctTest::db_;
std::string ParallelDistinctTest::file_;
std::vector<Row> ParallelDistinctTest::rows_;
std::vector<NumberRow> ParallelDistinctTest::numbers_;

// DISTINCT groups by every output: GROUP BY's rows, NULLs as one value.
TEST_F(ParallelDistinctTest, DistinctEqualsGroupBy) {
    const QueryResult distinct = SameEverywhere("SELECT DISTINCT g_k, g_s FROM g", false, true);

    QueryOptions one;
    one.threads = 1;
    const QueryResult grouped = db_->ExecuteSQL("SELECT g_k, g_s FROM g GROUP BY g_k, g_s", one);
    EXPECT_EQ(TypesOf(distinct), TypesOf(grouped));
    EXPECT_TRUE(RowsOf(distinct, false) == RowsOf(grouped, false)) << "DISTINCT and GROUP BY differ";

    std::set<std::pair<std::string, std::string>> pairs;
    for (const Row& row : rows_) pairs.emplace(Cell(row.k), Cell(row.s));
    EXPECT_EQ(distinct.tuples.size(), pairs.size());

    std::set<std::pair<std::string, std::string>> got;
    for (const std::string& text : TextRows(distinct)) {
        const size_t bar = text.find('|');
        EXPECT_TRUE(got.emplace(text.substr(0, bar), text.substr(bar + 1)).second) << "a repeated row: " << text;
    }
    EXPECT_TRUE(got == pairs) << "the distinct rows differ from the table's";
}

// Outputs that share a name are separate keys, taken by position.
TEST_F(ParallelDistinctTest, DistinctWithDuplicateOutputNames) {
    const QueryResult twice = SameEverywhere("SELECT DISTINCT g_k, g_k, g_s FROM g", false, true);
    ASSERT_EQ(twice.schema.GetColumnCount(), 3u);
    const QueryResult pairs = db_->ExecuteSQL("SELECT DISTINCT g_k, g_s FROM g");
    EXPECT_EQ(twice.tuples.size(), pairs.tuples.size());
    std::vector<std::string> narrowed;
    for (const std::string& text : TextRows(twice)) {
        const size_t first = text.find('|');
        const size_t second = text.find('|', first + 1);
        EXPECT_EQ(text.substr(0, first), text.substr(first + 1, second - first - 1)) << "the two g_k outputs differ: " << text;
        narrowed.push_back(text.substr(first + 1));
    }
    std::vector<std::string> want = TextRows(pairs);
    std::sort(narrowed.begin(), narrowed.end());
    std::sort(want.begin(), want.end());
    EXPECT_TRUE(narrowed == want);

    // Two different columns under one alias stay two keys.
    const QueryResult aliased = SameEverywhere("SELECT DISTINCT g_k AS x, g_s AS x FROM g", false, true);
    const QueryResult grouped = db_->ExecuteSQL("SELECT g_k, g_s FROM g GROUP BY g_k, g_s");
    EXPECT_TRUE(RowsOf(aliased, false) == RowsOf(grouped, false)) << "the aliased keys were merged";
    std::set<std::pair<std::string, std::string>> want_pairs;
    for (const Row& row : rows_) want_pairs.emplace(Cell(row.k), Cell(row.s));
    EXPECT_EQ(aliased.tuples.size(), want_pairs.size());
}

// The DISTINCT aggregate keys on each output by position: new ids, the outputs' nullability.
TEST_F(ParallelDistinctTest, DistinctPlanKeysByPosition) {
    const auto plan = PlanOf("SELECT DISTINCT g_k AS x, g_m AS x FROM g");
    ASSERT_EQ(plan->type, PlanNodeType::AGGREGATE);
    const auto& distinct = static_cast<const AggregatePlanNode&>(*plan);
    EXPECT_TRUE(distinct.aggregate_funcs.empty());
    ASSERT_EQ(distinct.group_by_exprs.size(), 2u);
    const Schema& outputs = distinct.children[0]->output_schema;
    ASSERT_EQ(distinct.children[0]->type, PlanNodeType::PROJECTION);
    for (uint32_t c = 0; c < 2; ++c) {
        const auto& key = static_cast<const ColumnRef&>(*distinct.group_by_exprs[c]);
        EXPECT_EQ(key.bound_index, std::optional<uint32_t>(c)) << "key " << c << " reads another output";
        const Column& out = distinct.output_schema.GetColumn(c);
        EXPECT_EQ(out.name, "x");
        EXPECT_EQ(out.type, outputs.GetColumn(c).type);
        EXPECT_EQ(out.nullable, outputs.GetColumn(c).nullable);
        EXPECT_NE(out.id, outputs.GetColumn(0).id);
        EXPECT_NE(out.id, outputs.GetColumn(1).id);
    }
    EXPECT_TRUE(distinct.output_schema.GetColumn(0).nullable);
    EXPECT_FALSE(distinct.output_schema.GetColumn(1).nullable);
    EXPECT_NE(distinct.output_schema.GetColumn(0).id, distinct.output_schema.GetColumn(1).id);
}

// DISTINCT ON keeps the first row of each key in ORDER BY order,
// and analyze charges its rows to its own node.
TEST_F(ParallelDistinctTest, DistinctOnKeepsFirstInOrder) {
    const std::string sql = "SELECT DISTINCT ON (g_k) g_k, g_id, g_s FROM g ORDER BY g_k, g_s DESC NULLS LAST, g_id";
    const QueryResult result = SameEverywhere(sql, true, true);

    // By hand: per key, the largest g_s, NULL last, then the smallest g_id.
    const auto before = [](const Row& a, const Row& b) {
        if (a.s.has_value() != b.s.has_value()) return a.s.has_value();
        if (a.s && *a.s != *b.s) return *a.s > *b.s;
        return a.id < b.id;
    };
    std::map<int, const Row*> first;
    const Row* null_first = nullptr;
    for (const Row& row : rows_) {
        const Row** slot = row.k ? &first[*row.k] : &null_first;
        if (*slot == nullptr || before(row, **slot)) *slot = &row;
    }
    std::vector<std::string> want;
    const auto text = [](const Row& row) { return Cell(row.k) + "|" + std::to_string(row.id) + "|" + Cell(row.s); };
    for (const auto& [k, row] : first) want.push_back(text(*row));
    if (null_first != nullptr) want.push_back(text(*null_first));
    EXPECT_EQ(want.size(), kKeys + 1);
    EXPECT_TRUE(TextRows(result) == want) << "DISTINCT ON kept other rows";

    // analyze counts the rows the operator keeps against its own node.
    QueryOptions analyzed;
    analyzed.threads = kThreads;
    analyzed.analyze = true;
    const QueryResult profiled = db_->ExecuteSQL(sql, analyzed);
    const auto& ops = profiled.profile.operators;
    const auto it = std::find_if(ops.begin(), ops.end(), [](const OperatorProfile& op) { return op.name == "DistinctOn"; });
    ASSERT_NE(it, ops.end()) << "no DistinctOn operator in the profile";
    EXPECT_EQ(it->rows, want.size());
}

// A LIMIT above DISTINCT ON counts kept rows; it never becomes the sort's top n.
TEST_F(ParallelDistinctTest, DistinctOnWithLimitIsNotATopN) {
    // Each kept row also carries its string, so the squeezed sort spills.
    const std::vector<std::string> per_key = LastIdPerKey();
    std::vector<std::string> want(per_key.begin(), per_key.begin() + 7);
    for (std::string& row : want) row += "|" + Cell(RowAt(std::stoul(row.substr(row.find('|') + 1))).s);

    const std::string sql = "SELECT DISTINCT ON (g_k) g_k, g_id, g_s FROM g ORDER BY g_k, g_id DESC LIMIT 7";
    EXPECT_EQ(NodeLines(*PlanOf(sql)), (std::vector<std::string>{"Limit", "  DistinctOn", "    Sort", "      Projection", "        SeqScan g"}));
    EXPECT_TRUE(TextRows(SameEverywhere(sql, true, true)) == want);

    // With a hidden key the LIMIT stays under the projection that drops it.
    const std::string hidden = "SELECT DISTINCT ON (g_k) g_id, g_s FROM g ORDER BY g_k, g_id DESC LIMIT 7";
    EXPECT_EQ(NodeLines(*PlanOf(hidden)),
              (std::vector<std::string>{"Projection", "  Limit", "    DistinctOn", "      Sort", "        Projection", "          SeqScan g"}));
    std::vector<std::string> ids;
    for (const std::string& row : want) ids.push_back(row.substr(row.find('|') + 1));
    EXPECT_TRUE(TextRows(SameEverywhere(hidden, true, true)) == ids);
}

// With no ORDER BY, DISTINCT ON sorts by its keys, then every output,
// so each key keeps its smallest row: g_s first, NULL last, then g_id.
TEST_F(ParallelDistinctTest, DistinctOnWithoutOrderByKeepsSmallestRow) {
    const QueryResult result = SameEverywhere("SELECT DISTINCT ON (g_k) g_k, g_s, g_id FROM g", true, true);

    const auto before = [](const Row& a, const Row& b) {
        if (a.s.has_value() != b.s.has_value()) return a.s.has_value();
        if (a.s && *a.s != *b.s) return *a.s < *b.s;
        return a.id < b.id;
    };
    std::map<int, const Row*> first;
    const Row* null_first = nullptr;
    for (const Row& row : rows_) {
        const Row** slot = row.k ? &first[*row.k] : &null_first;
        if (*slot == nullptr || before(row, **slot)) *slot = &row;
    }
    std::vector<std::string> want;
    const auto text = [](const Row& row) { return Cell(row.k) + "|" + Cell(row.s) + "|" + std::to_string(row.id); };
    for (const auto& [k, row] : first) want.push_back(text(*row));
    if (null_first != nullptr) want.push_back(text(*null_first));
    EXPECT_EQ(want.size(), kKeys + 1);
    EXPECT_TRUE(TextRows(result) == want) << "DISTINCT ON without ORDER BY kept other rows";
}

// The whole dump of a DISTINCT ON plan, its keys line included.
TEST_F(ParallelDistinctTest, DistinctOnPlanDump) {
    const std::string want =
        "Projection\n"
        "| schema: g_id INTEGER\n"
        "| exprs: g_id@0\n"
        "  Limit\n"
        "  | schema: g_id INTEGER, expr INTEGER\n"
        "  | limit: 3\n"
        "    DistinctOn\n"
        "    | schema: g_id INTEGER, expr INTEGER\n"
        "    | keys: expr@1\n"
        "      Sort\n"
        "      | schema: g_id INTEGER, expr INTEGER\n"
        "      | keys: expr@1 ASC, g_id@0 DESC\n"
        "        Projection\n"
        "        | schema: g_id INTEGER, expr INTEGER\n"
        "        | exprs: g_id@0, (g_k@1 / INTEGER:2)\n"
        "          SeqScan g\n"
        "          | schema: g_id INTEGER, g_k INTEGER, g_s VARCHAR, g_m BIGINT\n"
        "          | read_columns: [0, 1]\n"
        "          | skip_conjuncts: none\n";
    EXPECT_EQ(test::DumpPlan(*PlanOf("SELECT DISTINCT ON (g_k / 2) g_id FROM g ORDER BY g_k / 2, g_id DESC LIMIT 3")), want);
}

// A string key carried across about 130 sorted batches; NULL keys are one group, last.
TEST_F(ParallelDistinctTest, DistinctOnStringKeyAcrossBatches) {
    const QueryResult result = SameEverywhere("SELECT DISTINCT ON (g_s) g_s, g_id FROM g ORDER BY g_s, g_id DESC", true, true);
    std::vector<std::pair<std::optional<std::string>, int>> keys;
    for (const Row& row : rows_) keys.emplace_back(row.s, row.id);
    const auto want = KeptPerKey(keys, false, false, true, [](const std::string& s) { return s; });
    EXPECT_EQ(want.size(), kStrings + 1);
    EXPECT_TRUE(TextRows(result) == want) << "DISTINCT ON a string key kept other rows";
}

// A NUMERIC(15,2) key, held in 64 bits, across batches; NULL keys first.
TEST_F(ParallelDistinctTest, DistinctOnNarrowNumericKeyAcrossBatches) {
    const QueryResult result = SameEverywhere("SELECT DISTINCT ON (d_n) d_n, d_id, d_p FROM d ORDER BY d_n NULLS FIRST, d_id DESC", true, true);
    std::vector<std::pair<std::optional<int64_t>, int>> keys;
    for (const NumberRow& row : numbers_) keys.emplace_back(row.narrow, row.id);
    const auto want = WithPad(KeptPerKey(keys, false, true, true, [](int64_t cents) { return Value(static_cast<double>(cents) / 100.0).ToString(); }));
    EXPECT_EQ(want.size(), 20001u);
    EXPECT_TRUE(TextRows(result) == want) << "DISTINCT ON a narrow NUMERIC key kept other rows";
}

// A NUMERIC(24,2) key, held in 128 bits, descending, so NULL keys come first.
TEST_F(ParallelDistinctTest, DistinctOnWideNumericKeyAcrossBatches) {
    const QueryResult result = SameEverywhere("SELECT DISTINCT ON (d_w) d_w, d_id, d_p FROM d ORDER BY d_w DESC, d_id DESC", true, true);
    std::vector<std::pair<std::optional<int64_t>, int>> keys;
    for (const NumberRow& row : numbers_) keys.emplace_back(row.wide, row.id);
    const auto want = WithPad(KeptPerKey(keys, true, true, true, [](int64_t cents) { return Value(static_cast<double>(cents) / 100.0).ToString(); }));
    EXPECT_EQ(want.size(), 25001u);
    EXPECT_TRUE(TextRows(result) == want) << "DISTINCT ON a wide NUMERIC key kept other rows";
}

// A DOUBLE key across batches, descending with NULL keys last, keeping the smallest id.
TEST_F(ParallelDistinctTest, DistinctOnDoubleKeyAcrossBatches) {
    const QueryResult result = SameEverywhere("SELECT DISTINCT ON (d_f) d_f, d_id, d_p FROM d ORDER BY d_f DESC NULLS LAST, d_id", true, true);
    std::vector<std::pair<std::optional<int64_t>, int>> keys;
    for (const NumberRow& row : numbers_) keys.emplace_back(row.quarters, row.id);
    const auto want = WithPad(KeptPerKey(keys, true, false, false, [](int64_t quarters) { return Value(static_cast<double>(quarters) / 4.0).ToString(); }));
    EXPECT_EQ(want.size(), 22001u);
    EXPECT_TRUE(TextRows(result) == want) << "DISTINCT ON a DOUBLE key kept other rows";
}

// DISTINCT over a LEFT join across row groups: padded rows and real NULLs are one value.
TEST_F(ParallelDistinctTest, DistinctOverLeftJoinPaddedRows) {
    // Every non-NULL g_k meets the row whose g_id it is; a NULL g_k pads b.
    const std::string sql = "SELECT DISTINCT a.g_m, b.g_s FROM g a LEFT JOIN g b ON b.g_id = a.g_k";
    const std::vector<std::string> lines = NodeLines(*PlanOf(sql));
    EXPECT_TRUE(std::find_if(lines.begin(), lines.end(), [](const std::string& l) { return l.find("HashJoin LEFT") != std::string::npos; }) != lines.end());
    const QueryResult result = SameEverywhere(sql, false, true);

    std::set<std::pair<int64_t, std::string>> want;
    size_t padded = 0;
    size_t real_nulls = 0;
    for (const Row& row : rows_) {
        if (!row.k) {
            ++padded;
            want.emplace(row.m, "NULL");
            continue;
        }
        const std::optional<std::string> joined = RowAt(static_cast<size_t>(*row.k)).s;
        if (!joined) ++real_nulls;
        want.emplace(row.m, Cell(joined));
    }
    ASSERT_GT(padded, 0u);
    ASSERT_GT(real_nulls, 0u);

    std::set<std::pair<int64_t, std::string>> got;
    for (const std::string& text : TextRows(result)) {
        const size_t bar = text.find('|');
        EXPECT_TRUE(got.emplace(std::stoll(text.substr(0, bar)), text.substr(bar + 1)).second) << "a repeated row: " << text;
    }
    EXPECT_EQ(result.tuples.size(), want.size());
    EXPECT_TRUE(got == want) << "the distinct rows differ from the join's";
}

}  // namespace
}  // namespace shilmandb
