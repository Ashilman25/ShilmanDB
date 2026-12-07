#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/database.hpp"
#include "executor/parallel/memory_budget.hpp"

// agg(DISTINCT x) over five row groups: the same bytes at one and 18 threads,
// spilled and squeezed, and the answers GROUP BY the keys and x gives.
namespace shilmandb {
namespace {

constexpr size_t kRows = 4 * 65536 + 4000;  // five row groups
constexpr unsigned kThreads = 18;
constexpr int kKeys = 64;          // g_k's values, besides NULL
constexpr int kValues = 60000;     // g_x's values, besides NULL
constexpr int kStrings = 5000;     // g_s's values, besides NULL
constexpr int64_t kCents = 100000;  // g_m's values, in cents, besides NULL

// One generated row; a NULL is an empty optional.
struct Row {
    int id{0};
    std::optional<int> k;
    std::optional<int> x;
    std::optional<int64_t> cents;
    std::optional<std::string> s;
    int64_t b{0};
};

// Row r of g. A NULL g_k always has a NULL g_x,
// so that group has no value of x.
Row RowAt(size_t r) {
    Row row;
    row.id = static_cast<int>(r);
    if (r % 97 != 0) row.k = static_cast<int>((r * 37) % kKeys);
    if (row.k && r % 53 != 0) row.x = static_cast<int>((r * 7919) % kValues);
    if (r % 61 != 0) row.cents = static_cast<int64_t>((r * 31) % kCents) - kCents / 2;
    if (r % 71 != 0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "string-%04zu-padded-out-to-be-wider", (r * 13) % kStrings);
        row.s = buf;
    }
    row.b = static_cast<int64_t>((r * 104729) % 3000000000ULL) - 1500000000;
    return row;
}

// Cents as NUMERIC text, such as -12.05.
std::string Money(int64_t cents) {
    const int64_t whole = std::llabs(cents);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%s%lld.%02lld", cents < 0 ? "-" : "", static_cast<long long>(whole / 100), static_cast<long long>(whole % 100));
    return buf;
}

// Writes every row as a .tbl line, \N for NULL.
void WriteRows(const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    for (size_t r = 0; r < kRows; ++r) {
        const Row row = RowAt(r);
        out << row.id << '|' << (row.k ? std::to_string(*row.k) : "\\N") << '|' << (row.x ? std::to_string(*row.x) : "\\N") << '|'
            << (row.cents ? Money(*row.cents) : "\\N") << '|' << (row.s ? *row.s : "\\N") << '|' << row.b << "|\n";
    }
}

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

// The column types, so two results compare as the same columns.
std::vector<TypeId> TypesOf(const QueryResult& result) {
    std::vector<TypeId> types;
    for (const Column& c : result.schema.GetColumns()) types.push_back(c.type);
    return types;
}

// A DECIMAL cell prints as exact cents, a whole number or a 6-place average.
enum class Shown { CENTS, WHOLE, AVERAGE };

// A cell as text: integers, strings and dates as Value prints them, NULL as NULL.
// Every sum here fits 2^53 in cents, but BIGINT sums, which print WHOLE.
std::string CellText(const QueryResult& result, const Tuple& t, uint32_t c, Shown shown) {
    if (t.IsNull(c)) return "NULL";
    const Value v = t.GetValue(result.schema, c);
    if (v.type_ != TypeId::DECIMAL) return v.ToString();
    char buf[64];
    switch (shown) {
        case Shown::AVERAGE: std::snprintf(buf, sizeof(buf), "%.6f", v.decimal_); return buf;
        case Shown::WHOLE: return std::to_string(std::llround(v.decimal_));
        case Shown::CENTS: break;
    }
    return Money(std::llround(v.decimal_ * 100));
}

// Every row as text; DECIMAL columns print as cents unless `shown` says otherwise.
std::vector<std::string> TextRows(const QueryResult& result, const std::map<uint32_t, Shown>& shown = {}) {
    std::vector<std::string> rows;
    for (const Tuple& t : result.tuples) {
        std::string row;
        for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) {
            const auto it = shown.find(c);
            row += (c > 0 ? "|" : "") + CellText(result, t, c, it == shown.end() ? Shown::CENTS : it->second);
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

// A sorted copy, to compare rows as a multiset.
std::vector<std::string> Sorted(std::vector<std::string> rows) {
    std::sort(rows.begin(), rows.end());
    return rows;
}

// An optional as text, NULL as NULL.
template <typename T>
std::string Text(const std::optional<T>& v) {
    return v ? std::to_string(*v) : "NULL";
}

// The generated table, loaded once for the suite.
class ParallelDistinctAggregateTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;
    static std::vector<Row> rows_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_distinct_agg_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 4096);
        db_->SetTempDirectory(file_ + "_spill");

        const std::string path = file_ + "_g.tbl";
        WriteRows(path);
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable("g",
                       Schema({Column("g_id", TypeId::INTEGER), Column("g_k", TypeId::INTEGER, true), Column("g_x", TypeId::INTEGER, true),
                               Column("g_m", ColumnType::Numeric(12, 2), true), Column("g_s", ColumnType::Varchar(40), true),
                               Column("g_b", TypeId::BIGINT)}),
                       path, options);
        std::filesystem::remove(path);
        for (size_t r = 0; r < kRows; ++r) rows_.push_back(RowAt(r));
    }

    // Also runs when the setup threw part way, so db_ may be empty.
    static void TearDownTestSuite() {
        const std::string temp_dir = db_ ? db_->GetTempDirectory() : file_ + "_spill";
        db_.reset();
        std::filesystem::remove(file_);
        std::filesystem::remove_all(temp_dir);
        rows_.clear();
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
};

std::unique_ptr<Database> ParallelDistinctAggregateTest::db_;
std::string ParallelDistinctAggregateTest::file_;
std::vector<Row> ParallelDistinctAggregateTest::rows_;

// Grouped, with plain aggregates beside: GROUP BY g_k, g_x then a fold per g_k,
// and the rows by hand, give the same. The NULL key's group has no x.
TEST_F(ParallelDistinctAggregateTest, GroupedEqualsGroupByThenAggregate) {
    const std::string sql =
        "SELECT g_k, COUNT(DISTINCT g_x), SUM(DISTINCT g_x), MIN(DISTINCT g_x), MAX(DISTINCT g_x), COUNT(*), COUNT(g_m), SUM(g_m), "
        "MIN(g_s), MAX(g_s) FROM g GROUP BY g_k";
    const QueryResult result = SameEverywhere(sql, false, true);
    ASSERT_EQ(result.schema.GetColumnCount(), 10u);
    EXPECT_EQ(result.schema.GetColumn(1).type, TypeId::BIGINT);
    EXPECT_EQ(result.schema.GetColumn(5).type, TypeId::BIGINT);

    // Another way: group by the keys and x, then fold each key's groups here.
    struct Fold {
        int64_t distinct{0};
        int64_t sum{0};
        std::optional<int> min;
        std::optional<int> max;
        int64_t rows{0};
        int64_t with_m{0};
        std::optional<int64_t> cents;
        std::optional<std::string> min_s;
        std::optional<std::string> max_s;
    };
    QueryOptions one;
    one.threads = 1;
    const QueryResult grouped = db_->ExecuteSQL("SELECT g_k, g_x, COUNT(*), COUNT(g_m), SUM(g_m), MIN(g_s), MAX(g_s) FROM g GROUP BY g_k, g_x", one);
    std::map<std::string, Fold> folds;
    for (const Tuple& t : grouped.tuples) {
        const Schema& s = grouped.schema;
        Fold& f = folds[t.IsNull(0) ? "NULL" : std::to_string(t.GetValue(s, 0).integer_)];
        if (!t.IsNull(1)) {
            const int x = t.GetValue(s, 1).integer_;
            ++f.distinct;
            f.sum += x;
            f.min = f.min ? std::min(*f.min, x) : x;
            f.max = f.max ? std::max(*f.max, x) : x;
        }
        f.rows += t.GetValue(s, 2).bigint_;
        f.with_m += t.GetValue(s, 3).bigint_;
        if (!t.IsNull(4)) f.cents = f.cents.value_or(0) + std::llround(t.GetValue(s, 4).decimal_ * 100);
        if (!t.IsNull(5)) {
            const std::string lo = t.GetValue(s, 5).ToString();
            const std::string hi = t.GetValue(s, 6).ToString();
            f.min_s = f.min_s ? std::min(*f.min_s, lo) : lo;
            f.max_s = f.max_s ? std::max(*f.max_s, hi) : hi;
        }
    }
    std::vector<std::string> want;
    for (const auto& [k, f] : folds) {
        want.push_back(k + "|" + std::to_string(f.distinct) + "|" + (f.distinct > 0 ? Money(f.sum * 100) : "NULL") + "|" + Text(f.min) + "|" + Text(f.max) + "|" +
                       std::to_string(f.rows) + "|" + std::to_string(f.with_m) + "|" + (f.cents ? Money(*f.cents) : "NULL") + "|" + f.min_s.value_or("NULL") +
                       "|" + f.max_s.value_or("NULL"));
    }
    EXPECT_EQ(folds.size(), static_cast<size_t>(kKeys + 1));
    EXPECT_TRUE(Sorted(TextRows(result)) == Sorted(want)) << "the distinct aggregates differ from GROUP BY then fold";

    // By hand: the NULL key's group counts its rows but no x.
    std::map<int, std::set<int>> distinct;
    int64_t null_rows = 0;
    for (const Row& row : rows_) {
        if (!row.k) {
            ++null_rows;
            continue;
        }
        if (row.x) distinct[*row.k].insert(*row.x);
    }
    EXPECT_EQ(folds["NULL"].distinct, 0);
    EXPECT_FALSE(folds["NULL"].min.has_value());
    EXPECT_EQ(folds["NULL"].rows, null_rows);
    for (const auto& [k, values] : distinct) EXPECT_EQ(folds[std::to_string(k)].distinct, static_cast<int64_t>(values.size())) << "key " << k;
}

// Global: one row, and over no rows COUNT(DISTINCT) and COUNT(*) give 0, the others NULL.
TEST_F(ParallelDistinctAggregateTest, GlobalAndEmpty) {
    const std::string sql = "SELECT COUNT(DISTINCT g_x), SUM(DISTINCT g_x), AVG(DISTINCT g_x), COUNT(*), SUM(g_b), MIN(g_m), MAX(g_s) FROM g";
    const QueryResult result = SameEverywhere(sql, false, true);

    std::set<int> values;
    int64_t sum_b = 0;
    std::optional<int64_t> min_cents;
    std::optional<std::string> max_s;
    for (const Row& row : rows_) {
        if (row.x) values.insert(*row.x);
        sum_b += row.b;
        if (row.cents) min_cents = min_cents ? std::min(*min_cents, *row.cents) : *row.cents;
        if (row.s) max_s = max_s ? std::max(*max_s, *row.s) : *row.s;
    }
    int64_t sum_x = 0;
    for (int x : values) sum_x += x;
    char average[64];
    std::snprintf(average, sizeof(average), "%.6f", static_cast<double>(sum_x) / static_cast<double>(values.size()));
    const std::string want = std::to_string(values.size()) + "|" + Money(sum_x * 100) + "|" + average + "|" + std::to_string(kRows) + "|" + std::to_string(sum_b) +
                             "|" + Money(*min_cents) + "|" + *max_s;
    const std::map<uint32_t, Shown> shown = {{2, Shown::AVERAGE}, {4, Shown::WHOLE}};
    EXPECT_EQ(TextRows(result, shown), (std::vector<std::string>{want}));

    const QueryResult empty = SameEverywhere(sql + " WHERE g_id < 0", false, false);
    EXPECT_EQ(TextRows(empty, shown), (std::vector<std::string>{"0|NULL|NULL|0|NULL|NULL|NULL"}));
    EXPECT_EQ(TextRows(SameEverywhere("SELECT g_k, COUNT(DISTINCT g_x), COUNT(*) FROM g WHERE g_id < 0 GROUP BY g_k", false, false)).size(), 0u);
}

// An expression key and an expression argument, and exact NUMERIC sums of distinct values.
TEST_F(ParallelDistinctAggregateTest, ExpressionsAndExactSums) {
    const QueryResult by_expression = SameEverywhere("SELECT g_k / 10, COUNT(DISTINCT g_x / 7), SUM(DISTINCT g_x / 7) FROM g GROUP BY g_k / 10", false, false);
    std::map<std::string, std::set<int>> per_key;
    for (const Row& row : rows_) {
        std::set<int>& values = per_key[row.k ? std::to_string(*row.k / 10) : "NULL"];
        if (row.x) values.insert(*row.x / 7);
    }
    std::vector<std::string> want;
    for (const auto& [key, values] : per_key) {
        int64_t sum = 0;
        for (int v : values) sum += v;
        want.push_back(key + "|" + std::to_string(values.size()) + "|" + (values.empty() ? "NULL" : Money(sum * 100)));
    }
    EXPECT_TRUE(Sorted(TextRows(by_expression)) == Sorted(want)) << "expression key or argument differs";

    // The strings make each worker's inner table pass its floor, so the squeezed run spills.
    const QueryResult money =
        SameEverywhere("SELECT g_k, COUNT(DISTINCT g_m), SUM(DISTINCT g_m), MAX(g_b), MIN(g_s), MAX(g_s), COUNT(*) FROM g GROUP BY g_k", false, true);
    struct Plain {
        std::set<int64_t> cents;
        std::optional<int64_t> max_b;
        std::optional<std::string> min_s;
        std::optional<std::string> max_s;
        int64_t rows{0};
    };
    std::map<std::string, Plain> plain;
    for (const Row& row : rows_) {
        Plain& p = plain[Text(row.k)];
        if (row.cents) p.cents.insert(*row.cents);
        p.max_b = p.max_b ? std::max(*p.max_b, row.b) : row.b;
        if (row.s) {
            p.min_s = p.min_s ? std::min(*p.min_s, *row.s) : *row.s;
            p.max_s = p.max_s ? std::max(*p.max_s, *row.s) : *row.s;
        }
        ++p.rows;
    }
    want.clear();
    for (const auto& [key, p] : plain) {
        int64_t sum = 0;
        for (int64_t v : p.cents) sum += v;
        want.push_back(key + "|" + std::to_string(p.cents.size()) + "|" + (p.cents.empty() ? "NULL" : Money(sum)) + "|" + Text(p.max_b) + "|" +
                       p.min_s.value_or("NULL") + "|" + p.max_s.value_or("NULL") + "|" + std::to_string(p.rows));
    }
    EXPECT_TRUE(Sorted(TextRows(money)) == Sorted(want)) << "exact distinct sums differ";
}

// HAVING and ORDER BY over a distinct aggregate, with a LIMIT on top.
TEST_F(ParallelDistinctAggregateTest, HavingAndOrderBy) {
    std::map<std::string, std::set<std::string>> strings;
    for (const Row& row : rows_) {
        std::set<std::string>& values = strings[Text(row.k)];
        if (row.s) values.insert(*row.s);
    }
    std::vector<std::pair<size_t, std::string>> counted;
    for (const auto& [key, values] : strings) counted.emplace_back(values.size(), key);
    std::vector<size_t> sizes;
    for (const auto& [n, key] : counted) sizes.push_back(n);
    std::sort(sizes.begin(), sizes.end());
    const size_t threshold = sizes[sizes.size() / 2];

    const std::string sql = "SELECT g_k, COUNT(DISTINCT g_s) AS n FROM g GROUP BY g_k HAVING COUNT(DISTINCT g_s) > " + std::to_string(threshold) +
                            " ORDER BY n DESC, g_k LIMIT 10";
    const QueryResult result = SameEverywhere(sql, true, false);

    // Keys order as numbers with NULL last.
    std::vector<std::tuple<size_t, int, std::string>> kept;
    for (const auto& [n, key] : counted) {
        if (n > threshold) kept.emplace_back(n, key == "NULL" ? INT32_MAX : std::stoi(key), key);
    }
    std::sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) {
        if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) > std::get<0>(b);
        return std::get<1>(a) < std::get<1>(b);
    });
    std::vector<std::string> want;
    for (size_t i = 0; i < kept.size() && i < 10; ++i) want.push_back(std::get<2>(kept[i]) + "|" + std::to_string(std::get<0>(kept[i])));
    ASSERT_FALSE(want.empty());
    EXPECT_EQ(TextRows(result), want);
}

}  // namespace
}  // namespace shilmandb
