#include <gtest/gtest.h>

#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "buffer/buffer_pool_manager.hpp"
#include "buffer/lru_eviction_policy.hpp"
#include "catalog/catalog.hpp"
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "storage/columnar/bulk_loader.hpp"
#include "storage/disk_manager.hpp"
#include "storage/slotted_page.hpp"
#include "types/tuple.hpp"

namespace shilmandb {
namespace {

// Runs fn and returns what it threw, or "" if it didn't throw.
template <typename Fn>
std::string ErrorOf(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

// Id, price and name: one column each of integer, money and text.
Schema ThreeColumns() {
    return Schema({Column("id", ColumnType::Integer()), Column("price", ColumnType::Numeric(15, 2)),
                   Column("name", ColumnType::Varchar(25))});
}

// Two integer columns for the bigger files.
Schema TwoInts() { return Schema({Column("a", ColumnType::Integer()), Column("b", ColumnType::Integer())}); }

// Rows of a and 2a, with line bad_line (1-based) replaced by bad_text.
std::string IntLines(size_t rows, size_t bad_line = 0, const std::string& bad_text = "") {
    std::string text;
    for (size_t n = 1; n <= rows; ++n) {
        text += n == bad_line ? bad_text : std::to_string(n) + "|" + std::to_string(n * 2);
        text += "\n";
    }
    return text;
}

// One page as the row store laid it out before the file had a header:
// the page header, one slot, one row at the page's end.
void WriteOldHeapFile(const std::string& path) {
    const Schema schema({Column("id", TypeId::INTEGER), Column("name", TypeId::VARCHAR)});
    const Tuple row({Value(int32_t{1}), Value(std::string("one"))}, schema);
    const auto length = static_cast<uint16_t>(row.GetLength());
    const auto offset = static_cast<uint16_t>(PAGE_SIZE - length);
    const PageHeader header{0, 1, static_cast<uint16_t>(PAGE_HEADER_SIZE + 2 * sizeof(uint16_t)), INVALID_PAGE_ID, 0};
    std::vector<char> page(PAGE_SIZE, 0);
    std::memcpy(page.data(), &header, sizeof(header));
    std::memcpy(page.data() + PAGE_HEADER_SIZE, &offset, sizeof(offset));
    std::memcpy(page.data() + PAGE_HEADER_SIZE + sizeof(offset), &length, sizeof(length));
    std::memcpy(page.data() + offset, row.GetData(), length);
    std::ofstream(path, std::ios::binary).write(page.data(), static_cast<std::streamsize>(page.size()));
}

// Columnar storage on two threads.
LoadOptions Columnar() {
    LoadOptions options;
    options.storage = StorageKind::COLUMNAR;
    options.threads = 2;
    return options;
}

// Checks two stats hold the same counts and ranges.
void ExpectSameStats(const TableStats& a, const TableStats& b) {
    EXPECT_EQ(a.row_count, b.row_count);
    EXPECT_EQ(a.page_count, b.page_count);
    EXPECT_EQ(a.distinct_counts, b.distinct_counts);
    ASSERT_EQ(a.min_max.size(), b.min_max.size());
    for (const auto& [name, range] : a.min_max) {
        auto it = b.min_max.find(name);
        ASSERT_NE(it, b.min_max.end()) << name;
        EXPECT_TRUE(range.min == it->second.min) << name;
        EXPECT_TRUE(range.max == it->second.max) << name;
    }
}

class ColumnarDatabaseTest : public ::testing::Test {
protected:
    std::string db_file_;
    std::vector<std::string> tbl_files_;

    void SetUp() override {
        db_file_ = TempPath(".db");
        std::filesystem::remove(db_file_);
    }

    void TearDown() override {
        std::filesystem::remove(db_file_);
        for (const auto& f : tbl_files_) std::filesystem::remove(f);
    }

    // A temp path unique to this process.
    static std::string TempPath(const std::string& suffix) {
        return (std::filesystem::temp_directory_path() /
                ("shilmandb_columnar_db_test_" + std::to_string(::getpid()) + suffix)).string();
    }

    // Writes text to a per-test .tbl file and returns its path.
    std::string WriteTbl(const std::string& what, const std::string& text) {
        const std::string path = TempPath("_" + what + ".tbl");
        std::ofstream(path, std::ios::binary) << text;
        tbl_files_.push_back(path);
        return path;
    }

    // The db file's size on disk.
    uint64_t FileBytes() const { return std::filesystem::file_size(db_file_); }
};

TEST_F(ColumnarDatabaseTest, LoadCloseReopen) {
    const std::string tbl = WriteTbl("three", "1|10.50|apple\n2|3.25|pear\n3|99.99|plum\n4|0.01|fig\n");
    TableStats loaded;
    {
        Database db(db_file_);
        db.LoadTable("fruit", ThreeColumns(), tbl, Columnar());
        auto* info = db.GetCatalog()->GetTable("fruit");
        ASSERT_NE(info, nullptr);
        EXPECT_EQ(info->storage, StorageKind::COLUMNAR);
        EXPECT_EQ(info->oid, 16384u);
        ASSERT_NE(info->columnar, nullptr);
        EXPECT_EQ(info->stats.row_count, 4u);
        loaded = info->stats;
    }

    Database db(db_file_);
    EXPECT_EQ(db.GetDiskManager()->GetReadStats().reads, 0u);
    EXPECT_EQ(db.GetBufferPoolManager()->GetMissCount(), 0u);

    auto* info = db.GetCatalog()->GetTable("fruit");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->storage, StorageKind::COLUMNAR);
    EXPECT_EQ(info->oid, 16384u);
    ASSERT_NE(info->columnar, nullptr);
    EXPECT_EQ(info->columnar->Meta().row_count, 4u);

    const Schema want = ThreeColumns();
    ASSERT_EQ(info->schema.GetColumnCount(), want.GetColumnCount());
    for (uint32_t i = 0; i < want.GetColumnCount(); ++i) {
        EXPECT_EQ(info->schema.GetColumn(i).name, want.GetColumn(i).name);
        EXPECT_EQ(info->schema.GetColumn(i).type, want.GetColumn(i).type);
        EXPECT_TRUE(info->schema.GetColumn(i).storage_type == want.GetColumn(i).storage_type);
        EXPECT_EQ(info->schema.GetColumn(i).nullable, want.GetColumn(i).nullable);
    }
    ExpectSameStats(info->stats, loaded);
}

TEST_F(ColumnarDatabaseTest, NextOidSurvivesReopen) {
    const std::string tbl = WriteTbl("oids", IntLines(10));
    {
        Database db(db_file_);
        db.LoadTable("first", TwoInts(), tbl, Columnar());
        ASSERT_NE(nullptr, db.GetCatalog()->GetTable("first"));
        EXPECT_EQ(db.GetCatalog()->GetTable("first")->oid, 16384u);
    }
    {
        Database db(db_file_);
        db.LoadTable("second", TwoInts(), tbl, Columnar());
        ASSERT_NE(nullptr, db.GetCatalog()->GetTable("second"));
        EXPECT_EQ(db.GetCatalog()->GetTable("second")->oid, 16385u);
    }
    Database db(db_file_);
    auto* first = db.GetCatalog()->GetTable("first");
    auto* second = db.GetCatalog()->GetTable("second");
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(first->oid, 16384u);
    EXPECT_EQ(second->oid, 16385u);
}

TEST_F(ColumnarDatabaseTest, UpdateTableStatsKeepsColumnarStats) {
    const std::string tbl = WriteTbl("stats", "1|10.50|apple\n2|3.25|pear\n2|99.99|plum\n");
    Database db(db_file_);
    db.LoadTable("fruit", ThreeColumns(), tbl, Columnar());
    auto* info = db.GetCatalog()->GetTable("fruit");
    ASSERT_NE(info, nullptr);
    const TableStats before = info->stats;
    ASSERT_EQ(before.row_count, 3u);
    ASSERT_FALSE(before.min_max.empty());

    db.GetCatalog()->UpdateTableStats("fruit");
    ExpectSameStats(info->stats, before);
}

TEST_F(ColumnarDatabaseTest, NewDatabaseFileHasHeader) {
    { Database db(db_file_); }
    EXPECT_EQ(FileBytes(), 2u * PAGE_SIZE);
    {
        Database db(db_file_);
        EXPECT_EQ(db.GetDiskManager()->GetNumPages(), 2u);
    }
    EXPECT_EQ(FileBytes(), 2u * PAGE_SIZE);
}

TEST_F(ColumnarDatabaseTest, LegacyFileRefusedByDatabase) {
    WriteOldHeapFile(db_file_);
    ASSERT_EQ(FileBytes(), PAGE_SIZE);
    const uint64_t before = FileBytes();
    EXPECT_EQ(ErrorOf([&] { Database db(db_file_); }),
              db_file_ + ": not a ShilmanDB file, or an older format; reload it");
    EXPECT_EQ(FileBytes(), before);
}

TEST_F(ColumnarDatabaseTest, NameCollisions) {
    const std::string tbl = WriteTbl("small", IntLines(10));
    Database db(db_file_);

    db.LoadTable("c", TwoInts(), tbl, Columnar());
    EXPECT_EQ(db.GetCatalog()->CreateTable("c", TwoInts()), nullptr);
    // The same columns again replace the table
    EXPECT_EQ(ErrorOf([&] { db.LoadTable("c", TwoInts(), tbl, Columnar()); }), "");
    ASSERT_NE(nullptr, db.GetCatalog()->GetTable("c"));
    EXPECT_EQ(db.GetCatalog()->GetTable("c")->storage, StorageKind::COLUMNAR);
    EXPECT_EQ(db.GetCatalog()->GetTable("c")->oid, 16384u);
}

TEST_F(ColumnarDatabaseTest, LoadOverATableWithNoStorageIsRefused) {
    const std::string tbl = WriteTbl("nostorage", IntLines(10));
    {
        Database db(db_file_);
        auto* info = db.GetCatalog()->CreateTable("n", TwoInts());
        ASSERT_NE(info, nullptr);
        const page_id_t pages = db.GetDiskManager()->GetNumPages();
        const std::string want = "table n already exists as a table with no storage";
        EXPECT_EQ(ErrorOf([&] { db.LoadTable("n", TwoInts(), tbl, Columnar()); }), want);
        // Refused before the schema is compared, too.
        EXPECT_EQ(ErrorOf([&] { db.LoadTable("n", ThreeColumns(), tbl, Columnar()); }), want);
        EXPECT_EQ(db.GetCatalog()->GetTable("n"), info);
        EXPECT_EQ(info->columnar, nullptr);
        EXPECT_EQ(info->oid, 0u);
        EXPECT_EQ(info->schema.GetColumnCount(), 2u);
        EXPECT_EQ(db.GetDiskManager()->GetNumPages(), pages);
    }
    Database db(db_file_);
    EXPECT_EQ(db.GetCatalog()->GetTable("n"), nullptr);
    EXPECT_EQ(db.GetDiskManager()->GetNumPages(), 2u);
}

TEST_F(ColumnarDatabaseTest, CatalogWithoutFileRefusesColumnar) {
    const std::string tbl = WriteTbl("nofile", IntLines(10));
    DiskManager disk(db_file_);
    BufferPoolManager bpm(8, &disk, std::make_unique<LRUEvictionPolicy>(8));
    Catalog catalog(&bpm);
    EXPECT_EQ(ErrorOf([&] { (void)catalog.LoadColumnarTable("c", TwoInts(), tbl, BulkLoadOptions{}); }),
              "columnar tables need a database file");
    EXPECT_EQ(catalog.GetTable("c"), nullptr);
}

TEST_F(ColumnarDatabaseTest, EmptyFile) {
    const std::string tbl = WriteTbl("empty", "");
    {
        Database db(db_file_);
        db.LoadTable("e", TwoInts(), tbl, Columnar());
        auto* info = db.GetCatalog()->GetTable("e");
        ASSERT_NE(info, nullptr);
        EXPECT_EQ(info->stats.row_count, 0u);
        EXPECT_EQ(info->columnar->RowGroupCount(), 0u);
    }
    Database db(db_file_);
    auto* info = db.GetCatalog()->GetTable("e");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->stats.row_count, 0u);
    EXPECT_EQ(info->columnar->RowGroupCount(), 0u);
    EXPECT_EQ(info->schema.GetColumnCount(), 2u);
}

TEST_F(ColumnarDatabaseTest, FailedLoadThenGoodLoad) {
    const std::string bad = WriteTbl("bad", IntLines(100000, 70000, "abc|5"));
    const std::string good = WriteTbl("good", IntLines(100000));
    {
        Database db(db_file_);
        const std::string msg = ErrorOf([&] { db.LoadTable("broken", TwoInts(), bad, Columnar()); });
        EXPECT_EQ(msg.rfind("broken: line 70000, column a: ", 0), 0u) << msg;
        EXPECT_EQ(db.GetCatalog()->GetTable("broken"), nullptr);

        db.LoadTable("fine", TwoInts(), good, Columnar());
        auto* info = db.GetCatalog()->GetTable("fine");
        ASSERT_NE(info, nullptr);
        EXPECT_EQ(info->stats.row_count, 100000u);
        EXPECT_EQ(info->oid, 16384u);
    }
    Database db(db_file_);
    EXPECT_EQ(db.GetCatalog()->GetTable("broken"), nullptr);
    auto* info = db.GetCatalog()->GetTable("fine");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->stats.row_count, 100000u);
    EXPECT_EQ(info->columnar->RowGroupCount(), 2u);
}

TEST_F(ColumnarDatabaseTest, NumericNegativeZeroIsPlusZero) {
    // NUMERIC keeps an exact scaled integer, which has one zero, so "-0.00" reads back
    // as +0.0. DOUBLE keeps -0.0.
    const std::string tbl = WriteTbl("negzero", "1|-0.00|-0.00|\n");
    const Schema schema({Column("k", ColumnType::Integer()), Column("m", ColumnType::Numeric(15, 2)),
                         Column("d", ColumnType::Double())});
    Database columnar(db_file_);
    columnar.LoadTable("t", schema, tbl, Columnar());

    const QueryResult p = columnar.ExecuteSQL("SELECT m, d FROM t", ExecutionMode::PARALLEL);
    ASSERT_EQ(p.tuples.size(), 1u);
    const Value parallel_m = p.tuples[0].GetValue(p.schema, 0);
    ASSERT_EQ(parallel_m.type_, TypeId::DECIMAL);
    EXPECT_EQ(parallel_m.decimal_, 0.0);
    EXPECT_FALSE(std::signbit(parallel_m.decimal_)) << "parallel: columnar NUMERIC has one zero";
    const Value parallel_d = p.tuples[0].GetValue(p.schema, 1);
    ASSERT_EQ(parallel_d.type_, TypeId::DECIMAL);
    EXPECT_TRUE(std::signbit(parallel_d.decimal_)) << "parallel: DOUBLE keeps -0.0";
}

// Every row of sql as "a|b|..." text, run in the parallel executor on one thread.
std::vector<std::string> RowsOf(Database& db, const std::string& sql) {
    QueryOptions options;
    options.mode = ExecutionMode::PARALLEL;
    options.threads = 1;
    const QueryResult result = db.ExecuteSQL(sql, options);
    std::vector<std::string> rows;
    for (const Tuple& tuple : result.tuples) {
        std::string row;
        for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) {
            row += (c == 0 ? "" : "|") + tuple.GetValue(result.schema, c).ToString();
        }
        rows.push_back(row);
    }
    return rows;
}

// How a planner with parallel planning off orders the joins of sql.
JoinOrderInfo SerialJoinOrder(Database& db, const std::string& sql) {
    Parser parser(sql);
    auto stmt = parser.Parse();
    Planner planner(db.GetCatalog());
    planner.SetScanCosts(db.GetScanCosts());
    (void)planner.Plan(std::move(*stmt));
    return planner.GetJoinOrderInfo();
}

// Loads and queries that name no storage and no mode.
class DatabaseDefaultsTest : public ColumnarDatabaseTest {};

TEST_F(DatabaseDefaultsTest, OptionsDefaultToColumnarAndParallel) {
    EXPECT_EQ(LoadOptions{}.storage, StorageKind::COLUMNAR);
    EXPECT_EQ(QueryOptions{}.mode, ExecutionMode::PARALLEL);
}

TEST_F(DatabaseDefaultsTest, PlainLoadIsColumnarAndReopens) {
    const std::string tbl = WriteTbl("plain", IntLines(5));
    const std::string commas = WriteTbl("commas", "1,2\n3,4\n");
    {
        Database db(db_file_);
        db.LoadTable("t", TwoInts(), tbl);
        auto* info = db.GetCatalog()->GetTable("t");
        ASSERT_NE(info, nullptr);
        EXPECT_EQ(info->storage, StorageKind::COLUMNAR);
        // The delimiter still reaches the loader
        db.LoadTable("c", TwoInts(), commas, ',');
        ASSERT_NE(db.GetCatalog()->GetTable("c"), nullptr);
        EXPECT_EQ(db.GetCatalog()->GetTable("c")->storage, StorageKind::COLUMNAR);
    }
    Database db(db_file_);
    auto* info = db.GetCatalog()->GetTable("t");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->storage, StorageKind::COLUMNAR);
    EXPECT_EQ(info->stats.row_count, 5u);
    EXPECT_EQ(RowsOf(db, "SELECT a, b FROM t ORDER BY a"), (std::vector<std::string>{"1|2", "2|4", "3|6", "4|8", "5|10"}));
    ASSERT_NE(db.GetCatalog()->GetTable("c"), nullptr);
    EXPECT_EQ(RowsOf(db, "SELECT a, b FROM c ORDER BY a"), (std::vector<std::string>{"1|2", "3|4"}));
}

TEST_F(DatabaseDefaultsTest, PlainQueryRunsParallel) {
    const std::string tbl = WriteTbl("query", IntLines(5));
    Database db(db_file_);
    db.LoadTable("t", TwoInts(), tbl, Columnar());
    ASSERT_EQ(db.LastParallelStats().morsels, 0u);

    const QueryResult result = db.ExecuteSQL("SELECT COUNT(*) FROM t");
    EXPECT_GT(db.LastParallelStats().morsels, 0u);
    EXPECT_EQ(db.LastParallelStats().memory_limit, db.GetDefaultMemoryLimit());
    // A parallel plan types COUNT as BIGINT
    ASSERT_EQ(result.schema.GetColumnCount(), 1u);
    EXPECT_EQ(result.schema.GetColumn(0).type, TypeId::BIGINT);
    ASSERT_EQ(result.tuples.size(), 1u);
    EXPECT_EQ(result.tuples[0].GetValue(result.schema, 0).ToString(), "5");
}

TEST_F(DatabaseDefaultsTest, PlainExplainPlansAsParallel) {
    Database db(db_file_);
    db.LoadTable("l", TwoInts(), WriteTbl("left", IntLines(200)), Columnar());
    const Schema right({Column("c", ColumnType::Integer()), Column("d", ColumnType::Integer())});
    db.LoadTable("r", right, WriteTbl("right", IntLines(50)), Columnar());

    // Parallel planning counts a WHERE equality as a join edge;
    // serial planning prices it as a cross product.
    const std::string sql = "SELECT a, d FROM l, r WHERE a = c";
    QueryOptions parallel;
    parallel.mode = ExecutionMode::PARALLEL;
    const JoinOrderInfo want = db.ExplainJoinOrder(sql, parallel);
    ASSERT_NE(SerialJoinOrder(db, sql).est_step_rows, want.est_step_rows) << "the check can't tell the two plannings apart";

    EXPECT_EQ(db.ExplainJoinOrder(sql).est_step_rows, want.est_step_rows);
}

TEST_F(DatabaseDefaultsTest, PlainLoadTwiceReplacesOrRefuses) {
    const std::string first = WriteTbl("first", IntLines(3));
    const std::string second = WriteTbl("second", "7|70\n8|80\n");
    const std::string other = WriteTbl("other", "1|10.50|apple\n");
    const std::vector<std::string> first_rows{"1|2", "2|4", "3|6"};
    const std::vector<std::string> second_rows{"7|70", "8|80"};
    const std::string sql = "SELECT a, b FROM t ORDER BY a";
    {
        Database db(db_file_);
        db.LoadTable("t", TwoInts(), first);
        // Other columns are refused, and the table is untouched
        EXPECT_EQ(ErrorOf([&] { db.LoadTable("t", ThreeColumns(), other); }), "table t exists with a different schema");
        EXPECT_EQ(RowsOf(db, sql), first_rows);
        // The same columns replace it in place
        db.LoadTable("t", TwoInts(), second);
        EXPECT_EQ(RowsOf(db, sql), second_rows);
        ASSERT_NE(db.GetCatalog()->GetTable("t"), nullptr);
        EXPECT_EQ(db.GetCatalog()->GetTable("t")->oid, 16384u);
    }
    Database db(db_file_);
    ASSERT_NE(db.GetCatalog()->GetTable("t"), nullptr);
    EXPECT_EQ(RowsOf(db, sql), second_rows);
}

}  // namespace
}  // namespace shilmandb
