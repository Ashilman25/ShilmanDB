#include <gtest/gtest.h>
#include <string>
#include <unistd.h>
#include "catalog/catalog.hpp"
#include "buffer/buffer_pool_manager.hpp"
#include "buffer/lru_eviction_policy.hpp"
#include "storage/disk_manager.hpp"
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "integration/columnar_rows.hpp"
#include <filesystem>
#include <memory>

namespace shilmandb {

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

class CatalogTest : public ::testing::Test {
protected:
    std::string test_file_;

    void SetUp() override {
        test_file_ = (std::filesystem::temp_directory_path() /
                      ("shilmandb_catalog_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(test_file_);
    }

    void TearDown() override {
        std::filesystem::remove(test_file_);
    }

    struct BPMBundle {
        std::unique_ptr<DiskManager> disk_manager;
        std::unique_ptr<BufferPoolManager> bpm;
    };

    BPMBundle MakeBPM(size_t pool_size = 1000) {
        auto dm = std::make_unique<DiskManager>(test_file_);
        auto eviction = std::make_unique<LRUEvictionPolicy>(pool_size);
        auto bpm = std::make_unique<BufferPoolManager>(
            pool_size, dm.get(), std::move(eviction));
        return {std::move(dm), std::move(bpm)};
    }

    static Schema MakeSimpleSchema() {
        return Schema({
            Column("id", TypeId::INTEGER),
            Column("value", TypeId::INTEGER),
            Column("name", TypeId::VARCHAR)
        });
    }
};

// ---------------------------------------------------------------------------
// Table tests
// ---------------------------------------------------------------------------
TEST_F(CatalogTest, CreateTableAndGetTable) {
    auto bundle = MakeBPM();
    Catalog catalog(bundle.bpm.get());
    auto schema = MakeSimpleSchema();

    auto* info = catalog.CreateTable("test_table", schema);
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->name, "test_table");
    EXPECT_EQ(info->schema.GetColumnCount(), 3u);

    auto* retrieved = catalog.GetTable("test_table");
    EXPECT_EQ(retrieved, info);
}

TEST_F(CatalogTest, CreateTableDuplicateReturnsNullptr) {
    auto bundle = MakeBPM();
    Catalog catalog(bundle.bpm.get());
    auto schema = MakeSimpleSchema();

    auto* first = catalog.CreateTable("t", schema);
    ASSERT_NE(first, nullptr);

    auto* second = catalog.CreateTable("t", schema);
    EXPECT_EQ(second, nullptr);

    // Original is still accessible
    EXPECT_EQ(catalog.GetTable("t"), first);
}

TEST_F(CatalogTest, GetTableNonexistentReturnsNullptr) {
    auto bundle = MakeBPM();
    Catalog catalog(bundle.bpm.get());

    EXPECT_EQ(catalog.GetTable("no_such_table"), nullptr);
}

// ---------------------------------------------------------------------------
// Index tests
// ---------------------------------------------------------------------------
// Index tests on empty tables use columnar ones: an index needs a table with storage.
TEST_F(CatalogTest, CreateIndexOnEmptyTable) {
    Database db(test_file_);
    Catalog& catalog = *db.GetCatalog();
    auto schema = MakeSimpleSchema();

    ASSERT_NE(test::EmptyColumnarTable(db, "t", schema), nullptr);
    auto* idx = catalog.CreateIndex("idx_id", "t", "id");

    ASSERT_NE(idx, nullptr);
    EXPECT_EQ(idx->index_name, "idx_id");
    EXPECT_EQ(idx->table_name, "t");
    EXPECT_EQ(idx->column_name, "id");
    EXPECT_EQ(idx->col_idx, 0u);

    // Empty table — index should have no entries
    auto rids = idx->index->PointLookup(Value(42));
    EXPECT_TRUE(rids.empty());
}

TEST_F(CatalogTest, CreateIndexOnNonexistentTableReturnsNullptr) {
    auto bundle = MakeBPM();
    Catalog catalog(bundle.bpm.get());

    auto* idx = catalog.CreateIndex("idx", "no_table", "col");
    EXPECT_EQ(idx, nullptr);
}

// t was never loaded: the column lookup comes first, so its error wins.
TEST_F(CatalogTest, CreateIndexOnNonexistentColumnThrows) {
    auto bundle = MakeBPM();
    Catalog catalog(bundle.bpm.get());
    auto schema = MakeSimpleSchema();
    (void)catalog.CreateTable("t", schema);

    EXPECT_THROW((void)catalog.CreateIndex("idx", "t", "no_column"), DatabaseException);
    EXPECT_EQ(ErrorOf([&] { (void)catalog.CreateIndex("idx", "t", "no_column"); }), "Column not found: no_column");
}

// The key type is checked next, still before the never-loaded check.
TEST_F(CatalogTest, CreateIndexOnVarcharColumnThrows) {
    auto bundle = MakeBPM();
    Catalog catalog(bundle.bpm.get());
    auto schema = MakeSimpleSchema();  // has "name" column as VARCHAR
    (void)catalog.CreateTable("t", schema);

    EXPECT_THROW((void)catalog.CreateIndex("idx", "t", "name"), DatabaseException);
    EXPECT_EQ(ErrorOf([&] { (void)catalog.CreateIndex("idx", "t", "name"); }),
              "Cannot create index on column 'name': unsupported key type");
}

// A good column on a never-loaded table gets the never-loaded error, last.
TEST_F(CatalogTest, CreateIndexOnNeverLoadedTableThrows) {
    auto bundle = MakeBPM();
    Catalog catalog(bundle.bpm.get());
    (void)catalog.CreateTable("t", MakeSimpleSchema());

    EXPECT_EQ(ErrorOf([&] { (void)catalog.CreateIndex("idx", "t", "id"); }), "table 't' was created but never loaded");
    EXPECT_EQ(catalog.GetIndex("idx"), nullptr);
}

TEST_F(CatalogTest, GetTableIndexesReturnsCorrectSubset) {
    Database db(test_file_);
    Catalog& catalog = *db.GetCatalog();
    auto schema = MakeSimpleSchema();

    ASSERT_NE(test::EmptyColumnarTable(db, "t1", schema), nullptr);
    ASSERT_NE(test::EmptyColumnarTable(db, "t2", schema), nullptr);

    (void)catalog.CreateIndex("idx_t1_id", "t1", "id");
    (void)catalog.CreateIndex("idx_t1_value", "t1", "value");
    (void)catalog.CreateIndex("idx_t2_id", "t2", "id");

    auto t1_indexes = catalog.GetTableIndexes("t1");
    EXPECT_EQ(t1_indexes.size(), 2u);

    auto t2_indexes = catalog.GetTableIndexes("t2");
    EXPECT_EQ(t2_indexes.size(), 1u);
    EXPECT_EQ(t2_indexes[0]->index_name, "idx_t2_id");

    auto no_indexes = catalog.GetTableIndexes("no_table");
    EXPECT_TRUE(no_indexes.empty());
}

TEST_F(CatalogTest, GetIndexAndDuplicateIndexName) {
    Database db(test_file_);
    Catalog& catalog = *db.GetCatalog();
    auto schema = MakeSimpleSchema();
    ASSERT_NE(test::EmptyColumnarTable(db, "t", schema), nullptr);

    auto* idx = catalog.CreateIndex("idx", "t", "id");
    ASSERT_NE(idx, nullptr);

    // GetIndex returns the same pointer
    EXPECT_EQ(catalog.GetIndex("idx"), idx);

    // Duplicate index name returns nullptr
    EXPECT_EQ(catalog.CreateIndex("idx", "t", "value"), nullptr);

    // Nonexistent index returns nullptr
    EXPECT_EQ(catalog.GetIndex("no_idx"), nullptr);
}

TEST_F(CatalogTest, UpdateTableStatsNonexistentTableIsNoop) {
    auto bundle = MakeBPM();
    Catalog catalog(bundle.bpm.get());

    // Should not throw or crash
    catalog.UpdateTableStats("no_table");
}

}  // namespace shilmandb
