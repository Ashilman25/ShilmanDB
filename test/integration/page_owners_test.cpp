#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "engine/database.hpp"
#include "storage/columnar/encoding.hpp"
#include "tpch/page_owners.hpp"

namespace shilmandb {

class PageOwnersTest : public ::testing::Test {
protected:
    std::string db_file_;
    std::string csv_file_;
    std::string tbl_file_;

    void SetUp() override {
        const auto tmp = std::filesystem::temp_directory_path();
        const std::string base = "shilmandb_owners_test_" + std::to_string(::getpid());
        db_file_ = (tmp / (base + ".db")).string();
        csv_file_ = (tmp / (base + ".csv")).string();
        tbl_file_ = (tmp / (base + ".tbl")).string();
        std::filesystem::remove(db_file_);
        std::filesystem::remove(csv_file_);
    }

    void TearDown() override {
        std::filesystem::remove(db_file_);
        std::filesystem::remove(csv_file_);
        std::filesystem::remove(tbl_file_);
    }

    // Loads t: 3,000 rows, one with a big value; c repeats five words, so a dictionary.
    // An index on k when asked.
    void Build(Database& db, bool with_index) {
        {
            std::ofstream f(tbl_file_, std::ios::binary);
            for (int32_t i = 0; i < 3000; ++i) {
                f << i << "|" << (i == 7 ? std::string(20000, 'x') : "row-" + std::to_string(i)) << "|kind-" << i % 5 << "\n";
            }
        }
        LoadOptions options;
        options.threads = 2;
        const Schema schema({Column("k", ColumnType::Integer()), Column("v", ColumnType::Text()), Column("c", ColumnType::Text())});
        db.LoadTable("t", schema, tbl_file_, options);
        const ColumnarTable& t = *db.GetCatalog()->GetTable("t")->columnar;
        ASSERT_GT(t.ChunkAt(0, 1).big_page_count, 0u);
        ASSERT_EQ(t.ChunkAt(0, 2).encoding, Encoding::DICTIONARY);
        ASSERT_GT(t.ChunkAt(0, 2).dict_page_count, 0u);
        if (with_index) ASSERT_NE(db.GetCatalog()->CreateIndex("idx_t_k", "t", "k"), nullptr);
    }

    // The page kind a columnar page's header records, read from disk.
    static PageKind KindOf(Database& db, page_id_t id) {
        std::array<char, PAGE_SIZE> page{};
        db.GetDiskManager()->ReadPage(id, page.data());
        return static_cast<PageKind>(page[offsetof(ColumnarPageHeader, kind)]);
    }

    // Every page of every chunk of t is t's.
    static void ExpectChunksOwnedByT(Database& db, const std::vector<tpch::PageOwner>& owners) {
        for (const RowGroupMeta& group : db.GetCatalog()->GetTable("t")->columnar->Meta().row_groups) {
            for (const ChunkMeta& chunk : group.chunks) {
                for (uint32_t i = 0; i < chunk.page_count; ++i) {
                    const auto& o = owners.at(chunk.first_page + i);
                    EXPECT_EQ(o.kind, tpch::OwnedKind::TABLE) << "page " << chunk.first_page + i;
                    EXPECT_EQ(o.object, 0);
                    EXPECT_EQ(o.owner, "t");
                }
            }
        }
    }

    // A table owns exactly its chunks' pages, no more.
    static void ExpectOwnedCountMatchesChunks(Database& db, const std::vector<tpch::PageOwner>& owners, const std::string& table) {
        uint64_t chunk_pages = 0;
        if (const auto* columnar = db.GetCatalog()->GetTable(table)->columnar.get()) {
            for (const RowGroupMeta& group : columnar->Meta().row_groups) {
                for (const ChunkMeta& chunk : group.chunks) chunk_pages += chunk.page_count;
            }
        }
        const auto owned = std::count_if(owners.begin(), owners.end(), [&](const tpch::PageOwner& o) {
            return o.kind == tpch::OwnedKind::TABLE && o.owner == table;
        });
        EXPECT_EQ(static_cast<uint64_t>(owned), chunk_pages) << table;
    }

    // Pages that belong to nobody hold the file header or a catalog.
    static void ExpectOthersAreHeaderOrCatalog(Database& db, const std::vector<tpch::PageOwner>& owners) {
        for (size_t id = 0; id < owners.size(); ++id) {
            if (owners[id].kind != tpch::OwnedKind::OTHER) continue;
            const PageKind kind = KindOf(db, static_cast<page_id_t>(id));
            EXPECT_TRUE(kind == PageKind::SUPERBLOCK || kind == PageKind::CATALOG) << "page " << id;
        }
    }
};

TEST_F(PageOwnersTest, CollectPageOwnersCoversEveryPage) {
    Database db(db_file_);
    Build(db, true);
    const auto owners = tpch::CollectPageOwners(db, {"t"}, {"idx_t_k"});
    EXPECT_EQ(owners.size(), db.GetDiskManager()->GetNumPages());
    EXPECT_EQ(owners[0].kind, tpch::OwnedKind::OTHER);
    EXPECT_EQ(owners[1].kind, tpch::OwnedKind::OTHER);
    ExpectChunksOwnedByT(db, owners);
    ExpectOwnedCountMatchesChunks(db, owners, "t");
    ExpectOthersAreHeaderOrCatalog(db, owners);

    size_t tables = 0, inner = 0, leaves = 0;
    for (const auto& o : owners) {
        if (o.kind == tpch::OwnedKind::TABLE) {
            ++tables;
        } else if (o.kind != tpch::OwnedKind::OTHER) {
            (o.kind == tpch::OwnedKind::INNER ? inner : leaves)++;
            EXPECT_EQ(o.object, 1);
            EXPECT_EQ(o.owner, "idx_t_k");
        }
    }
    EXPECT_GE(tables, 2u);
    EXPECT_GE(inner, 1u);
    EXPECT_GE(leaves, 2u);
}

TEST_F(PageOwnersTest, WritePageOwnersWritesHeaderAndOneLinePerPage) {
    Database db(db_file_);
    Build(db, true);
    const auto owners = tpch::CollectPageOwners(db, {"t"}, {"idx_t_k"});
    tpch::WritePageOwners(owners, csv_file_);

    std::ifstream in(csv_file_);
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) lines.push_back(line);
    ASSERT_EQ(lines.size(), owners.size() + 1);
    EXPECT_EQ(lines[0], "page_id,kind,object,owner");
    for (size_t i = 0; i < owners.size(); ++i) {
        EXPECT_EQ(lines[i + 1].rfind(std::to_string(i) + ",", 0), 0u);
    }
}

TEST_F(PageOwnersTest, TablesOnlyWithoutIndexes) {
    Database db(db_file_);
    Build(db, false);
    // A table with no storage owns no pages.
    ASSERT_NE(db.GetCatalog()->CreateTable("n", Schema({Column("a", TypeId::INTEGER)})), nullptr);
    const auto owners = tpch::CollectPageOwners(db, {"t", "n"}, {});
    EXPECT_EQ(owners.size(), db.GetDiskManager()->GetNumPages());
    ExpectChunksOwnedByT(db, owners);
    ExpectOwnedCountMatchesChunks(db, owners, "t");
    ExpectOwnedCountMatchesChunks(db, owners, "n");
    ExpectOthersAreHeaderOrCatalog(db, owners);
    for (const auto& o : owners) {
        EXPECT_TRUE(o.kind == tpch::OwnedKind::TABLE || o.kind == tpch::OwnedKind::OTHER);
    }
}

}  // namespace shilmandb
