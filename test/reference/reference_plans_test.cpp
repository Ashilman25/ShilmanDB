// The reference plans as the old tuple mode did: its plans for the 8 TPC-H
// queries at SF=0.01, columnar, without and then with the 8 indexes, dump
// exactly as tuple_plans.txt (the old tuple plans, kept beside this test).

#include <gtest/gtest.h>
#include <unistd.h>

#include "catalog/catalog.hpp"
#include "engine/database.hpp"
#include "planner/plan_dump.hpp"
#include "reference/reference.hpp"
#include "tpch/tpch_workload.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef REFERENCE_PLANS_PATH
#error "REFERENCE_PLANS_PATH must name test/reference/tuple_plans.txt"
#endif

namespace shilmandb::reference {
namespace {

constexpr size_t kPoolSize = 4096;

// CTest runs from build-debug/test/, so the data is usually two levels up.
std::string FindDataDir() {
    for (const std::string dir : {"bench/tpch_data/sf0.01/", "../bench/tpch_data/sf0.01/", "../../bench/tpch_data/sf0.01/"}) {
        if (std::filesystem::exists(dir + "lineitem.tbl")) return dir;
    }
    return {};
}

// The whole file as bytes; empty when it can't be read.
std::string ReadFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// The first line where two texts differ, for failure messages.
std::string FirstDifference(const std::string& want, const std::string& got) {
    std::istringstream a(want);
    std::istringstream b(got);
    std::string la;
    std::string lb;
    for (int n = 1;; ++n) {
        const bool more_a = static_cast<bool>(std::getline(a, la));
        const bool more_b = static_cast<bool>(std::getline(b, lb));
        if (!more_a && !more_b) return "no difference";
        if (!more_a || !more_b || la != lb) {
            return "line " + std::to_string(n) + "\n  want: " + (more_a ? la : "<end>") + "\n  got:  " + (more_b ? lb : "<end>");
        }
    }
}

class ReferencePlansTest : public ::testing::Test {
protected:
    std::string file_ = (std::filesystem::temp_directory_path() /
                         ("shilmandb_reference_plans_test_" + std::to_string(::getpid()) + ".db"))
                            .string();

    void TearDown() override { std::filesystem::remove(file_); }
};

}  // namespace

TEST_F(ReferencePlansTest, SameAsTuple) {
    const std::string dir = FindDataDir();
    if (dir.empty()) GTEST_SKIP() << "TPC-H SF=0.01 data not found. Run bench/tpch/generate_tpch_data.sh first.";

    std::filesystem::remove(file_);
    Database db(file_, kPoolSize);
    LoadOptions options;
    options.storage = StorageKind::COLUMNAR;
    tpch::LoadTables(db, dir, options);

    std::string text;
    // Indexes come second: building them changes no table's stats.
    for (const bool indexes : {false, true}) {
        if (indexes) {
            for (const auto& idx : tpch::IndexDescs()) {
                ASSERT_NE(db.GetCatalog()->CreateIndex(idx.index_name, idx.table_name, idx.column_name), nullptr) << idx.index_name;
            }
        }
        for (const auto& q : tpch::Queries()) {
            const std::string header = std::string("=== columnar ") + (indexes ? "indexes " : "no-indexes ") + q.tag + " ===";
            text += header + "\n" + test::DumpPlan(*Plan(db, q.sql).plan) + "\n";
        }
    }

    const std::string want = ReadFile(REFERENCE_PLANS_PATH);
    ASSERT_FALSE(want.empty()) << "can't read " << REFERENCE_PLANS_PATH;
    EXPECT_TRUE(text == want) << FirstDifference(want, text);
}

}  // namespace shilmandb::reference
