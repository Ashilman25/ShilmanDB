#include <gtest/gtest.h>
#include <unistd.h>

#include "engine/database.hpp"
#include "integration/null_oracle.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <string>
#include <vector>

#ifndef NULL_ORACLE_DIR
#error "NULL_ORACLE_DIR must name the oracle directory; test/CMakeLists.txt sets it"
#endif

namespace shilmandb::test {
namespace {

const std::string kOracleDir = NULL_ORACLE_DIR;

// A file's lines without their newlines.
std::vector<std::string> FileLines(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

// The reader and comparator, on the committed oracle and on answer files written here.
class NullOracleReaderTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = std::filesystem::temp_directory_path() / ("shilmandb_null_oracle_" + std::to_string(::getpid()));
        std::filesystem::remove_all(dir_);
        std::filesystem::create_directories(dir_ / "expected");
    }

    void TearDown() override { std::filesystem::remove_all(dir_); }

    // Writes the answer file for case id.
    void WriteAnswer(const std::string& id, const std::string& text) const {
        std::ofstream out(dir_ / "expected" / (id + ".csv"), std::ios::binary | std::ios::trunc);
        out << text;
    }

    [[nodiscard]] std::string Dir() const { return dir_.string(); }

    std::filesystem::path dir_;
};

using Row = std::vector<Value>;

Value Text(const std::string& s) { return Value(s); }

TEST_F(NullOracleReaderTest, ReadsEveryCase) {
    const std::vector<OracleCase> cases = ReadOracleCases(kOracleDir);
    const std::vector<std::string> lines = FileLines(kOracleDir + "/queries.txt");
    ASSERT_EQ(cases.size(), lines.size());
    EXPECT_GE(cases.size(), 500u);

    std::set<std::string> ids;
    size_t answered = 0;
    for (const OracleCase& c : cases) {
        EXPECT_TRUE(ids.insert(c.id).second) << "repeated id " << c.id;
        EXPECT_EQ(c.sql.rfind("SELECT ", 0), 0u) << c.id;
        EXPECT_EQ(c.ordered, c.sql.find(" ORDER BY ") != std::string::npos) << c.id;
        const bool has_answer = std::filesystem::exists(kOracleDir + "/expected/" + c.id + ".csv");
        EXPECT_EQ(has_answer, !c.error) << c.id;
        if (!c.error) ++answered;
    }
    const auto files = std::distance(std::filesystem::directory_iterator(kOracleDir + "/expected"),
                                     std::filesystem::directory_iterator{});
    EXPECT_EQ(static_cast<size_t>(files), answered);
}

TEST_F(NullOracleReaderTest, ComparesNullOnlyToNull) {
    WriteAnswer("t1", "1|\\N\n2|\n3|7\n");
    const OracleCase ordered{"t1", "SELECT a AS o1, b AS o2 FROM t ORDER BY o1, o2", true, false};
    const OracleCase unordered{"t1", "SELECT a AS o1, b AS o2 FROM t", false, false};
    const Value null;

    const std::vector<Row> right = {{Value(1), null}, {Value(2), Text("")}, {Value(3), Text("7")}};
    EXPECT_EQ(CompareOracleRows(ordered, right, Dir()), "");
    EXPECT_EQ(CompareOracleRows(unordered, right, Dir()), "");

    // NULL never equals an empty string, a placeholder or the text \N, either way.
    EXPECT_NE(CompareOracleRows(ordered, {{Value(1), Text("")}, {Value(2), Text("")}, {Value(3), Text("7")}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(ordered, {{Value(1), null}, {Value(2), null}, {Value(3), Text("7")}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(ordered, {{Value(1), Text("\\N")}, {Value(2), Text("")}, {Value(3), Text("7")}}, Dir()), "");

    // Unordered rows compare as a multiset, NULLs included; ordered ones row by row.
    const std::vector<Row> shuffled = {{Value(3), Text("7")}, {Value(1), null}, {Value(2), Text("")}};
    EXPECT_EQ(CompareOracleRows(unordered, shuffled, Dir()), "");
    EXPECT_NE(CompareOracleRows(ordered, shuffled, Dir()), "");
    EXPECT_NE(CompareOracleRows(unordered, {{Value(1), null}, {Value(2), Text("")}}, Dir()), "");

    // Integers and decimals: NULL against 0 is a difference.
    WriteAnswer("t2", "\\N|1.50\n0|\\N\n");
    const OracleCase two{"t2", "SELECT a AS o1, b AS o2 FROM t", false, false};
    EXPECT_EQ(CompareOracleRows(two, {{Value(0), null}, {null, Value(1.5)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(two, {{Value(0), Value(0.0)}, {null, Value(1.5)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(two, {{Value(0), null}, {Value(0), Value(1.5)}}, Dir()), "");

    // A column with only NULLs, and an empty answer.
    WriteAnswer("t3", "\\N\n\\N\n");
    EXPECT_EQ(CompareOracleRows({"t3", "SELECT a AS o1 FROM t", false, false}, {{null}, {null}}, Dir()), "");
    WriteAnswer("t4", "");
    EXPECT_EQ(CompareOracleRows({"t4", "SELECT a AS o1 FROM t", false, false}, {}, Dir()), "");
    EXPECT_NE(CompareOracleRows({"t4", "SELECT a AS o1 FROM t", false, false}, {{null}}, Dir()), "");

    // An error case never compares, and a missing answer file is a difference.
    EXPECT_NE(CompareOracleRows({"t1", "SELECT a FROM t", false, true}, right, Dir()), "");
    EXPECT_NE(CompareOracleRows({"t9", "SELECT a FROM t", false, false}, {}, Dir()).find("t9.csv"), std::string::npos);
}

TEST_F(NullOracleReaderTest, ComparesNumbersByTheRule) {
    // It passes within half a unit of the answer's scale or 1e-12 relative, the larger.
    WriteAnswer("n1", "15.50\n");
    const OracleCase n1{"n1", "SELECT a AS o1 FROM t", false, false};
    EXPECT_EQ(CompareOracleRows(n1, {{Value(15.504)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n1, {{Value(15.506)}}, Dir()), "");

    WriteAnswer("n2", "35.0000000000000000\n");
    const OracleCase n2{"n2", "SELECT a AS o1 FROM t", false, false};
    EXPECT_EQ(CompareOracleRows(n2, {{Value(35.0 + 1e-12)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n2, {{Value(35.0 + 1e-10)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n2, {{Value(35.0000001)}}, Dir()), "");

    // An integer answer below 2^53 compares exactly.
    WriteAnswer("n3", "140\n");
    const OracleCase n3{"n3", "SELECT a AS o1 FROM t", false, false};
    EXPECT_EQ(CompareOracleRows(n3, {{Value(140.0)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n3, {{Value(140.0000001)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n3, {{Value(140.4)}}, Dir()), "");

    // h120's answer: a SUM off by 7 and an AVG off by 0.5 fail,
    // while the AVG's last bits pass.
    WriteAnswer("n5", "9647483777|689105984.07142857\n");
    const OracleCase n5{"n5", "SELECT a AS o1, b AS o2 FROM t", false, false};
    EXPECT_EQ(CompareOracleRows(n5, {{Value(9647483777.0), Value(689105984.07142857)}}, Dir()), "");
    EXPECT_EQ(CompareOracleRows(n5, {{Value(9647483777.0), Value(689105984.0714286)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n5, {{Value(9647483777.0 + 7), Value(689105984.07142857)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n5, {{Value(9647483777.0 + 1), Value(689105984.07142857)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n5, {{Value(9647483777.0), Value(689105984.07142857 + 0.5)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n5, {{Value(9647483777.0), Value(689105984.07142857 + 0.01)}}, Dir()), "");

    // From 2^53 on an integer answer takes the relative rule.
    WriteAnswer("n6", "20000000000000000\n");
    const OracleCase n6{"n6", "SELECT a AS o1 FROM t", false, false};
    EXPECT_EQ(CompareOracleRows(n6, {{Value(2e16 + 4)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n6, {{Value(2e16 * (1 + 1e-11))}}, Dir()), "");

    // Integer results compare exactly, whatever their width.
    WriteAnswer("n4", "5\n-3000000000\n");
    const OracleCase n4{"n4", "SELECT a AS o1 FROM t ORDER BY o1 DESC", true, false};
    EXPECT_EQ(CompareOracleRows(n4, {{Value(int64_t{5})}, {Value(int64_t{-3000000000})}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n4, {{Value(6)}, {Value(int64_t{-3000000000})}}, Dir()), "");

    // An infinity agrees with itself alone, a NaN with any NaN, and unordered rows holding them still pair up.
    const double nan = std::nan("");
    const double inf = std::numeric_limits<double>::infinity();
    WriteAnswer("n7", "nan\ninf\n-inf\n1.5000000000000000\n");
    const OracleCase n7{"n7", "SELECT a AS o1 FROM t", false, false};
    EXPECT_EQ(CompareOracleRows(n7, {{Value(1.5)}, {Value(-nan)}, {Value(inf)}, {Value(-inf)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n7, {{Value(1.5)}, {Value(nan)}, {Value(nan)}, {Value(-inf)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n7, {{Value(1.5)}, {Value(nan)}, {Value(1e308)}, {Value(-inf)}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(n7, {{Value(nan)}, {Value(nan)}, {Value(inf)}, {Value(-inf)}}, Dir()), "");

    // Dates and text exactly.
    WriteAnswer("d1", "2024-02-29|a b\n");
    const OracleCase d1{"d1", "SELECT a AS o1, b AS o2 FROM t", false, false};
    const Value leap = Value::FromString(TypeId::DATE, "2024-02-29");
    EXPECT_EQ(CompareOracleRows(d1, {{leap, Text("a b")}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(d1, {{Value::FromString(TypeId::DATE, "2024-03-01"), Text("a b")}}, Dir()), "");
    EXPECT_NE(CompareOracleRows(d1, {{leap, Text("a  b")}}, Dir()), "");
}

TEST_F(NullOracleReaderTest, LoadsEveryTable) {
    const std::string file = (dir_ / "oracle.db").string();
    {
        Database db(file, 256);
        LoadOracleTables(db, kOracleDir);
        const std::vector<OracleTable> tables = ReadOracleSchemas(kOracleDir);
        ASSERT_EQ(tables.size(), 5u);
        for (const OracleTable& t : tables) {
            const TableInfo* info = db.GetCatalog()->GetTable(t.name);
            ASSERT_TRUE(info != nullptr && info->columnar != nullptr) << t.name;

            // The .tbl file's rows and the NULLs in each column.
            const std::vector<std::string> lines = FileLines(kOracleDir + "/" + t.name + ".tbl");
            std::vector<uint64_t> nulls(t.columns.size(), 0);
            for (const std::string& line : lines) {
                const std::vector<std::string> fields = SplitOracleFields(line.substr(0, line.size() - 1));
                ASSERT_EQ(fields.size(), t.columns.size()) << t.name;
                for (size_t c = 0; c < fields.size(); ++c) nulls[c] += fields[c] == kOracleNull ? 1 : 0;
            }

            const ColumnarTableMeta& meta = info->columnar->Meta();
            EXPECT_EQ(meta.row_count, lines.size()) << t.name;
            ASSERT_EQ(info->schema.GetColumnCount(), t.columns.size()) << t.name;
            for (uint32_t c = 0; c < t.columns.size(); ++c) {
                EXPECT_EQ(info->schema.GetColumn(c).name, t.columns[c].name);
                EXPECT_EQ(info->schema.GetColumn(c).nullable, t.columns[c].nullable) << t.columns[c].name;
                EXPECT_EQ(info->schema.GetColumn(c).storage_type, t.columns[c].storage_type) << t.columns[c].name;
                uint64_t stored = 0;
                for (const RowGroupMeta& group : meta.row_groups) stored += group.chunks[c].null_count;
                EXPECT_EQ(stored, nulls[c]) << t.columns[c].name;
            }
        }
    }
    std::filesystem::remove(file);
}

}  // namespace
}  // namespace shilmandb::test
