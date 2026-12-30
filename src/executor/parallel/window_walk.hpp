#pragma once
#include "executor/parallel/aggregate_state.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/vector.hpp"
#include "parser/ast.hpp"
#include "storage/columnar/string_arena.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace shilmandb::parallel {

// A window's rows in order, numbered from 0, however they're held: all the walk sees of them.
// Its columns are the kept ones, then the calls' other arguments.
// Each place the walk reads from only moves forward within a partition,
// except a lag's or lead's whose offset changes from row to row.
class SortedPiece {
public:
    virtual ~SortedPiece() = default;

    [[nodiscard]] virtual size_t Rows() const = 0;

    // True when row differs from the one before in a partition key or in one of
    // the first order_keys order keys, and on row 0.
    [[nodiscard]] virtual bool StartsTies(size_t row, size_t order_keys) = 0;

    // True on a partition's first row.
    [[nodiscard]] bool StartsPartition(size_t row) { return StartsTies(row, 0); }

    // out's rows 0..n-1 = the column at rows[0..n). Strings must last as long as the piece
    // and `strings` both do, so a piece that drops rows as it goes copies them there.
    virtual void Gather(size_t column, const uint64_t* rows, uint32_t n, Vector& out, StringArena& strings) = 0;
};

// One window call over the default frame, its arguments columns of the piece.
struct WalkCall {
    WindowFunc func{WindowFunc::ROW_NUMBER};
    Aggregate::Func aggregate{Aggregate::Func::COUNT};  // AGGREGATE only
    std::vector<size_t> args;                           // none for count(*)
    VType value;                                        // the first argument's type, when there is one
    size_t order_keys{0};                               // the leading order keys that make its ties
    bool flags_default{false};                          // lag, lead: a 0 / 1 INTEGER after the value
};

// Works out every call for a sorted piece's rows, a batch at a time and in order.
// What it knows of a partition carries over from batch to batch, so each row is
// looked at a fixed number of times however long its partition or ties are.
class WindowWalk {
public:
    explicit WindowWalk(std::vector<WalkCall> calls);

    // Starts over at the first row of piece, which must stay until the walk is done with it.
    void Start(SortedPiece& piece);

    // Answers the n rows from first on, the next in order: a slot per call from `slot` on, then
    // its flag's. Strings stay valid until the next Fill.
    void Fill(size_t first, uint32_t n, Batch& out, size_t slot);

private:
    // Rows alike in the partition keys and the first `keys` order keys; with none, partitions.
    struct Groups {
        size_t keys{0};
        bool reads_end{false};  // some call needs to know where its row's group ends
        uint64_t start{0};      // the group the walk is in: its first row,
        uint64_t end{0};        // the row after its last (only if reads_end),
        uint64_t number{0};     // and its place in the partition, from 1
        std::vector<uint64_t> starts, ends, numbers;  // the same for each row of the batch
    };

    // A stretch of one column, read forward.
    struct Reader {
        size_t column;
        Vector values;
        StringArena strings;
        uint64_t first{0};  // the row in values[0]
        uint32_t held{0};

        Reader(size_t c, VType type) : column(c), values(type) {}
    };

    // One call and what it knows of the current partition.
    struct Call {
        WalkCall spec;
        size_t groups{0};             // its ties, in groups_
        std::optional<Reader> value;  // an aggregate's argument
        std::optional<Reader> count;  // the number ntile, lag, lead or nth_value is given

        uint64_t buckets{0};  // ntile: how many, 0 until a row gives a number
        uint64_t dealt_from{0};

        StateKind kind{StateKind::COUNT};
        uint64_t added{0};              // the row after the last one added
        int64_t values{0};              // how many added rows weren't NULL
        __int128 exact{0};              // an exact sum
        double real{0.0};               // a double sum
        int64_t best_i64{0};            // MIN / MAX, in its type's own
        __int128 best_i128{0};
        double best_f64{0.0};
        uint64_t best_row{0};           // text: the row that holds it
        StringRef best_text;            // and its bytes, where value holds them,
        std::optional<Reader> best;     // or here once value has moved on
    };

    // Which groups_ entry holds the ties of the first `keys` order keys; adds it if it's new.
    [[nodiscard]] size_t GroupsOf(size_t keys, bool reads_end);

    // Finds each batch row's group, and where it ends if some call asks.
    void Locate(Groups& g, size_t first, uint32_t n);

    // Reads rows [first, first + n) of the reader's column.
    void Load(Reader& r, uint64_t first, uint32_t n);

    [[nodiscard]] static bool Holds(const Reader& r, uint64_t row) { return row >= r.first && row < r.first + r.held; }

    // Where row sits in the reader's values, read on from there when it isn't held.
    [[nodiscard]] uint32_t PlaceOf(Reader& r, uint64_t row);

    void FillRanks(const Call& c, size_t first, uint32_t n, Vector& out);
    void FillNtile(Call& c, size_t first, uint32_t n, Vector& out);
    void FillNeighbor(Call& c, size_t first, uint32_t n, Vector& out, Vector* flag);
    void FillFrameValue(Call& c, size_t first, uint32_t n, Vector& out);
    void FillAggregate(Call& c, size_t first, uint32_t n, Vector& out);

    // Per group of ties: add(place in c.value) for each value that joins the frame,
    // then write(i, m) for the batch's m rows from i on that share it.
    template <typename Add, typename Write>
    void OverTies(Call& c, size_t first, uint32_t n, Add add, Write write);

    // MIN / MAX of plain values, kept in best.
    template <typename T>
    void FillExtreme(Call& c, size_t first, uint32_t n, const T* values, T& best, T* out, Vector& flags);
    void FillTextExtreme(Call& c, size_t first, uint32_t n, Vector& out);

    // Reads the best string's row again, before the reader that has its bytes moves on.
    void KeepBestText(Call& c);

    // Answer i is the column at `row`, or NULL; GatherPicked then reads them all at once.
    void Pick(uint32_t i, uint64_t row) {
        picked_[i] = row;
        missing_[i] = 0;
    }

    // near is a row the walk reads about now, so that reading it costs nothing.
    void PickNull(uint32_t i, uint64_t near) {
        picked_[i] = near;
        missing_[i] = 1;
        any_missing_ = true;
    }

    void GatherPicked(size_t column, uint32_t n, Vector& out);

    std::vector<Groups> groups_;  // the partitions first
    std::vector<Call> calls_;
    SortedPiece* piece_{nullptr};
    StringArena strings_;            // the batch's
    std::vector<uint64_t> rows_;     // a stretch of row numbers to read
    std::vector<uint64_t> picked_;   // per row of the batch
    std::vector<uint8_t> missing_;   // per row of the batch: NULL whatever picked_ says
    bool any_missing_{false};
};

}  // namespace shilmandb::parallel
