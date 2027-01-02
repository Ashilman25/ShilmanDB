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

    // How many of rows[0..n), at least one, to read strings of at a time: all of them, unless
    // the piece has to copy them and they'd take too much.
    [[nodiscard]] virtual uint32_t AtOnce(const uint64_t* rows, uint32_t n) {
        (void)rows;
        return n;
    }

    // The same for n rows next to each other, of which every column may be read, strings only with texts.
    [[nodiscard]] virtual uint32_t Stretch(const uint64_t* rows, uint32_t n, bool texts) {
        (void)rows;
        (void)texts;
        return n;
    }

    // True when AtOnce may say fewer than it's asked for.
    [[nodiscard]] virtual bool StopsEarly() const { return false; }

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

// What a call has worked out so far of the partition it's in.
struct CallState {
    uint64_t buckets{0};  // ntile: how many, 0 until a row gives a number
    uint64_t dealt_from{0};

    uint64_t added{0};    // an aggregate: the row after the last one added
    int64_t values{0};    // how many added rows weren't NULL
    __int128 exact{0};    // an exact sum
    double real{0.0};     // a double sum
    int64_t best_i64{0};  // MIN / MAX, in its type's own
    __int128 best_i128{0};
    double best_f64{0.0};
    uint64_t best_row{0};  // text: the row that holds it

    bool failed{false};  // a row before this one ends the walk with the call's error
};

// What a walk knows just before one row, so that another can start or stop there.
struct WalkPoint {
    // The last group to start before the row. Its end is the row itself when a new one starts there.
    struct Group {
        uint64_t start{0}, end{0}, number{0};
    };

    uint64_t row{0};
    std::vector<Group> groups;     // per set of tie keys
    // Per call; an aggregate has added up to the end of the row's ties if those started before it.
    std::vector<CallState> calls;
};

// What a range of rows comes to by itself, whatever is ahead of it.
struct RangeSum {
    // Where the groups after the range's first row start.
    struct Group {
        uint64_t next{0};   // the first of them, or the range's end
        uint64_t last{0};   // the last, 0 for none
        uint64_t count{0};  // how many, from the last partition to start there on
    };
    // An aggregate of some of the rows. by_row: only adding them again after those before gives it.
    struct Part : CallState {
        __int128 low{0}, high{0};  // an exact sum's least and greatest on the way, or 0
        bool by_row{false};
    };
    struct Call {
        Part head;          // the ties of the first row, when they started before it
        Part tail;          // the rows after, or from the last partition to start on
        uint64_t split{0};  // tail's first row
    };

    uint64_t first{0}, end{0};
    std::vector<Group> groups;  // per set of tie keys
    std::vector<Call> calls;
};

// Works out every call for a sorted piece's rows, a batch at a time and in order.
// What it knows of a partition carries over from batch to batch, so each row is
// looked at a fixed number of times however long its partition or ties are.
class WindowWalk {
public:
    explicit WindowWalk(std::vector<WalkCall> calls);

    // Starts over at the first row of piece, which must stay until the walk is done with it.
    void Start(SortedPiece& piece);

    // Starts at one of Chain's points, to stop at a later one.
    // Throws when a row before it ends the walk with an error.
    void Start(SortedPiece& piece, const WalkPoint& from, const WalkPoint& to);

    // Answers rows from first on, the next in order: a slot per call from `slot` on, then its flag's.
    // Returns how many: n, or fewer when their strings would take too much. Strings stay valid until the next Fill.
    uint32_t Fill(size_t first, uint32_t n, Batch& out, size_t slot);

    // Reads rows [first, end) for Chain. It never throws a sum's or a bucket count's error.
    [[nodiscard]] RangeSum AddUp(SortedPiece& piece, uint64_t first, uint64_t end);

    // The points between a piece's ranges, its start and its end, from what each range adds up to.
    // Only sums that depend on the order they're added in read rows again.
    [[nodiscard]] std::vector<WalkPoint> Chain(SortedPiece& piece, const std::vector<RangeSum>& ranges);

    // About what the points and sums of so many ranges take.
    [[nodiscard]] static size_t PointBytes(size_t calls, size_t ranges);
    [[nodiscard]] static size_t SumBytes(size_t calls, size_t ranges);

private:
    // Rows alike in the partition keys and the first `keys` order keys; with none, partitions.
    struct Groups {
        size_t keys{0};
        bool reads_end{false};  // some call needs to know where its row's group ends
        uint64_t start{0};      // the group the walk is in: its first row,
        uint64_t end{0};        // the row after its last (only if reads_end),
        uint64_t number{0};     // and its place in the partition, from 1
        uint64_t last_end{0};   // where the group of the walk's last row ends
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
    struct Call : CallState {
        WalkCall spec;
        size_t groups{0};             // its ties, in groups_
        std::optional<Reader> value;  // an aggregate's argument
        std::optional<Reader> count;  // the number ntile, lag, lead or nth_value is given

        StateKind kind{StateKind::COUNT};
        StringRef best_text;            // best_row's bytes, where value holds them,
        std::optional<Reader> best;     // or here once value has moved on
        const CallState* after{nullptr};  // the state past the walk's last row, when its ties go on there
        size_t slot{0};                   // its values' slot, counted from the first call's

        // True for an aggregate whose rows have to be added up.
        [[nodiscard]] bool Adds() const { return value && kind != StateKind::NOT_NUMERIC; }

        // True when each row's answer may be another row's text, however far off. The other calls' texts
        // are the batch's own rows', or one or two for them all.
        [[nodiscard]] bool RoamsText() const { return spec.value.kind == Kind::STRING && (spec.func == WindowFunc::LAG || spec.func == WindowFunc::LEAD || spec.func == WindowFunc::NTH_VALUE); }
    };

    // Which groups_ entry holds the ties of the first `keys` order keys; adds it if it's new.
    [[nodiscard]] size_t GroupsOf(size_t keys, bool reads_end);

    // Forgets the last piece; rows from end on aren't this walk's to read forward.
    void Reset(SortedPiece& piece, uint64_t end);

    // Goes on from a state, or throws the error it ends in.
    void Resume(Call& c, const CallState& state);

    // Finds the groups of the batch's rows, but for those the last batch found and left unanswered.
    // Returns how many rows it knows them for, n or fewer.
    [[nodiscard]] uint32_t LocateAll(size_t first, uint32_t n);

    // Finds each batch row's group, and where it ends if some call asks.
    void Locate(Groups& g, size_t first, uint32_t n);

    // Reads rows [first, first + n) of the reader's column.
    void Load(Reader& r, uint64_t first, uint32_t n);

    [[nodiscard]] static bool Holds(const Reader& r, uint64_t row) { return row >= r.first && row < r.first + r.held; }

    // Where row sits in the reader's values, read on from there when it isn't held.
    [[nodiscard]] uint32_t PlaceOf(Reader& r, uint64_t row);

    // Answers one call; returns how many rows, fewer than n only for texts from anywhere.
    uint32_t Answer(Call& c, size_t first, uint32_t n, Batch& out, size_t slot);

    void FillRanks(const Call& c, size_t first, uint32_t n, Vector& out);
    void FillNtile(Call& c, size_t first, uint32_t n, Vector& out);
    // These two return how many rows they answered, fewer than n only for text.
    uint32_t FillNeighbor(Call& c, size_t first, uint32_t n, Vector& out, Vector* flag);
    uint32_t FillFrameValue(Call& c, size_t first, uint32_t n, Vector& out);
    void FillAggregate(Call& c, size_t first, uint32_t n, Vector& out);

    // Calls add(place in c.value) for each value from the last one added up to row end.
    template <typename Add>
    void AddUntil(Call& c, uint64_t end, Add add);

    // What adds the value at a place of c.value, for the kinds that can't fail.
    template <typename T>
    [[nodiscard]] static auto KeepBest(Call& c, const T* values, T& best);
    [[nodiscard]] static auto KeepBestString(Call& c);

    // The aggregate of rows [from, end) alone.
    [[nodiscard]] RangeSum::Part PartOf(Call& c, uint64_t from, uint64_t end);

    // ntile's count: the first row of [from, end) that has one.
    [[nodiscard]] RangeSum::Part CountIn(Call& c, uint64_t from, uint64_t end);

    // Takes part, which is rows [from, end), into the state of the rows before them.
    void Join(Call& c, CallState& state, const RangeSum::Part& part, uint64_t from, uint64_t end);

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

    // A NULL reads the same row as the answer before it, so that it costs nothing; the first one
    // reads near, a row the walk is at about now.
    void PickNull(uint32_t i, uint64_t near) {
        picked_[i] = i > 0 ? picked_[i - 1] : near;
        missing_[i] = 1;
        any_missing_ = true;
    }

    void GatherPicked(size_t column, uint32_t n, Vector& out);

    // GatherPicked for a call that may stop early; returns how many rows it read.
    uint32_t GatherPickedOf(const Call& c, uint32_t n, Vector& out);

    std::vector<Groups> groups_;  // the partitions first
    std::vector<Call> calls_;
    SortedPiece* piece_{nullptr};
    uint64_t end_{0};                // the row after the walk's last
    uint64_t located_from_{0};       // the rows whose groups groups_ holds
    uint64_t located_{0};
    StringArena strings_;            // the batch's
    std::vector<uint64_t> rows_;     // a stretch of row numbers to read
    std::vector<uint64_t> picked_;   // per row of the batch
    std::vector<uint8_t> missing_;   // per row of the batch: NULL whatever picked_ says
    bool any_missing_{false};
};

}  // namespace shilmandb::parallel
