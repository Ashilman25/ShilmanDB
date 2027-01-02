#pragma once
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/sorted_runs.hpp"
#include "executor/parallel/temp_file.hpp"
#include "executor/parallel/vector.hpp"
#include "executor/parallel/window_walk.hpp"
#include "storage/columnar/string_arena.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

class MemoryReservation;

// How much a refused piece may hold uncounted. The way out for one that fits nowhere,
// a merge of two runs, holds as much itself, so going there for less gains nothing.
inline constexpr size_t kUncountedBytes = 2 * kRunBlockBytes;

// A block of a piece on disk holds a batch's rows, or this many bytes of them. Far smaller than
// a run's, since a batch may read one for a single row.
inline constexpr size_t kPieceBlockBytes = size_t{64} << 10;

// Per row in this order, the first key that differs from the row before's: the number of keys
// when none does, 0 for the first row. NULL equals only NULL, and doubles come folded.
[[nodiscard]] std::vector<uint32_t> MarksOf(const SortLayout& layout, const std::vector<ColumnBuffer>& keys, const std::vector<uint32_t>& order);

// Counts up to `want` more bytes, a run block at a time until the budget refuses. Returns how many.
[[nodiscard]] size_t GrowUpTo(MemoryReservation& reservation, size_t want);

// Blocks of one file, read when they're asked for. Those used last stay while they fit the room;
// the newest always does.
class BlockCache {
public:
    // reads counts the blocks read, for tests.
    BlockCache(const TempFile& file, std::vector<ValueArray> arrays, std::atomic<size_t>& reads) : file_(file), arrays_(std::move(arrays)), reads_(reads) {}

    // The file's next block: where it starts and what it takes once read.
    void Add(uint64_t offset, size_t bytes) { places_.push_back(Place{offset, bytes, false, {}}); }

    void SetRoom(size_t bytes) { room_ = bytes; }
    [[nodiscard]] size_t Room() const { return room_; }
    [[nodiscard]] size_t Bytes(size_t number) const { return places_[number].bytes; }
    [[nodiscard]] bool Held(size_t number) const { return places_[number].held; }

    // Block `number`'s columns, good until the next call.
    [[nodiscard]] const std::vector<ColumnBuffer>& At(size_t number);

    [[nodiscard]] size_t Blocks() const { return places_.size(); }

    // What the list of blocks takes.
    [[nodiscard]] size_t ListBytes() const { return places_.size() * sizeof(Place); }

private:
    struct Loaded {
        size_t number;
        std::vector<ColumnBuffer> columns;
        StringArena strings;
    };
    
    struct Place {
        uint64_t offset;
        size_t bytes;
        bool held;
        std::list<Loaded>::iterator at;  // while it's held
    };

    const TempFile& file_;
    std::vector<ValueArray> arrays_;
    std::atomic<size_t>& reads_;
    std::vector<Place> places_;
    std::list<Loaded> loaded_;  // the one used last first
    size_t held_{0};            // what they take
    size_t room_{0};
};

// A piece that fits no memory, its rows in order in a file. The marks have blocks of their own,
// so looking for the end of a long partition reads 4 bytes a row.
class DiskPiece final : public SortedPiece {
public:
    // Merges the runs, all at once, into the piece. counted is what the caller's budget holds for their
    // blocks; block_rows caps a block's rows, for tests, unless it's 0.
    DiskPiece(const SortLayout& layout, size_t partition_keys, const std::vector<const Run*>& runs, size_t counted, const SpillPlace& place, size_t block_rows, std::atomic<size_t>& reads);

    // Counts room for a batch that reads from `places` places, `string_reads` of them strings; reservation must
    // outlive this. With none it still holds 256 KiB of rows, a block of marks and 128 KiB of strings.
    void TakeRoom(MemoryReservation& reservation, size_t places, size_t string_reads);

    // How many blocks it was written in, those of marks too.
    [[nodiscard]] size_t Blocks() const { return rows_.Blocks() + marks_.Blocks(); }

    [[nodiscard]] size_t Rows() const override { return firsts_.back(); }
    [[nodiscard]] bool StartsTies(size_t row, size_t order_keys) override;
    [[nodiscard]] bool StopsEarly() const override { return longest_ > 0; }
    [[nodiscard]] uint32_t Stretch(const uint64_t* rows, uint32_t n, bool texts) override;
    [[nodiscard]] uint32_t AtOnce(const uint64_t* rows, uint32_t n) override;

    // Reads each block it needs once, whatever order the rows come in, and copies a row's string once.
    void Gather(size_t column, const uint64_t* rows, uint32_t n, Vector& out, StringArena& strings) override;

private:
    // What a block's strings come to, all together and in its longest row.
    struct Strings {
        size_t all;
        size_t longest;
    };

    // Turns from up to `to`, whose rows are all in one block.
    struct Turns {
        size_t block;
        uint32_t from;
        uint32_t to;
    };

    // Writes a block of kept columns, or the marks waiting for one.
    void WriteRows(const SortLayout& layout, const std::vector<ColumnBuffer>& block, size_t rows);
    void WriteMarks(std::vector<uint32_t>& waiting, size_t rows);

    // Which block of rows holds the row.
    [[nodiscard]] size_t BlockOf(uint64_t row);

    // Puts 0..n-1 into turn_ in the order of their rows, those of the same row as they come.
    void Order(const uint64_t* rows, uint32_t n);

    // Orders the rows, then calls fn(block, from, to) for the turns that fall in each block, once each.
    // Those in memory go first, before another block takes their room.
    template <typename Fn>
    void EachBlock(const uint64_t* rows, uint32_t n, Fn fn);

    std::unique_ptr<TempFile> file_;
    size_t partition_keys_;
    std::vector<ValueArray> kept_;       // the kept columns' arrays
    std::vector<uint64_t> firsts_{0};    // each block's first row, then the piece's end
    std::vector<Strings> strings_;       // per block
    size_t longest_{0};                  // the most string bytes in any row
    size_t biggest_{0};                  // the most a block takes
    size_t block_{0};                    // the block BlockOf found last
    size_t mark_rows_;                   // rows in a block of marks
    MemoryReservation* reservation_{nullptr};  // set by TakeRoom
    bool scattered_{false};                    // rows were asked for out of order
    BlockCache rows_;
    BlockCache marks_;
    const char* mark_{nullptr};          // the marks being read,
    uint64_t first_marked_{0};           // the row of the first of them,
    size_t marked_{0};                   // and how many
    size_t read_bytes_{std::numeric_limits<size_t>::max()};  // string bytes one read may bring, past its first row
    std::vector<uint32_t> turn_;         // the order rows are read in,
    std::vector<Turns> later_;           // and those whose block isn't in memory
    std::vector<uint8_t> first_;         // AtOnce's: 1 for the first of the turns that ask for the same row,
    std::vector<size_t> lengths_;        // and each one's string bytes
};

}  // namespace shilmandb::parallel
