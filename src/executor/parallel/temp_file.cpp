#include "executor/parallel/temp_file.hpp"
#include "common/exception.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "storage/columnar/crc32c.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <utility>

namespace shilmandb::parallel {

namespace {

// Set only by tests: every write fails with this errno while it's not 0.
std::atomic<int> test_write_errno{0};

// Set only by tests, while no other thread opens a temp file.
std::function<void(const std::string&)> test_open_hook;

// Every pwrite any temp file makes, counted for tests.
std::atomic<uint64_t> write_calls{0};

// Makes each file name in this process unique.
std::atomic<uint64_t> next_file_id{0};

// The most one pwrite or pread asks for; macOS refuses calls past INT_MAX bytes.
constexpr size_t kMaxIoBytes = size_t{1} << 30;

// How many string lengths are encoded at a time.
constexpr size_t kLengthChunk = 1024;

// How many values a gathered write collects on the stack before putting them.
constexpr size_t kGatherChunk = 512;

// The error for any failure to make, open or write a temp file.
[[noreturn]] void ThrowNoSpace(const std::string& dir, int error_number) {
    throw DatabaseException("out of temp space in " + dir + " while spilling: " + std::strerror(error_number));
}

// The error for a block that fails its checks.
[[noreturn]] void ThrowDamaged(const std::string& what) {
    throw DatabaseException("damaged temp file: " + what);
}

// Makes one directory; fine if it's already one, even one another worker just made.
// True only when this call made it.
bool MakeOneDirectory(const std::string& path, const std::string& dir) {
    struct stat st {};
    if (::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return false;
    if (::mkdir(path.c_str(), 0700) == 0) return true;
    const int error_number = errno;
    
    if (error_number != EEXIST) ThrowNoSpace(dir, error_number);
    if (::stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) ThrowNoSpace(dir, ENOTDIR);
    return false;
}

// Makes dir and any missing parents, noting in counters each one it made.
void MakeDirectory(const std::string& dir, SpillCounters* counters) {
    const auto make = [&dir, counters](const std::string& path) {
        if (!MakeOneDirectory(path, dir) || counters == nullptr) return;
        const std::lock_guard<std::mutex> lock(counters->dirs_mutex);
        counters->made_dirs.push_back(path);
    };

    for (size_t slash = dir.find('/', 1); slash != std::string::npos; slash = dir.find('/', slash + 1)) {
        make(dir.substr(0, slash));
    }
    make(dir);
}

// Adds the time it's alive to the counters' nanos, if there are counters.
class SpillTimer {
public:
    explicit SpillTimer(SpillCounters* counters) : counters_(counters) {
        if (counters_ != nullptr) start_ = std::chrono::steady_clock::now();
    }
    ~SpillTimer() {
        if (counters_ == nullptr) return;
        const auto spent = std::chrono::steady_clock::now() - start_;
        counters_->nanos.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(spent).count(), std::memory_order_relaxed);
    }
    SpillTimer(const SpillTimer&) = delete;
    SpillTimer& operator=(const SpillTimer&) = delete;

private:
    SpillCounters* counters_;
    std::chrono::steady_clock::time_point start_{};
};

// The CRC of a header's fields after its CRC; the payload chains on from it.
uint32_t HeaderCrc(const TempBlockHeader& header) {
    return Crc32c(reinterpret_cast<const char*>(&header) + sizeof(header.crc), sizeof(header) - sizeof(header.crc));
}

// Bytes per value in a fixed-width array.
size_t WidthOf(ValueArray a) {
    switch (a) {
        case ValueArray::I128: return sizeof(__int128);
        case ValueArray::I64: return sizeof(int64_t);
        case ValueArray::F64: return sizeof(double);
        case ValueArray::STR: break;
    }
    return 0;
}

// A row's payload bytes: each fixed value's width, each string's length and bytes.
uint64_t RowPayloadBytes(const std::vector<const ColumnBuffer*>& columns, const std::vector<ValueArray>& arrays, uint32_t row) {
    uint64_t bytes = 0;
    for (size_t c = 0; c < columns.size(); ++c) {
        const ColumnBuffer& col = *columns[c];
        switch (arrays[c]) {
            case ValueArray::I64: assert(row < col.i64.size() && "temp block row past the column"); break;
            case ValueArray::I128: assert(row < col.i128.size() && "temp block row past the column"); break;
            case ValueArray::F64: assert(row < col.f64.size() && "temp block row past the column"); break;
            case ValueArray::STR:
                assert(row < col.str.size() && "temp block row past the column");
                bytes += sizeof(uint32_t) + col.str[row].size;
                continue;
        }
        bytes += WidthOf(arrays[c]);
    }
    return bytes;
}

// Hands put each row's value_of(row), a stack chunk at a time.
template <typename T, typename ValueOf, typename PutBytes>
void PutGathered(const uint32_t* rows, size_t n, ValueOf value_of, PutBytes put) {
    T chunk[kGatherChunk];
    size_t k = 0;
    for (size_t i = 0; i < n; ++i) {
        chunk[k++] = value_of(rows[i]);
        if (k == kGatherChunk) {
            put(chunk, sizeof(chunk));
            k = 0;
        }
    }
    if (k > 0) put(chunk, k * sizeof(T));
}

// Appends rows values of type T, copied from bytes, to v.
template <typename T>
void AppendRaw(std::vector<T>& v, const char* bytes, uint64_t rows) {
    if (rows == 0) return;
    const size_t old = v.size();
    v.resize(old + rows);
    std::memcpy(v.data() + old, bytes, rows * sizeof(T));
}

}  // namespace

// Closing also frees the unlinked file's space.
TempFile::Descriptor::~Descriptor() {
    if (fd_ >= 0) ::close(fd_);
}

// Closes what it held, then takes other's descriptor.
TempFile::Descriptor& TempFile::Descriptor::operator=(Descriptor&& other) noexcept {
    if (this != &other) {
        if (fd_ >= 0) ::close(fd_);
        fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
}

// Opens a new file only this process can name, then unlinks it before any write.
// If that fails, unlink is tried once more so no named file is left.
TempFile::TempFile(const std::string& dir, SpillCounters* counters) : dir_(dir), counters_(counters) {
    MakeDirectory(dir_, counters_);
    std::string path;
    int fd = -1;
    for (int attempt = 0; fd < 0; ++attempt) {
        path = dir_ + "/shilmandb_spill_" + std::to_string(::getpid()) + "_" + std::to_string(next_file_id.fetch_add(1)) + ".tmp";
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0) break;
        const int error_number = errno;
        const bool retry = error_number == EINTR || (error_number == EEXIST && attempt < 100);
        if (!retry) ThrowNoSpace(dir_, error_number);
    }
    fd_ = Descriptor(fd);
    try {
        if (test_open_hook) test_open_hook(path);
        if (::unlink(path.c_str()) != 0) {
            const int error_number = errno;
            ThrowNoSpace(dir_, error_number);
        }
    } catch (...) {
        (void)::unlink(path.c_str());
        throw;
    }
    if (counters_ != nullptr) counters_->files.fetch_add(1, std::memory_order_relaxed);
}

// Sizes the payload first, since the header carries it, then streams each column.
uint64_t TempFile::WriteBlock(const std::vector<const ColumnBuffer*>& columns, const std::vector<ValueArray>& arrays, size_t first, size_t n) {
    if (columns.size() != arrays.size()) throw DatabaseException("a temp block needs one array kind per column");
    uint64_t payload = 0;
    for (size_t c = 0; c < columns.size(); ++c) {
        if (arrays[c] != ValueArray::STR) {
            payload += WidthOf(arrays[c]) * n;
            continue;
        }
        assert(first + n <= columns[c]->str.size() && "temp block rows past the column");
        payload += sizeof(uint32_t) * n;
        for (size_t r = first; r < first + n; ++r) payload += columns[c]->str[r].size;
    }

    const uint64_t start = Bytes();
    BeginBlock(static_cast<uint32_t>(columns.size()), n, payload);
    for (size_t c = 0; c < columns.size(); ++c) {
        const ColumnBuffer& col = *columns[c];
        switch (arrays[c]) {
            case ValueArray::I64:
                assert(first + n <= col.i64.size() && "temp block rows past the column");
                Put(col.i64.data() + first, n * sizeof(int64_t));
                break;
            case ValueArray::I128:
                assert(first + n <= col.i128.size() && "temp block rows past the column");
                Put(col.i128.data() + first, n * sizeof(__int128));
                break;
            case ValueArray::F64:
                assert(first + n <= col.f64.size() && "temp block rows past the column");
                Put(col.f64.data() + first, n * sizeof(double));
                break;
            case ValueArray::STR: {
                uint32_t lengths[kLengthChunk];
                for (size_t r = first; r < first + n; r += kLengthChunk) {
                    const size_t k = std::min(kLengthChunk, first + n - r);
                    for (size_t i = 0; i < k; ++i) lengths[i] = col.str[r + i].size;
                    Put(lengths, k * sizeof(uint32_t));
                }
                for (size_t r = first; r < first + n; ++r) Put(col.str[r].data, col.str[r].size);
                break;
            }
        }
    }
    EndBlock();
    return start;
}

// The CRC is computed first, so a block may span writes without a patch.
// The pieces are already in payload order, so they go out as they are.
uint64_t TempFile::WriteEncodedBlock(uint32_t columns, uint64_t rows, const std::vector<std::vector<char>>& pieces) {
    assert(!in_block_ && "a temp block is already open");
    uint64_t payload = 0;
    for (const auto& piece : pieces) payload += piece.size();
    TempBlockHeader header{0, columns, rows, payload};
    uint32_t crc = HeaderCrc(header);
    for (const auto& piece : pieces) crc = Crc32c(piece.data(), piece.size(), crc);
    header.crc = crc;

    const uint64_t start = Bytes();
    AppendFull(&header, sizeof(header));
    for (const auto& piece : pieces) AppendFull(piece.data(), piece.size());
    if (counters_ != nullptr) counters_->bytes_written.fetch_add(Bytes() - start, std::memory_order_relaxed);
    return start;
}

// Copies bytes into the buffer, writing it out each time it's full.
void TempFile::AppendFull(const void* data, size_t n) {
    if (buffer_.capacity() < kWriteBufferBytes) buffer_.reserve(kWriteBufferBytes);
    const char* p = static_cast<const char*>(data);
    while (n > 0) {
        const size_t take = std::min(n, kWriteBufferBytes - buffer_.size());
        buffer_.insert(buffer_.end(), p, p + take);
        p += take;
        n -= take;
        if (buffer_.size() == kWriteBufferBytes) FlushBuffer();
    }
}

// Keeps every row: none passes the largest size.
uint64_t TempFile::WriteRows(const std::vector<const ColumnBuffer*>& columns, const std::vector<ValueArray>& arrays, const uint32_t* rows, size_t n) {
    return WriteRowsUpTo(columns, arrays, rows, n, std::numeric_limits<uint64_t>::max()).offset;
}

// Sizes each row once, checking it's in its columns, since the header carries the payload.
// Left-out rows are dropped from the list the columns are gathered by.
TempFile::RowsBlock TempFile::WriteRowsUpTo(const std::vector<const ColumnBuffer*>& columns, const std::vector<ValueArray>& arrays, const uint32_t* rows, size_t n,
                                            uint64_t max_row_bytes) {
    if (columns.size() != arrays.size()) throw DatabaseException("a temp block needs one array kind per column");
    uint64_t payload = 0;
    std::vector<uint32_t> kept_rows;  // filled only once a row is left out
    bool all = true;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t bytes = RowPayloadBytes(columns, arrays, rows[i]);
        if (bytes > max_row_bytes) {
            if (all) kept_rows.assign(rows, rows + i);
            all = false;
            continue;
        }
        if (!all) kept_rows.push_back(rows[i]);
        payload += bytes;
    }
    const uint32_t* kept = all ? rows : kept_rows.data();
    const size_t count = all ? n : kept_rows.size();
    const auto put = [this](const void* data, size_t bytes) { Put(data, bytes); };

    const uint64_t start = Bytes();
    BeginBlock(static_cast<uint32_t>(columns.size()), count, payload);
    for (size_t c = 0; c < columns.size(); ++c) {
        const ColumnBuffer& col = *columns[c];
        switch (arrays[c]) {
            case ValueArray::I64: PutGathered<int64_t>(kept, count, [&col](uint32_t r) { return col.i64[r]; }, put); break;
            case ValueArray::I128: PutGathered<__int128>(kept, count, [&col](uint32_t r) { return col.i128[r]; }, put); break;
            case ValueArray::F64: PutGathered<double>(kept, count, [&col](uint32_t r) { return col.f64[r]; }, put); break;
            case ValueArray::STR:
                PutGathered<uint32_t>(kept, count, [&col](uint32_t r) { return col.str[r].size; }, put);
                for (size_t i = 0; i < count; ++i) Put(col.str[kept[i]].data, col.str[kept[i]].size);
                break;
        }
    }
    EndBlock();
    return RowsBlock{start, count};
}

// The header goes out with a zero CRC; EndBlock fills it in.
// A block that fits the buffer starts in it whole,
// so its CRC is never written alone.
void TempFile::BeginBlock(uint32_t columns, uint64_t rows, uint64_t payload_bytes) {
    assert(!in_block_ && "a temp block is already open");
    TempBlockHeader header{0, columns, rows, payload_bytes};
    block_start_ = Bytes();
    block_left_ = payload_bytes;
    block_crc_ = HeaderCrc(header);
    in_block_ = true;

    const uint64_t block_bytes = sizeof(header) + payload_bytes;
    const uint64_t first_piece = block_bytes <= kWriteBufferBytes ? block_bytes : sizeof(header);
    if (buffer_.size() + first_piece > kWriteBufferBytes) FlushBuffer();
    if (buffer_.capacity() < kWriteBufferBytes) buffer_.reserve(kWriteBufferBytes);
    const char* p = reinterpret_cast<const char*>(&header);
    buffer_.insert(buffer_.end(), p, p + sizeof(header));
}

// Adds payload bytes to the checksum and the buffer; bigger pieces go straight out.
void TempFile::Put(const void* data, size_t n) {
    assert(in_block_ && n <= block_left_ && "temp block payload longer than its header says");
    if (n == 0) return;
    block_crc_ = Crc32c(data, n, block_crc_);
    block_left_ -= n;
    if (buffer_.size() + n > kWriteBufferBytes) FlushBuffer();
    if (n <= kWriteBufferBytes) {
        if (buffer_.capacity() < kWriteBufferBytes) buffer_.reserve(kWriteBufferBytes);
        const char* p = static_cast<const char*>(data);
        buffer_.insert(buffer_.end(), p, p + n);
    } else {
        WriteAt(data, n, flushed_);
        flushed_ += n;
    }
}

// Fills in the header's CRC, in the buffer if it's still there, else on disk.
void TempFile::EndBlock() {
    assert(in_block_ && block_left_ == 0 && "temp block payload shorter than its header says");
    in_block_ = false;
    if (block_start_ >= flushed_) {
        std::memcpy(buffer_.data() + (block_start_ - flushed_), &block_crc_, sizeof(block_crc_));
    } else {
        WriteAt(&block_crc_, sizeof(block_crc_), block_start_);
    }
    if (counters_ != nullptr) counters_->bytes_written.fetch_add(Bytes() - block_start_, std::memory_order_relaxed);
}

// Writing may start again later; the buffer comes back when needed.
void TempFile::FinishWriting() {
    assert(!in_block_ && "a temp block is still open");
    FlushBuffer();
    std::vector<char>().swap(buffer_);
}

// Writes the buffer at the end of the file and empties it.
void TempFile::FlushBuffer() {
    if (buffer_.empty()) return;
    WriteAt(buffer_.data(), buffer_.size(), flushed_);
    flushed_ += buffer_.size();
    buffer_.clear();
}

// Writes every byte, past short writes and interrupts; any failure is the out-of-space error.
void TempFile::WriteAt(const void* data, size_t n, uint64_t offset) {
    SpillTimer timer(counters_);
    const char* p = static_cast<const char*>(data);
    while (n > 0) {
        const int fail = test_write_errno.load(std::memory_order_relaxed);
        ssize_t wrote = -1;
        if (fail != 0) {
            errno = fail;
        } else {
            write_calls.fetch_add(1, std::memory_order_relaxed);
            wrote = ::pwrite(fd_.Get(), p, std::min(n, kMaxIoBytes), static_cast<off_t>(offset));
        }
        if (wrote < 0) {
            const int error_number = errno;
            if (error_number == EINTR) continue;
            ThrowNoSpace(dir_, error_number);
        }
        if (wrote == 0) ThrowNoSpace(dir_, ENOSPC);
        p += wrote;
        n -= static_cast<size_t>(wrote);
        offset += static_cast<uint64_t>(wrote);
    }
}

// Reads every byte, past short reads and interrupts; reaching the end is damage.
void TempFile::ReadAt(void* data, size_t n, uint64_t offset) const {
    SpillTimer timer(counters_);
    char* p = static_cast<char*>(data);
    while (n > 0) {
        const ssize_t got = ::pread(fd_.Get(), p, std::min(n, kMaxIoBytes), static_cast<off_t>(offset));
        if (got < 0) {
            const int error_number = errno;
            if (error_number == EINTR) continue;
            ThrowDamaged(std::string("can't read: ") + std::strerror(error_number));
        }
        if (got == 0) ThrowDamaged("short read");
        p += got;
        n -= static_cast<size_t>(got);
        offset += static_cast<uint64_t>(got);
    }
}

// Checks the header against the file before allocating, then the CRC, then the layout.
bool TempFile::ReadBlock(uint64_t* offset, std::vector<ColumnBuffer>& out, const std::vector<ValueArray>& arrays, StringArena& arena) const {
    if (in_block_ || !buffer_.empty()) throw DatabaseException("temp file read before its writes were finished");
    const uint64_t size = flushed_;
    if (*offset == size) return false;
    if (*offset > size || size - *offset < sizeof(TempBlockHeader)) ThrowDamaged("block header past the end");

    TempBlockHeader header{};
    ReadAt(&header, sizeof(header), *offset);
    if (header.payload_bytes > size - *offset - sizeof(header)) ThrowDamaged("block past the end");
    std::vector<char> payload(header.payload_bytes);
    ReadAt(payload.data(), payload.size(), *offset + sizeof(header));

    uint32_t crc = HeaderCrc(header);
    crc = Crc32c(payload.data(), payload.size(), crc);
    if (crc != header.crc) ThrowDamaged("checksum mismatch");
    if (header.columns != arrays.size()) {
        ThrowDamaged("block has " + std::to_string(header.columns) + " columns, expected " + std::to_string(arrays.size()));
    }

    // Walk the layout once before touching out, so a bad block appends nothing.
    const uint64_t rows = header.rows;
    const uint64_t total = header.payload_bytes;
    const char* p = payload.data();
    uint64_t pos = 0;
    
    for (const ValueArray a : arrays) {
        const size_t width = a == ValueArray::STR ? sizeof(uint32_t) : WidthOf(a);
        if (rows > (total - pos) / width) ThrowDamaged("column past the block");
        const char* lengths = p + pos;
        pos += rows * width;
        if (a != ValueArray::STR) continue;
        uint64_t bytes = 0;
        for (uint64_t r = 0; r < rows; ++r) {
            uint32_t len = 0;
            std::memcpy(&len, lengths + r * sizeof(uint32_t), sizeof(len));
            bytes += len;
        }
        if (bytes > total - pos) ThrowDamaged("strings past the block");
        pos += bytes;
    }
    if (pos != total) ThrowDamaged("block has extra bytes");

    out.resize(arrays.size());
    for (size_t c = 0; c < arrays.size(); ++c) {
        ColumnBuffer& col = out[c];
        switch (arrays[c]) {
            case ValueArray::I64: AppendRaw(col.i64, p, rows); break;
            case ValueArray::I128: AppendRaw(col.i128, p, rows); break;
            case ValueArray::F64: AppendRaw(col.f64, p, rows); break;
            case ValueArray::STR: {
                const char* lengths = p;
                const char* bytes = p + rows * sizeof(uint32_t);
                // Doubling, since a caller may append many blocks to one buffer.
                if (col.str.capacity() < col.str.size() + rows) col.str.reserve(std::max<size_t>(col.str.size() + rows, 2 * col.str.capacity()));
                for (uint64_t r = 0; r < rows; ++r) {
                    uint32_t len = 0;
                    std::memcpy(&len, lengths + r * sizeof(uint32_t), sizeof(len));
                    col.str.push_back(arena.Copy(std::string_view(bytes, len)));
                    bytes += len;
                }
                p = bytes;
                continue;
            }
        }
        p += rows * WidthOf(arrays[c]);
    }

    if (counters_ != nullptr) counters_->bytes_read.fetch_add(sizeof(header) + header.payload_bytes, std::memory_order_relaxed);
    *offset += sizeof(header) + header.payload_bytes;
    return true;
}

// Read by every write, from any thread.
void TempFile::FailWritesForTest(int error_number) {
    test_write_errno.store(error_number, std::memory_order_relaxed);
}

// Read from any thread.
uint64_t TempFile::WriteCallsForTest() {
    return write_calls.load(std::memory_order_relaxed);
}

// Set only while no other thread opens a temp file.
void TempFile::SetOpenHookForTest(std::function<void(const std::string& path)> hook) {
    test_open_hook = std::move(hook);
}

// Breakers call this before opening their first spill file.
const std::string& SpillDirectory(const std::string* dir) {
    assert(dir != nullptr && "spilling needs a temp directory");
    if (dir == nullptr) throw DatabaseException("spilling needs a temp directory");
    return *dir;
}

// A child's path is longer than its parent's, so longest first is deepest first.
void RemoveMadeDirectories(SpillCounters& counters) {
    std::vector<std::string> dirs;
    {
        const std::lock_guard<std::mutex> lock(counters.dirs_mutex);
        dirs.swap(counters.made_dirs);
    }
    std::sort(dirs.begin(), dirs.end(), [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
    for (const std::string& dir : dirs) (void)::rmdir(dir.c_str());
}

}  // namespace shilmandb::parallel
