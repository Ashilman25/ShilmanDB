#pragma once
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace shilmandb::parallel {

// Counting-sorts items 0..n-1 by bucket_of, below `buckets`: order gets row_of each,
// bucket b's from offsets[b] up to offsets[b + 1].
template <typename Offset, typename BucketOf, typename RowOf>
void SortIntoBuckets(size_t n, size_t buckets, BucketOf bucket_of, RowOf row_of, std::vector<Offset>& offsets, std::vector<uint32_t>& order) {
    offsets.assign(buckets + 1, 0);
    for (size_t i = 0; i < n; ++i) ++offsets[bucket_of(i) + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<Offset> next(offsets.begin(), offsets.end() - 1);
    order.resize(n);
    for (size_t i = 0; i < n; ++i) order[next[bucket_of(i)]++] = row_of(i);
}

}  // namespace shilmandb::parallel
