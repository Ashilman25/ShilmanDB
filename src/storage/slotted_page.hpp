#pragma once
#include "common/config.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace shilmandb {

// The first 16 bytes of every B+tree page, stored exactly as laid out here.
// The B+tree writes only page_id and flags and leaves the middle fields zero.
struct PageHeader {
    page_id_t page_id;
    uint16_t num_slots;
    uint16_t free_space_offset;  // zero on B+tree pages; Init sets it to the header size
    page_id_t next_page_id;
    uint32_t flags;              // bit 0: is_leaf - for B-tree
};

static constexpr size_t PAGE_HEADER_SIZE = sizeof(PageHeader);  // 16 bytes

static_assert(sizeof(PageHeader) == 16, "PageHeader must be exactly 16 bytes for on-disk layout");
static_assert(offsetof(PageHeader, num_slots) == 4 && offsetof(PageHeader, next_page_id) == 8 && offsetof(PageHeader, flags) == 12, "PageHeader byte layout");

class SlottedPage {
public:
    static void Init(char* page_data, page_id_t page_id);

    static PageHeader* GetHeader(char* page_data);
    static const PageHeader* GetHeader(const char* page_data);
};

}  // namespace shilmandb
