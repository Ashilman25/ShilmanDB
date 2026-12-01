#include "storage/slotted_page.hpp"

namespace shilmandb {


PageHeader* SlottedPage::GetHeader(char* page_data) {
    return reinterpret_cast<PageHeader*>(page_data);
}

const PageHeader* SlottedPage::GetHeader(const char* page_data) {
    return reinterpret_cast<const PageHeader*>(page_data);
}



void SlottedPage::Init(char* page_data, page_id_t page_id) {
    std::memset(page_data, 0, PAGE_SIZE);
    auto* header = GetHeader(page_data);
    header->page_id = page_id;
    header->num_slots = 0;
    header->free_space_offset = static_cast<uint16_t>(PAGE_HEADER_SIZE);
    header->next_page_id = INVALID_PAGE_ID;
    header->flags = 0;
}

}  // namespace shilmandb
