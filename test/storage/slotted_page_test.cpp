#include <gtest/gtest.h>
#include "storage/slotted_page.hpp"
#include <array>

namespace shilmandb {

// Fresh page buffer for each test
class SlottedPageTest : public ::testing::Test {
protected:
    std::array<char, PAGE_SIZE> page_{};

    void SetUp() override {
        SlottedPage::Init(page_.data(), 42);
    }
};

TEST_F(SlottedPageTest, InitSetsHeader) {
    auto* hdr = SlottedPage::GetHeader(page_.data());
    EXPECT_EQ(hdr->page_id, 42u);
    EXPECT_EQ(hdr->num_slots, 0);
    EXPECT_EQ(hdr->free_space_offset, static_cast<uint16_t>(PAGE_HEADER_SIZE));
    EXPECT_EQ(hdr->next_page_id, INVALID_PAGE_ID);
    EXPECT_EQ(hdr->flags, 0u);
}

}  // namespace shilmandb
