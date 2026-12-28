#pragma once
// A picture's input identity and the span of rows the vision tower emitted.
// Storage and the model validate this before reusing any part of a slot.
#include <array>
#include <cstdint>
#include <vector>

namespace strata::ds4 {

struct SlotPicture {
    int64_t start = 0;
    uint64_t len = 0;
    std::array<uint8_t, 32> digest{};
    bool operator==(const SlotPicture& p) const {
        return start == p.start && len == p.len && digest == p.digest;
    }
};

inline bool slot_pictures_valid(const std::vector<SlotPicture>& pictures,
                                const std::vector<int32_t>& ids, int image_token) {
    uint64_t end = 0;
    for (const auto& p : pictures) {
        if (image_token < 0 || p.start < 0 || uint64_t(p.start) < end || uint64_t(p.start) >= ids.size() ||
            !p.len || p.len > ids.size() - uint64_t(p.start) || p.digest == SlotPicture{}.digest) return false;
        end = uint64_t(p.start) + p.len;
        for (uint64_t i = p.start; i < end; ++i) if (ids[i] != image_token) return false;
    }
    return true;
}

} // namespace strata::ds4
