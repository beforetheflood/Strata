#pragma once

#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <vector>
#include "strata/hy4flash_gguf/vision.hpp"

namespace strata::hy4_flash {

struct ServeState;
struct GroupImage;
class GroupDisk;

// Host images of committed pool-aligned prefixes. A single serving thread owns
// this store. The device allocations remain in place for captured CUDA graphs.
class ConversationCache {
public:
    ConversationCache(int mib, int slots);
    ~ConversationCache();
    void enable_disk(const ServeState& state, float* hidden, std::function<bool()> cancelled);
    bool disk_enabled() const { return bool(disk_); }
    int resume(const ServeState& state, float* hidden, const std::vector<int32_t>& live,
               const std::vector<int32_t>& prompt, bool keep_turn, const std::vector<PictureMark>& previous,
               const std::vector<PictureMark>& next);
    void clear();

private:
    void event(const char* name, int tokens) const;
    std::list<GroupImage> entries_;
    std::unique_ptr<GroupDisk> disk_;
    size_t budget_, slots_, used_ = 0, evictions_ = 0;
};

} // namespace strata::hy4_flash
