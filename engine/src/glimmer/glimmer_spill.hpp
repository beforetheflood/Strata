#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::glimmer {

// Snapshot only the live rows. CUDA owns the allocations, their page tables
// and all synchronization. The file stores no device addresses or page IDs.
class GlimmerSpill {
public:
    enum Kind { Global, Sliding, Draft };
    struct Layer {
        int device, format;
        Kind kind;
        int capacity;
        size_t row_bytes;
    };
    struct Config {
        std::string dir, version;
        std::vector<std::pair<std::string, std::string>> files;
        std::vector<std::string> architectures;
        std::vector<Layer> layers;  // target first in model order, then draft
        int context = 0, swa_window = 0, prefill_chunk = 0;
        std::vector<std::pair<std::string, int64_t>> switches;
    };
    struct View {
        uint8_t *k, *v;
        const int32_t* table = nullptr;  // paged global, one entry per 64 tokens
        int64_t physical_pages = 0;
    };
    struct Transfer {
        int slot;
        // Called only after the whole file and every layer shape validate.
        std::function<bool(int)> prepare;
        std::function<View(size_t)> view;
        // Must finish before returning: the next transfer reuses this block.
        std::function<void(int device, void* dst, const void* src, size_t bytes)> copy;
    };
    struct Resume {
        int tokens = 0, swa_from = 0, draft_from = 0;
    };
    GlimmerSpill();
    ~GlimmerSpill();
    bool open(Config config, std::string& why);
    bool enabled() const { return bool(state_); }
    // Always leave the final prompt token to regenerate logits. For vision
    // these are the engine's expanded IDs, ending in a text span.
    bool save(const std::vector<int32_t>& ids, int64_t swa_from, int64_t draft_from, const Transfer& io);
    // Native pages win ties. Do not touch the destination for a shorter hit.
    Resume restore(const std::vector<int32_t>& ids, const std::function<int(int)>& clamp, const Transfer& io,
                   int native_tokens = 0);
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace strata::glimmer
