#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::qwen35 {

struct ImgKey {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0; // grid and picture identity
    int32_t delta = 0; // cumulative rotary offset immediately after this picture
    bool operator==(const ImgKey& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
};

inline bool image_boundary(const std::vector<ImgKey>& images, size_t cells) {
    for (const auto& x : images)
        if (x.cell < int64_t(cells) && x.cell + x.n > int64_t(cells)) return false;
    return true;
}

// A picture changed inside the matching IDs. The resident GDN checkpoint
// must precede both versions of that picture, even if one side has raw IDs.
inline size_t image_rewind_limit(const std::vector<ImgKey>& held, const std::vector<ImgKey>& incoming,
                                 size_t common, size_t prompt, const size_t* draft_prefix) {
    const auto diff = std::mismatch(held.begin(), held.end(), incoming.begin(), incoming.end());
    if (diff.first != held.end()) common = std::min(common, size_t(diff.first->cell));
    if (diff.second != incoming.end()) common = std::min(common, size_t(diff.second->cell));
    // As for SSD, the one-row decode graph cannot seed the next MTP row.
    if (draft_prefix) common = std::min({common, *draft_prefix, prompt > 1 ? prompt - 2 : size_t(0)});
    return common;
}

struct SpillOptions {
    std::string directory;
    uint64_t mib = 0, min_tokens = 0, ram_floor_mib = 2560, disk_floor_mib = 4096;
    bool persist = false;
};

// These pointers belong to the engine for the lifetime of the serve loop. KV rows
// are [head][context][row width]; the file only contains the committed columns.
struct SnapshotLayout {
    int context, chunk, heads, dim, format, mtp, ring;
    size_t row_bytes, scale_bytes;
    struct Span { void* data; size_t bytes; };
    struct Attention { void *k, *v, *ks, *vs; };
    struct Slot {
        std::vector<Span> recurrent; // conv, S per GDN layer, then hlast (same order as Sess::Ckpt)
        std::vector<Attention> attention; // MTP layer last when enabled
    };
    std::vector<Slot> slots;
    std::function<void(void*, const void*, size_t)> download, upload;
    std::function<void()> fence;
};

struct HeldSession {
    // The destination metadata is reserved only after a winning disk read.
    std::vector<int32_t>& ids;
    std::vector<ImgKey>& pictures;
    size_t committed; // includes draft KV only through the last contiguous confirmed row
    struct Checkpoint { size_t cells; const void* data; size_t bytes; };
    std::vector<Checkpoint> ring;
};

class SessionDisk {
public:
    virtual ~SessionDisk() = default;
    static std::unique_ptr<SessionDisk> open(SnapshotLayout, const SpillOptions&, const std::string& weights,
                                            const std::string& frontend, const std::string& runtime);
    // The control thread owns this idle slot from entry to return. Pin an incoming
    // snapshot before parking the old contents so the write cannot evict the read.
    // Prefer the best resident prefix on ties. A miss keeps that fallback until
    // the first device write; after that an uncommitted restore requires reset.
    virtual size_t replace(int slot, const HeldSession&, const std::vector<int32_t>& prompt,
                           const std::vector<ImgKey>& images, size_t& resident, bool park_on_miss,
                           const std::function<bool()>& cancelled) = 0;
    virtual void saw_prompt(int64_t cells, double ms) = 0;
};

} // namespace strata::qwen35
