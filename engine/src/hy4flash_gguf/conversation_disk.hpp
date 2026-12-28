// SSD storage for the GGUF engine's native, pool-aligned RAM image. The
// packed order is the device-region order, including pooled keys, draft KV
// and target hidden rows. Device addresses are never persisted.
#pragma once

#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/hy4flash_gguf/vision.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>

namespace strata::hy4_flash {
using Pictures = std::vector<PictureMark>;

struct GroupImage {
    std::vector<int32_t> ids;
    std::vector<core::ConversationImageKey> pictures;
    std::unique_ptr<unsigned char[]> rows; // native RAM-only allocation
    core::ConversationBuffer blocks;       // opt-in, movable to the session codec
    size_t bytes = 0;
    template<class Copy>
    void visit(size_t start, size_t length, Copy copy) {
        if (rows) copy(rows.get() + start, length, 0);
        else if (!blocks.visit(start, length, [&](uint8_t* p, size_t n, size_t at) {
            copy(p, n, at - start);
            return true;
        })) throw std::logic_error("hy4-gguf: inconsistent group layout");
    }
};

inline int group_boundary(int n, int group, const Pictures& pictures) {
    n -= n % group;
    for (auto it = pictures.rbegin(); it != pictures.rend(); ++it) {
        if (it->end <= n) break;
        if (it->start < n) n = it->start - it->start % group;
    }
    return n;
}

inline std::vector<core::ConversationImageKey> picture_keys(const Pictures& input) {
    std::vector<core::ConversationImageKey> out;
    for (const auto& p : input) out.push_back({p.start, p.hash});
    return out;
}

inline int shared_prefix(const std::vector<int32_t>& ids, const std::vector<core::ConversationImageKey>& saved,
                         const std::vector<int32_t>& prompt, const Pictures& pictures, int limit, bool allow_mixed) {
    if (!allow_mixed && saved.empty() != pictures.empty()) return 0;
    const int end = std::min({int(ids.size()), int(prompt.size()), limit});
    int n = int(std::mismatch(ids.begin(), ids.begin() + end, prompt.begin()).first - ids.begin());
    size_t j = 0;
    for (const auto& p : pictures) {
        if (p.start >= n) break;
        if (j >= saved.size()) return p.start;
        const auto& old = saved[j++];
        if (old.start != p.start || old.hash != p.hash || p.end > n)
            return std::min(p.start, int(old.start));
    }
    return j == saved.size() ? n : std::min(n, int(saved[j].start));
}

class GroupDisk {
    struct Provider : core::ConversationStateProvider {
        static constexpr uint64_t format_id = 0x48344701;
    };
    using Store = core::SnapshotStore<Provider>;
    Store store;
    core::SessionFileIdentity id;
    Store::Request owner{-1, 0, 0};
    std::optional<Store::ReadLease> lease;
    uint64_t serial_read = 0;
    std::array<int64_t, 18> geometry{};
    uint64_t bytes_per_group(bool picture) const { return picture ? geometry[4] : geometry[3]; }
    int group = 1;

public:
    uint64_t min_tokens = 0, ram_floor = 0, disk_floor = 0;
    std::function<bool()> cancelled;
    // Both use the same target regions. Only text can append draft KV and hidden rows.
    bool same_layout() const { return bytes_per_group(false) == bytes_per_group(true); }
    bool admits(size_t size, int tokens) const {
        return size <= store.budget().cap && size_t(tokens) >= min_tokens && !cancelled() &&
            core::conversation_memory_admit(core::available_host_bytes(), size, ram_floor);
    }

    bool open(const std::string& dir, int mib, bool persist, const core::SessionFileIdentity& identity,
              int context, int alignment, size_t text_bytes, size_t picture_bytes) {
        if (dir.empty() || mib <= 0 || alignment <= 0 || context <= 0 || !text_bytes || !picture_bytes ||
            std::max(text_bytes, picture_bytes) > size_t(INT64_MAX) / context) return false;
        group = alignment;
        id = identity;
        geometry = {Provider::format_id, context, group, int64_t(text_bytes), int64_t(picture_bytes)};
        const auto root = core::snapshot_path(dir);
        std::error_code ec;
        if (!strata::core::spill_detail::ensure_directory(root, ec)) return false;
        const auto free = std::filesystem::space(root, ec).available;
        std::string error;
        return !ec && core::spill_start(store, root, free, mib, disk_floor, persist ? &id : nullptr, error);
    }

    void park(GroupImage& image) try {
        if (image.ids.empty() || image.ids.size() < min_tokens || cancelled()) return;
        const size_t n = image.ids.size();
        const auto bytes = bytes_per_group(!image.pictures.empty());
        if (n > size_t(geometry[1]) || n % group || image.blocks.size() != n / group * bytes) return;
        core::SavedConversation file;
        file.geometry = geometry;
        file.layer_hi = 1;
        file.cvec = false;
        file.live.ids = std::move(image.ids);
        file.live.imgs = std::move(image.pictures);
        auto& kv = file.kv.emplace_back();
        kv.cells = int64_t(n);
        kv.k = std::move(image.blocks);
        core::SessionWriteOptions options;
        options.cancelled = cancelled;
        options.min_free_bytes = disk_floor;
        std::string error;
        uint64_t serial = 0;
        if (store.put(file, id, error, &serial, options))
            std::fprintf(stderr, "hy4-gguf: parked tier=ssd serial=%llu tokens=%zu bytes=%zu\n",
                         (unsigned long long)serial, n, kv.k.size());
        else std::fprintf(stderr, "hy4-gguf: SSD skipped: %s\n", error.c_str());
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "hy4-gguf: insufficient RAM for SSD write\n");
    }

    int take(const std::vector<int32_t>& prompt, const Pictures& pictures, int held, GroupImage& image) try {
        lease.reset();
        if (cancelled() || prompt.empty() || !store.size()) return 0;
        auto best = store.best_range([&](const core::SnapshotIndex& e) {
            const int n = shared_prefix(e.live.ids, e.live.imgs, prompt, pictures, int(prompt.size()) - 1, same_layout());
            return std::pair{group_boundary(n, group, pictures), true};
        });
        if (best.tokens <= held) return 0;
        ++owner.sequence;
        ++owner.generation;
        lease.emplace(owner);
        core::SessionReadLimits limits;
        limits.max_tokens = geometry[1];
        limits.geometry = geometry;
        limits.layer_range = std::make_pair(0,1);
        limits.max_checkpoints = 0;
        limits.max_state_bytes = {};
        limits.max_kv_layers = 1;
        limits.max_kv_bytes = {{{size_t(geometry[1] / group) * bytes_per_group(!pictures.empty()),0,0,0,0}}};
        limits.admit = [&](uint64_t bytes, std::string&) {
            return !cancelled() && core::conversation_memory_admit(core::available_host_bytes(), bytes, ram_floor);
        };
        core::SavedConversation file;
        std::string error;
        if (!store.take_serial(best.serial, id, limits, file, error, &*lease)) return 0;
        const size_t n = file.live.ids.size();
        if (file.cvec || file.kv.size() != 1 || file.kv[0].cells != int64_t(n) || n % group ||
            file.kv[0].k.size() != (n / group) * bytes_per_group(!pictures.empty())) {
            lease->discard();
            return 0;
        }
        image.ids = std::move(file.live.ids);
        image.pictures = std::move(file.live.imgs);
        image.blocks = std::move(file.kv[0].k);
        serial_read = best.serial;
        return int(best.tokens);
    } catch (const std::bad_alloc&) {
        lease.reset();
        return 0;
    }

    bool acknowledge(int tokens) {
        const bool done = lease && !cancelled() && lease->commit(owner);
        if (done) std::fprintf(stderr, "hy4-gguf: device restored tier=ssd serial=%llu tokens=%d\n",
                               (unsigned long long)serial_read, tokens);
        lease.reset();
        return done;
    }
};

} // namespace strata::hy4_flash
