#pragma once

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstring>

namespace strata::core::conversation_detail {

// The park runs on the engine thread; the slot and all page tables are
// borrowed until the synchronous write returns. No source goes to a worker.
inline bool capture_stage(SavedConversation& image, std::vector<SessionKvSource>& layers,
                          const ConversationView& view, const SessionState& session, const ModelGeometry& g,
                          const QsaState* draft, int device, const ConversationKvReuse& reuse, std::string& error) {
    if (!conversation_snapshot_sources(image, layers, view, session, g, draft, error)) return false;
    // Source callbacks run after the caller has switched back to the root GPU.
    if (device >= 0) {
        for (auto& layer : layers) {
            layer.read = [device, read = std::move(layer.read)](size_t part, size_t at, void* dst, size_t n) {
                const OnDevice on(device);
                return read(part, at, dst, n);
            };
        }
    }
    if (!reuse.kv.empty()) {
        const auto block = strata::kernels::qsa_real_shapes().idx_block;
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& st = draft && i + 1 == layers.size() ? *draft : session.qsa_states[session.qsa_ord0 + i];
            // Match the full capture: shared mappings and wrapped draft rings must be read live.
            if (st.shared_kv || reuse.captured_tokens > reuse.kv[i].cells ||
                int64_t(view.ids.size()) > layers[i].cells) continue;
            layers[i].reuse_prefix(reuse.kv[i], reuse.unchanged_tokens, block);
        }
    }
    return true;
}

// Map a bounded file block to the resident layer. The arena may be
// fragmented; the final index row is live state rather than a pooled page.
template<class Copy>
bool read_shared_kv(const QsaState& st, int64_t pages, int64_t mapped, const uint8_t* idx,
                    size_t part, size_t size, size_t offset, void* dst, size_t n,
                    Copy copy, std::string& error) {
    const auto& b = *st.shared_kv;
    const auto& a = *b.arena;
    const bool pooled = part == 4;
    const size_t stride = pooled ? a.idx_page_bytes : a.array_page_bytes[part];
    const auto* base = pooled ? idx : static_cast<const uint8_t*>(a.layer_array_ptr(st.shared_kv_layer_idx, int(part)));
    if (!base || !stride || size % stride || (!pooled && size / stride != size_t(pages))) {
        error = "invalid shared K/V source";
        return false;
    }
    const size_t end = pooled ? size - stride : size_t(mapped) * stride;
    auto* out = static_cast<uint8_t*>(dst);
    if (offset < end) {
        const size_t count = std::min(n, end - offset);
        if (!shared_kv_read_range(b.host_page_table, b.max_pages, a.total_pages, stride, offset, count,
                [&](size_t pos, size_t bytes) {
                    if (!copy(out, base + pos, bytes, error)) return false;
                    out += bytes;
                    return true;
                })) {
            if (error.empty()) error = "invalid shared K/V page";
            return false;
        }
        offset += count;
        n -= count;
    }
    if (!n) return true;
    if (pooled) {
        if (!st.idx_dead) {
            error = "invalid shared K/V index row";
            return false;
        }
        return copy(out, reinterpret_cast<const uint8_t*>(st.idx_dead) + (offset - end), n, error);
    }
    // Only the short, unmapped draft tail may be synthesized.
    std::memset(out, 0, n);
    return true;
}

}  // namespace strata::core::conversation_detail
