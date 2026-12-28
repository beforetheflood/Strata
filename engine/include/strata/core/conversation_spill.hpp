#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/snapshot_store.hpp"

#include <unordered_map>

namespace strata::core {

// Native Flash-Next and q4_lite use the same in-memory representation.
// The cache sees only the index. Never copy device/host payloads for lookup.
struct ConversationStateProvider {
    using Image = SavedConversation;
    using ReadLimits = SessionReadLimits;
    using WriteOptions = SessionWriteOptions;
    static constexpr uint64_t format_id = 0;  // deployed v1/v2 session namespace

    static bool can_spill(const Image& s, size_t count, bool require_draft) {
        return count && count <= kMaxSessionStages && s.stage_images.size() == count - 1 &&
               (!require_draft || s.draft_history.width);
    }

    // A failed disk write can be skipped. A failed device copy has the same
    // error path as a full capture, even when it happened inside the writer.
    static bool sources_ok(const SessionStageSources& stages, std::string& error) {
        for (const auto& layers : stages)
            for (const auto& layer : layers) {
                if (!layer.error) continue;
                auto why = layer.error();
                if (!why.empty()) { error = std::move(why); return false; }
            }
        return true;
    }

    // Derive limits from the runtime, not the file. Keep admission and progress
    // callbacks on the root. Device selection stays in the runtime callback.
    template<class Configure>
    static bool plan_read(ReadLimits& limits, size_t count, uint64_t draft_width,
                          Configure configure) {
        if (!count || count > kMaxSessionStages) return false;
        limits.stage_limits.clear();
        if (!configure(0, limits)) return false;
        limits.draft_width = count > 1 ? draft_width : 0;
        limits.stage_limits.resize(count - 1);
        for (size_t i = 1; i < count; ++i)
            if (!configure(i, limits.stage_limits[i - 1])) return false;
        return true;
    }

    // Validate every device before the caller can overwrite the active state.
    // As in the native restore path, check secondary stages first, root last.
    template<class Validate>
    static bool validate_stages(const Image& s, size_t count, Validate validate, std::string& error) {
        if (!count || s.stage_images.size() != count - 1) {
            error = "stage count mismatch";
            return false;
        }
        for (size_t i = 1; i < count; ++i)
            if (!validate(i, s.stage_images[i - 1])) return false;
        return validate(0, s);
    }

    static SnapshotIndex index(const Image& s) {
        SnapshotIndex result;
        result.cvec = s.cvec;
#ifdef STRATA_WITH_LOOP
        result.loop_key = s.loop_key;
#endif
        result.live = {s.live.ids, s.live.imgs};
        result.checkpoints.reserve(s.checkpoints.size());
        for (const auto& c : s.checkpoints) result.checkpoints.push_back({c.ids, c.imgs});
        return result;
    }

    static bool matches(const Image& s, const SnapshotIndex& index) {
        const auto same = [](const ConversationCheckpoint& c, const SnapshotPrefix& p) {
            return c.ids == p.ids && c.imgs == p.imgs;
        };
#ifdef STRATA_WITH_LOOP
        if (s.loop_key != index.loop_key) return false;
#else
        if (index.loop_key) return false;
#endif
        return s.cvec == index.cvec && same(s.live, index.live) &&
               std::equal(s.checkpoints.begin(), s.checkpoints.end(),
                          index.checkpoints.begin(), index.checkpoints.end(), same);
    }

    static uint64_t resident_bytes(const Image& s) { return s.bytes(); }
    static uint64_t encoded_bytes(const Image& s, const WriteOptions& opts) { return session_file_size(s, opts); }
    static SnapshotPages page_layout(const Image& s, const WriteOptions& opts) {
        return session_page_layout(s, opts);
    }

    static bool write(const std::string& path, const Image& s, const SessionFileIdentity& id,
                      size_t& written, std::string& error, WriteOptions opts, SessionStatus* status) {
        opts.new_entry = true;
        return session_file_write(path, s, id, written, error, opts, status);
    }
    static bool read(const std::string& path, const SessionFileIdentity& id, Image& s,
                     size_t& read, std::string& error, const ReadLimits& limits, SessionStatus* status) {
        return session_file_read(path, id, s, read, error, limits, status);
    }
};

using ConversationSpill = SnapshotStore<ConversationStateProvider>;

/// What the idle and stop writers of a persistent tier did, by conversation state (`key`: the same tokens, pictures and
/// adapters), so one pass over the parked conversations writes each at most once.  An entry gone from the tier was pushed out
/// for room (a read leaves it there): writing it again would push out the next one, without end when the tier is smaller than
/// the parked set.  So it is not written again until the conversation changes.  `rewrite`: except the live conversation, whose
/// entry the pass itself never pushes out (put's `keep`).  The serve loop's thread only.
class SpillWriteGuard {
public:
    /// `on_tier`: whether the tier still holds a serial
    explicit SpillWriteGuard(std::function<bool(uint64_t serial)> on_tier) : on_tier_(std::move(on_tier)) {}
    /// the serial `key` was written under, while the tier still holds it; else 0
    uint64_t held(uint64_t key, bool rewrite = false) {
        const auto it = done_.find(key);
        if (it == done_.end()) return 0;
        if (on_tier_(it->second)) return it->second;
        done_.erase(it);
        if (!rewrite) skip_[key] = kForGood;
        return 0;
    }
    /// true: not to be written now
    bool skip(uint64_t key, bool rewrite = false) {
        if (held(key, rewrite) != 0) return true;
        const auto it = skip_.find(key);
        return it != skip_.end() && (it->second == kForGood || it->second == period_);
    }
    void written(uint64_t key, uint64_t serial) { done_[key] = serial; skip_.erase(key); }
    /// not written.  No disk space or a file error: tried again in the next period; anything else: not in this state.
    void refused(uint64_t key, SessionError why) {
        skip_[key] = why == SessionError::storage || why == SessionError::io ? period_ : kForGood;
    }
    void next_period() { ++period_; }   // a new idle period, or the stop
    void clear() { done_.clear(); skip_.clear(); }

private:
    static constexpr uint64_t kForGood = UINT64_MAX;
    std::function<bool(uint64_t)> on_tier_;
    std::unordered_map<uint64_t, uint64_t> done_;   // key -> its serial on the tier
    std::unordered_map<uint64_t, uint64_t> skip_;   // key -> the period it was refused in, or kForGood
    uint64_t period_ = 0;
};

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

} // namespace strata::core
