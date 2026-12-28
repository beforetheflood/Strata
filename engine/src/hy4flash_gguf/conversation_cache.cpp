#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "own/device.hpp"
#include "conversation_disk.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/hy4flash_gguf/mtp.hpp"
#include "strata/hy4flash_gguf/serve.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>

namespace strata::hy4_flash {
namespace {
void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Region {
    void* device;
    size_t bytes_per_group;
};

size_t width(const std::vector<Region>& regions) {
    size_t n = 0;
    for (const auto& region : regions) n += region.bytes_per_group;
    return n;
}

void append_regions(std::vector<Region>& out, KvCache& kv, IndexerCache* idx, int group) {
    // A token's rows are contiguous in every format, the Q8_0 latent's scales included, so a group of
    // tokens is `group` rows.
    const int format = kv_format(kv);
    for (void* p : kv.kv_cmpr) out.push_back({p, size_t(group) * kv_cache_lat_row_bytes(kv.kv_lora, format)});
    for (void* p : kv.k_pe) out.push_back({p, size_t(group) * kv_cache_pe_row_bytes(kv.n_rot, format)});
    if (idx) {
        if (group != idx->kpool) throw std::logic_error("incompatible hy4-flash indexer pool size");
        for (void* p : idx->pooled) out.push_back({p, size_t(idx->key_dim) * sizeof(float)});
    }
}

void append_draft(std::vector<Region>& regions, const ServeState& s, float* hidden, int group) {
    if (!s.mtp) return;
    append_regions(regions, s.mtp->kv_cache(), &s.mtp->indexer_cache(), group);
    // Row zero is always zero. Hidden row n conditions the draft at n.
    regions.push_back({hidden + s.g->hidden_dim, size_t(group) * s.g->hidden_dim * sizeof(float)});
}

void set_position(KvCache& kv, IndexerCache* idx, int position) {
    kv.len = position;
    if (!idx) return;
    idx->valid_pos = position;
    idx->n_pool = position / idx->kpool;
    idx->carry = 0;
    idx->verify_base = -1;
    idx->verify_tokens = 0;
    const int counters[] = {0, idx->n_pool};
    checked(cudaMemcpy(idx->counters, counters, sizeof counters, cudaMemcpyHostToDevice));
}
} // namespace

ConversationCache::ConversationCache(int mib, int slots)
    : budget_(size_t(mib) << 20), slots_(slots) {}

ConversationCache::~ConversationCache() = default;

uint64_t picture_hash(int width, int height, const std::vector<unsigned char>& rgb) {
    core::SessionIdentityBuilder hash(0x48594747);
    hash.i64("width", width);
    hash.i64("height", height);
    hash.bytes("rgb", rgb.data(), rgb.size());
    return hash.digest();
}

void ConversationCache::enable_disk(const ServeState& s, float* hidden, std::function<bool()> cancelled) try {
    if (!slots_ || !budget_ || s.spill_dir.empty() || !s.spill_mib) return;
    const char* frontend = std::getenv("STRATA_SPILL_FRONTEND_SHA256");
    if (frontend && !core::valid_split_frontend(frontend)) {
        std::fprintf(stderr, "hy4-gguf: SSD unavailable: invalid frontend identity\n");
        return;
    }
    core::SessionFileIdentity id;
    std::vector<core::SessionModelFile> files;
    for (const auto& path : gguf_split_paths(*s.gguf)) files.push_back({"gguf", path});
    for (const auto* name : {"index.txt", "dense.bin", "native_experts.txt", "engram_token_map.bin",
                             "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
                             "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja"})
        files.push_back({name, *s.pack + "/" + name, std::string(name).find("tokenizer/") == 0});
    if (!s.vision_shard.empty()) files.push_back({"vision", s.vision_shard});
    if (s.dfly_model) files.push_back({"dfly", *s.dfly_model});
    std::string error;
    if (!core::session_model_fingerprint(files, id.model, error) ||
        !prepare_restore_indexer(*s.fo->dense, *s.g, s.cache->max_tokens, error)) {
        std::fprintf(stderr, "hy4-gguf: SSD unavailable: %s\n", error.c_str());
        return;
    }
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    std::vector<Region> layout;
    append_regions(layout, *s.cache, forward_indexer(*s.fo->dense), group);
    const size_t target = width(layout);
    append_draft(layout, s, hidden, group);
    int device;
    cudaDeviceProp prop;
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess) return;
    core::SessionIdentityBuilder config(0x48344701);
    config.str("engine", STRATA_VERSION);
    config.str("device", prop.name);
    config.i64("major", prop.major);
    config.i64("minor", prop.minor);
    config.i64("context", s.max_context);
    config.i64("format", kv_format(*s.cache));
    config.i64("pool", group);
    config.i64("target", target);
    config.i64("mtp", s.mtp ? s.draft_tokens : 0);
    config.i64("dfly", s.dfly ? s.dfly_k_max : 0);
    config.i64("dfly_window", int(s.dfly_window));
    if (frontend) config.str("frontend", frontend);
    for (const auto& r : layout) config.u64("region", r.bytes_per_group);
    id.config = config.digest();
    auto disk = std::make_unique<GroupDisk>();
    disk->cancelled = std::move(cancelled);
    disk->min_tokens = s.spill_min_tokens;
    disk->ram_floor = uint64_t(s.spill_ram_floor) << 20;
    disk->disk_floor = uint64_t(s.spill_disk_floor) << 20;
    if (disk->open(s.spill_dir, s.spill_mib, s.spill_persist, id, s.max_context, group, width(layout), target)) {
        disk_ = std::move(disk);
        std::fprintf(stderr, "hy4-gguf: SSD enabled group=%d text_bytes=%zu image_bytes=%zu\n",
                     group, width(layout), target);
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "hy4-gguf: SSD unavailable: %s\n", e.what());
}

void ConversationCache::event(const char* name, int tokens) const {
    std::fprintf(stderr, "strata serve: conversation cache: %s %d tokens; parked=%zu bytes=%zu evictions=%zu\n",
                 name, tokens, entries_.size(), used_, evictions_);
}

void ConversationCache::clear() {
    entries_.clear();
    used_ = 0;
}

int ConversationCache::resume(const ServeState& s, float* hidden, const std::vector<int32_t>& live,
                              const std::vector<int32_t>& prompt, bool keep_turn,
                              const Pictures& previous, const Pictures& next) {
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    const int available = std::min(int(live.size()), s.cache->len);
    auto keys = picture_keys(previous);
    const bool allow_mixed = disk_ && disk_->same_layout();
    const int common = shared_prefix(live, keys, prompt, next, available, allow_mixed);
    const int last = int(prompt.size()) - 1; // replay last prompt token for logits
    int best = group_boundary(std::min(common, last), group, next);
    if (!slots_ || !budget_) return best;

    auto donor = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        const int n = group_boundary(shared_prefix(it->ids, it->pictures, prompt, next, last, allow_mixed), group, next);
        if (n > best) {
            best = n;
            donor = it;
        }
    }
    GroupImage loaded;
    const int hit = disk_ ? disk_->take(prompt, next, best, loaded) : 0;
    if (hit) {
        best = hit;
        donor = entries_.end();
    }
    int capture = group_boundary(available, group, previous);
    if (!hit && keep_turn && donor == entries_.end() && common >= capture) capture = 0;
    if (!hit && !capture && donor == entries_.end()) return best;

    IndexerCache* target_idx = forward_indexer(*s.fo->dense);
    if (target_idx) capture = std::min(capture, group_boundary(target_idx->valid_pos, group, previous));
    std::vector<Region> regions;
    append_regions(regions, *s.cache, target_idx, group);
    const size_t target = regions.size();
    if (s.mtp && previous.empty())
        capture = std::min(capture, group_boundary(s.mtp->position(), group, {}));
    if (previous.empty()) append_draft(regions, s, hidden, group);
    // Never park an unmarked picture prefix under the text-only draft layout.
    while (!keys.empty() && keys.back().start >= capture) keys.pop_back();
    if (!previous.empty() && keys.empty()) capture = 0;
    const size_t group_bytes = width(regions);
    const size_t groups = capture / group;
    const size_t need = groups * group_bytes + size_t(capture) * sizeof(int32_t) +
                        keys.size() * sizeof(core::ConversationImageKey);
    // Detach the incoming image so eviction cannot invalidate it. Charge its
    // bytes until the transfer finishes, including when there is only one slot.
    std::list<GroupImage> incoming;
    size_t held = 0;
    if (donor != entries_.end()) {
        held = donor->bytes;
        used_ -= held;
        incoming.splice(incoming.end(), entries_, donor);
    }
    bool park = capture && need <= budget_ - held;
    const bool direct = !park && capture && disk_ && disk_->admits(need, capture);
    if (park || direct || hit || !incoming.empty()) checked(strata::hy4_flash::own::device_sync());
    if (park) {
        while (entries_.size() >= slots_ || used_ > budget_ - held - need) {
            used_ -= entries_.front().bytes;
            if (disk_) disk_->park(entries_.front());
            entries_.pop_front();
            ++evictions_;
        }
        park = strata::core::conversation_memory_admit(strata::core::available_host_bytes(), need, 0);
    }
    if (park || direct) {
        try {
            GroupImage image;
            image.bytes = need;
            image.ids.assign(live.begin(), live.begin() + capture);
            image.pictures = std::move(keys);
            if (disk_) image.blocks.resize_for_overwrite(groups * group_bytes);
            else image.rows.reset(new unsigned char[groups * group_bytes]);
            size_t offset = 0;
            for (const auto& region : regions) {
                const size_t n = groups * region.bytes_per_group;
                image.visit(offset, n, [&](auto p, size_t length, size_t at) {
                    checked(cudaMemcpy(p, static_cast<uint8_t*>(region.device) + at, length, cudaMemcpyDeviceToHost));
                });
                offset += n;
            }
            if (direct) disk_->park(image);
            else {
                entries_.push_back(std::move(image));
                used_ += need;
                event("parked", capture);
            }
        } catch (const std::bad_alloc&) {
            event("skipped", capture);
        }
    } else if (capture) {
        event("skipped", capture);
    }

    if (hit || !incoming.empty()) {
        GroupImage& image = hit ? loaded : incoming.front();
        const size_t stored_groups = image.ids.size() / group;
        if (!next.empty()) regions.resize(target);
        else if (!previous.empty()) append_draft(regions, s, hidden, group);
        size_t offset = 0;
        for (const auto& region : regions) {
            image.visit(offset, size_t(best / group) * region.bytes_per_group, [&](auto p, size_t n, size_t at) {
                checked(cudaMemcpy(static_cast<uint8_t*>(region.device) + at, p, n, cudaMemcpyHostToDevice));
            });
            offset += stored_groups * region.bytes_per_group;
        }
        set_position(*s.cache, target_idx, best);
        if (s.mtp && next.empty()) {
            set_position(s.mtp->kv_cache(), &s.mtp->indexer_cache(), best);
            s.mtp->forget_speculation();
        }
        if (hit) {
            checked(strata::hy4_flash::own::device_sync());
            if (!disk_->acknowledge(best)) {
                set_position(*s.cache, target_idx, 0);
                if (s.mtp) set_position(s.mtp->kv_cache(), &s.mtp->indexer_cache(), 0);
                return 0;
            }
        }
        event(hit ? "restored SSD" : "restored", best);
    }
    return best;
}
} // namespace strata::hy4_flash
