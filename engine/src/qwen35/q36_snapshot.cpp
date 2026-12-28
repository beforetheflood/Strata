#include "q36_snapshot.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <utility>

namespace strata::qwen35 {
namespace {
using namespace strata::core;
using Clock = std::chrono::steady_clock;
using Cancelled = std::function<bool()>;
using Tokens = std::vector<int32_t>;
using Images = std::vector<ImgKey>;
using State = ConversationCheckpoint;

// Reuse the checked session codec, in an independent namespace. A checkpoint
// stores packed conv + S + hlast in gdn and its rotary offset in block_pos.
struct Q36State : ConversationStateProvider {
    static constexpr uint64_t format_id = 0x51333602;
};
using Store = SnapshotStore<Q36State>;

double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

std::vector<ConversationImageKey> keys(const Images& images, size_t cells) {
    std::vector<ConversationImageKey> out;
    for (const auto& x : images)
        if (x.cell < int64_t(cells)) out.push_back({x.cell, x.hash});
    return out;
}

int32_t offset(const Images& images, size_t cells) {
    int32_t d = 0;
    for (const auto& x : images)
        if (x.cell + x.n <= int64_t(cells)) d = x.delta;
    return d;
}

class Disk final : public SessionDisk {
    SnapshotLayout l;
    SpillOptions opt;
    Store store;
    SpillCost cost;
    SessionFileIdentity id{};
    std::array<int64_t, 18> geometry{};
    size_t state_bytes = 0;
    uint64_t request = 0;

    size_t bytes(size_t cells, size_t row) const { return cells * size_t(l.heads) * row; }
    bool admit(uint64_t amount) const {
        return conversation_memory_admit(available_host_bytes(), amount, opt.ram_floor_mib << 20);
    }

    // The file pitch is the stored length, the device pitch is the full
    // context, and a checkpoint hit may need fewer rows than either.
    void transfer(int slot, SavedConversation& file, State& state, bool restore, bool use_live) {
        const auto& s = l.slots[size_t(slot)];
        auto copy = [&](uint8_t* host, void* device, size_t count) {
            if (restore) l.upload(device, host, count);
            else l.download(host, device, count);
        };
        if (use_live) {
            size_t at = 0;
            for (const auto& r : s.recurrent) {
                copy(state.gdn.data() + at, r.data, r.bytes);
                at += r.bytes;
            }
        }
        auto rows = [&](ConversationBuffer& buf, void* device, size_t row) {
            if (!row) return;
            for (size_t h = 0; h < size_t(l.heads); ++h) {
                auto* base = static_cast<uint8_t*>(device) + h * l.context * row;
                const size_t start = h * file.live.ids.size() * row;
                buf.visit(start, state.ids.size() * row, [&](uint8_t* p, size_t count, size_t at) {
                    copy(p, base + (at - start), count);
                    return true;
                });
            }
        };
        for (size_t i = 0; i < file.kv.size(); ++i) {
            auto& layer = file.kv[i];
            const auto& a = s.attention[i];
            rows(layer.k, a.k, l.row_bytes); rows(layer.v, a.v, l.row_bytes);
            rows(layer.k_scale, a.ks, l.scale_bytes); rows(layer.v_scale, a.vs, l.scale_bytes);
        }
        l.fence(); // pageable buffers remain alive until the device has finished
    }

    void save(int slot, const HeldSession& held, const Cancelled& cancelled) {
        if (held.ids.empty() || held.ids.size() > size_t(l.context) ||
            held.committed > held.ids.size() || held.ring.size() > size_t(l.ring)) return;
        std::vector<HeldSession::Checkpoint> chain;
        for (const auto& c : held.ring) {
            if (c.cells && c.cells <= held.committed && c.data && c.bytes == state_bytes &&
                image_boundary(held.pictures, c.cells)) chain.push_back(c);
        }
        std::sort(chain.begin(), chain.end(), [](const auto& a, const auto& b) { return a.cells < b.cells; });
        // The last decode window may have accepted drafts without rerunning
        // their seed rows. Only attach live state if its whole KV is valid.
        if (held.ids.size() == held.committed && image_boundary(held.pictures, held.committed) &&
            (chain.empty() || chain.back().cells < held.committed))
            chain.push_back({held.committed, nullptr, state_bytes});
        if (chain.empty() || chain.back().cells < opt.min_tokens || cancelled()) return;
        const auto start = Clock::now();
        const size_t n = chain.back().cells;
        const size_t k = bytes(n, l.row_bytes), scale = bytes(n, l.scale_bytes);
        uint64_t room = store.budget().cap, need = 0;
        auto charge = [&](uint64_t count) {
            if (count > room - need) return false;
            need += count;
            return true;
        };
        for (size_t i = 0; i < l.slots.front().attention.size(); ++i)
            for (size_t count : {k, k, scale, scale}) if (!charge(count)) return;
        for (const auto& c : chain)
            if (!charge(state_bytes) || !charge(4 * c.cells + 16 * held.pictures.size())) return;
        if (!cost.worth(int64_t(n), need) || !admit(session_read_peak_bytes(need))) return;
        SavedConversation file;
        file.geometry = geometry;
        file.layer_hi = geometry[1];
        file.cvec = false;
        file.checkpoints.resize(chain.size() - 1);
        for (size_t i = 0; i < chain.size(); ++i) {
            const auto& c = chain[i];
            auto& state = i + 1 == chain.size() ? file.live : file.checkpoints[i];
            state.ids.assign(held.ids.begin(), held.ids.begin() + c.cells);
            state.imgs = keys(held.pictures, c.cells);
            const int32_t delta = offset(held.pictures, c.cells);
            state.block_pos.resize(sizeof delta);
            std::memcpy(state.block_pos.data(), &delta, sizeof delta);
            state.gdn.resize(state_bytes);
            if (c.data) std::memcpy(state.gdn.data(), c.data, state_bytes);
        }
        file.kv.resize(l.slots.front().attention.size());
        for (auto& layer : file.kv) {
            layer.format = l.format;
            layer.cells = int64_t(n);
            layer.heads = l.heads;
            layer.head_dim = l.dim;
            layer.k.resize_for_overwrite(k); layer.v.resize_for_overwrite(k);
            layer.k_scale.resize_for_overwrite(scale); layer.v_scale.resize_for_overwrite(scale);
        }
        if (cancelled()) return;
        transfer(slot, file, file.live, false, !chain.back().data);
        if (cancelled()) return;
        SessionWriteOptions options;
        options.min_free_bytes = opt.disk_floor_mib << 20;
        options.cancelled = cancelled;
        uint64_t serial = 0;
        std::string error;
        if (store.put(file, id, error, &serial, options)) {
            cost.saw_write(need, elapsed(start));
            std::fprintf(stderr, "strata-q36: saved tier=ssd serial=%llu tokens=%zu bytes=%zu slot=%d\n",
                         (unsigned long long)serial, n, file.bytes(), slot);
        } else if (!cancelled()) std::fprintf(stderr, "strata-q36: SSD write skipped: %s\n", error.c_str());
    }

    State* read(const Tokens& prompt, const Images& images, size_t resident, SavedConversation& file,
                Store::ReadLease& lease, uint64_t& serial, const Cancelled& cancelled) {
        if (prompt.size() < 2 || prompt.size() > size_t(l.context) ||
            resident >= prompt.size() - (l.mtp ? 2 : 1)) return nullptr;
        // With a single fresh token process() uses the decode graph, which
        // cannot populate the prompt MTP row. Prefer an earlier checkpoint.
        const auto pics = keys(images, prompt.size());
        const auto match = l.mtp ? store.best(Tokens(prompt.begin(), prompt.end() - 1), pics, false)
                                 : store.best(prompt, pics, false);
        if (match.tokens <= 0 || size_t(match.tokens) <= resident ||
            !image_boundary(images, size_t(match.tokens)) || cancelled()) return nullptr;
        serial = match.serial;
        SessionReadLimits lim;
        lim.geometry = geometry;
        lim.layer_range = std::make_pair(0, geometry[1]);
        lim.max_tokens = l.context;
        lim.max_checkpoints = l.ring;
        lim.max_kv_layers = l.slots.front().attention.size();
        lim.max_state_bytes = {state_bytes, 0, 0, 0, sizeof(int32_t)};
        const auto k = bytes(l.context, l.row_bytes), scale = bytes(l.context, l.scale_bytes);
        lim.max_kv_bytes.assign(lim.max_kv_layers, {k, k, scale, scale, 0});
        lim.admit = [&](uint64_t amount, std::string&) { return admit(amount); };
        std::string error;
        if (!store.take_serial(serial, id, lim, file, error, &lease)) return nullptr;
        State* chosen = match.live ? &file.live : nullptr;
        const size_t cells = file.live.ids.size();
        for (auto& c : file.checkpoints) {
            if (!match.live && c.ids.size() == size_t(match.tokens)) chosen = &c;
        }
        if (!chosen || chosen->ids.size() > cells || chosen->gdn.size() != state_bytes ||
            chosen->block_pos.size() != sizeof(int32_t) || file.cvec || file.kv.size() != lim.max_kv_layers ||
            conversation_prefix(*chosen, prompt, pics) != match.tokens ||
            (chosen != &file.live && conversation_prefix(*chosen, file.live.ids, file.live.imgs) != match.tokens)) {
            lease.discard();
            return nullptr;
        }
        const int32_t delta = offset(images, chosen->ids.size());
        if (std::memcmp(chosen->block_pos.data(), &delta, sizeof delta) != 0) {
            lease.discard();
            return nullptr;
        }
        const auto kb = bytes(cells, l.row_bytes), sb = bytes(cells, l.scale_bytes);
        for (const auto& layer : file.kv) {
            if (layer.format != l.format || layer.heads != l.heads || layer.head_dim != l.dim ||
                layer.cells != int64_t(cells) || layer.page_size || layer.pooled_rows || layer.idx_dim ||
                layer.k.size() != kb || layer.v.size() != kb ||
                layer.k_scale.size() != sb || layer.v_scale.size() != sb) {
                lease.discard();
                return nullptr;
            }
        }
        return chosen;
    }

public:
    Disk(SnapshotLayout layout, const SpillOptions& options) : l(std::move(layout)), opt(options) {}

    bool open_store(const std::string& weights, const std::string& frontend, const std::string& runtime) {
        if (opt.directory.empty() || !opt.mib || !valid_split_frontend(frontend.c_str()) || runtime.empty() ||
            l.context <= 0 || l.chunk <= 0 || !l.row_bytes || l.heads <= 0 || l.dim <= 0 || l.ring < 0 ||
            l.slots.empty() || !l.upload || !l.download || !l.fence) return false;
        const auto& shape = l.slots.front();
        if (shape.attention.empty() || shape.recurrent.empty()) return false;
        for (const auto& r : shape.recurrent) {
            if (!r.bytes || r.bytes > SIZE_MAX - state_bytes) return false;
            state_bytes += r.bytes;
        }
        for (const auto& s : l.slots) {
            if (s.recurrent.size() != shape.recurrent.size() || s.attention.size() != shape.attention.size()) return false;
            for (size_t i = 0; i < s.recurrent.size(); ++i)
                if (!s.recurrent[i].data || s.recurrent[i].bytes != shape.recurrent[i].bytes) return false;
            for (const auto& a : s.attention)
                if (!a.k || !a.v || (l.scale_bytes && (!a.ks || !a.vs))) return false;
        }
        const auto rows = uint64_t(l.heads) * l.context;
        if (l.row_bytes > SIZE_MAX / rows || l.scale_bytes > SIZE_MAX / rows) return false;
        std::string error;
        if (!session_model_fingerprint({{"qwen35moe", weights}}, id.model, error)) return false;
        geometry = {Q36State::format_id, int64_t(shape.attention.size()), int64_t(shape.recurrent.size()),
                    l.heads, l.dim, l.format, l.mtp, l.context, l.chunk, int64_t(l.row_bytes),
                    int64_t(l.scale_bytes), int64_t(state_bytes), l.ring};
        SessionIdentityBuilder b(Q36State::format_id);
        b.str("engine", STRATA_VERSION);
        b.str("frontend", frontend);
        b.str("runtime", runtime);
        b.bytes("layout", geometry.data(), sizeof geometry);
        for (const auto& r : shape.recurrent) b.u64("state", r.bytes);
        id.config = b.digest();
        const auto root = snapshot_path(opt.directory);
        std::error_code ec;
        if (!strata::core::spill_detail::ensure_directory(root, ec)) return false;
        const auto free = std::filesystem::space(root, ec).available;
        return !ec && spill_start(store, root, free, int64_t(opt.mib), opt.disk_floor_mib << 20,
                                  opt.persist ? &id : nullptr, error) != 0;
    }

    void saw_prompt(int64_t cells, double ms) override { cost.saw_prompt(cells, ms); }

    size_t replace(int slot, const HeldSession& held, const Tokens& prompt, const Images& images,
                   size_t& resident, bool park_on_miss, const Cancelled& cancelled) override {
        if (slot < 0 || size_t(slot) >= l.slots.size()) return 0;
        // The serve loop serializes admission and does not hand the slot to
        // another request until these synchronous stream copies are fenced.
        const Store::Request owner{slot, ++request, request};
        Store::ReadLease lease(owner);
        SavedConversation file;
        uint64_t serial = 0;
        State* chosen = nullptr;
        const auto start = Clock::now();
        try {
            chosen = read(prompt, images, resident, file, lease, serial, cancelled);
            if (chosen) {
                held.ids.reserve(prompt.size());
                held.pictures.reserve(images.size());
            }
        } catch (const std::bad_alloc&) { return 0; }
        if (!chosen && !park_on_miss) return 0;
        const auto read_ms = elapsed(start);
        try {
            if (!cancelled()) save(slot, held, cancelled);
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "strata-q36: insufficient RAM for SSD capture\n");
        }
        if (!chosen || cancelled() || !lease.current(owner)) return 0;
        resident = 0;
        transfer(slot, file, *chosen, true, true);
        // A cancelled copy cannot contribute a prefix. The caller resets the
        // destination before processing any fresh tokens in this case.
        if (cancelled() || !lease.commit(owner)) return 0;
        cost.saw_read(file.bytes(), read_ms);
        std::fprintf(stderr, "strata-q36: restore tier=ssd serial=%llu tokens=%zu bytes=%zu slot=%d\n",
                     (unsigned long long)serial, chosen->ids.size(), file.bytes(), slot);
        return chosen->ids.size();
    }
};
} // namespace

std::unique_ptr<SessionDisk> SessionDisk::open(SnapshotLayout layout, const SpillOptions& options,
                                               const std::string& weights, const std::string& frontend,
                                               const std::string& runtime) {
    auto disk = std::make_unique<Disk>(std::move(layout), options);
    if (!disk->open_store(weights, frontend, runtime)) return {};
    return disk;
}
} // namespace strata::qwen35
