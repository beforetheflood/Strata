#include "glimmer_spill.hpp"

#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <type_traits>

namespace strata::glimmer {
namespace {
using namespace strata::core;
using Layer = GlimmerSpill::Layer;
using Transfer = GlimmerSpill::Transfer;
constexpr uint64_t disk_floor = uint64_t(4096) << 20;  // session-min-free-mib default

// The byte codec already supports borrowed single-device K/V and split
// stages. Isolate this provider from the Qwen cache even on a shared path.
struct Provider : ConversationStateProvider {
    static constexpr uint64_t format_id = 0x474c4d01;
    struct WriteOptions : SessionWriteOptions {
        const std::vector<SessionKvSource>* single = nullptr;
    };
    static uint64_t encoded_bytes(const Image& s, const WriteOptions& w) {
        return w.single ? session_source_file_size(s, *w.single) : session_file_size(s, w);
    }
    static bool write(const std::string& path, const Image& s, const SessionFileIdentity& id,
                      size_t& n, std::string& why, WriteOptions w, SessionStatus* status) {
        w.new_entry = true;
        return w.single ? session_file_write(path, s, *w.single, id, n, why, w, status)
                        : session_file_write(path, s, id, n, why, w, status);
    }
};

// A part can start mid-row and cross the SWA wrap or a fragmented page
// table. Consecutive physical pages are transferred in one copy.
template<class Byte>
bool transfer(const Transfer& io, const Layer& layer, size_t index, size_t part, int first,
              size_t offset, Byte* buffer, size_t bytes) {
    const auto view = io.view(index);
    auto* base = part ? view.v : view.k;
    if (!base || part > 1) return false;
    while (bytes) {
        const size_t row = first + offset / layer.row_bytes;
        const size_t skip = offset % layer.row_bytes;
        size_t physical = row % layer.capacity;
        size_t count = layer.capacity - physical;
        if (view.table) {
            const size_t page = row / 64;
            const int64_t id = view.table[page];
            if (id < 0 || id >= view.physical_pages) return false;
            physical = size_t(id) * 64 + row % 64;
            count = 64 - row % 64;
            while (count * layer.row_bytes < bytes + skip) {
                const size_t next = (row + count) / 64;
                const int64_t next_id = id + int64_t(next - page);
                if (next_id >= view.physical_pages || view.table[next] != next_id) break;
                count += 64;
            }
        }
        auto* address = base + physical * layer.row_bytes + skip;
        const size_t span = std::min(bytes, count * layer.row_bytes - skip);
        if constexpr (std::is_const_v<Byte>) io.copy(layer.device, address, buffer, span);
        else io.copy(layer.device, buffer, address, span);
        offset += span;
        bytes -= span;
        buffer += span;
    }
    return true;
}
} // namespace

struct GlimmerSpill::State {
    SnapshotStore<Provider> store;
    SessionFileIdentity identity;
    Config config;
    SessionReadLimits limits;
    std::vector<std::vector<size_t>> order;
    uint64_t generation = 0;

    Resume boundary(int tokens, int draft_from) const {
        // The first new query attends its own token plus window - 1 rows.
        const int swa = config.swa_window > 0 ? std::max(0, tokens + 1 - config.swa_window) : 0;
        return {tokens, swa, draft_from};
    }
    int first(const Layer& l, Resume r) const {
        return l.kind == Draft ? r.draft_from : l.kind == Sliding ? r.swa_from : 0;
    }
    bool valid(const SavedConversation& s, Resume r, const SessionReadStream& stream) const {
        if (s.stage_images.size() + 1 != order.size() || r.draft_from < 0 || r.draft_from > r.tokens)
            return false;
        for (size_t d = 0; d < order.size(); ++d) {
            const auto& stage = d ? s.stage_images[d - 1] : s;
            if (stage.kv.size() != order[d].size() || stage.live.gdn != s.live.gdn) return false;
            for (size_t j = 0; j < stage.kv.size(); ++j) {
                const auto& l = config.layers[order[d][j]];
                const auto& k = stage.kv[j];
                const int rows = r.tokens - first(l, r);
                if (rows > l.capacity || k.cells != rows || k.format != l.format ||
                    stream.size(k.k) != rows * l.row_bytes || stream.size(k.v) != rows * l.row_bytes)
                    return false;
            }
        }
        return true;
    }
};

GlimmerSpill::GlimmerSpill() = default;
GlimmerSpill::~GlimmerSpill() = default;

bool GlimmerSpill::open(Config cfg, std::string& why) {
    namespace fs = std::filesystem;
    if (cfg.dir.empty() || cfg.files.empty() || cfg.architectures.empty() || cfg.context <= 0) return false;
    auto state = std::make_unique<State>();
    auto& s = *state;
    std::vector<SessionModelFile> files;
    for (const auto& [role, path] : cfg.files) files.push_back({role, path});
    if (!session_model_fingerprint(files, s.identity.model, why)) return false;
    SessionConfig identity;
    identity.engine_version = cfg.version + "/glimmer-v1";
    identity.backend = "cuda";
    identity.max_context = cfg.context;
    identity.switches = cfg.switches;
    identity.switches.emplace_back("swa", cfg.swa_window);
    const size_t devices = cfg.architectures.size();
    s.order.resize(devices);
    std::vector<int64_t> ends(devices);
    int target = 0;
    for (size_t i = 0; i < cfg.layers.size(); ++i) {
        const auto& l = cfg.layers[i];
        if (l.device < 0 || size_t(l.device) >= devices || l.capacity <= 0 ||
            !l.row_bytes || l.row_bytes > SIZE_MAX / cfg.context) {
            why = "invalid runtime KV layout";
            return false;
        }
        if (l.kind != Draft) {
            if (l.device < (i ? cfg.layers[i-1].device : 0) || target != int(i)) {
                why = "non-contiguous device layers";
                return false;
            }
            ends[l.device] = ++target;
        } else identity.switches.emplace_back("draft-device", l.device);
        s.order[l.device].push_back(i);
        identity.switches.emplace_back("format", l.format);
        identity.switches.emplace_back("kind", l.kind);
        identity.switches.emplace_back("capacity", l.capacity);
        identity.switches.emplace_back("stride", int64_t(l.row_bytes));
    }
    const auto* frontend = std::getenv("STRATA_SPILL_FRONTEND_SHA256");
    // The CLI, environment and planner can select different prefill shapes
    // with identical cache layouts. Keep direct token clients' existing key.
    if (frontend) identity.switches.emplace_back("prefill_chunk", cfg.prefill_chunk);
    if (devices > 1) {
        if (!session_split_identity(s.identity, identity, cfg.architectures, ends, frontend, why)) return false;
    } else {
        if (frontend) {
            if (!valid_split_frontend(frontend)) {
                why = "invalid tokenizer/template fingerprint";
                return false;
            }
            identity.engine_version += std::string("/frontend/") + frontend;
        }
        identity.backend += "/" + cfg.architectures.front();
        s.identity.config = session_config_fingerprint(identity);
    }
    s.limits.stage_limits.resize(devices - 1);
    for (size_t d = 0; d < devices; ++d) {
        auto& lim = d ? s.limits.stage_limits[d - 1] : s.limits;
        lim.geometry.emplace();
        (*lim.geometry)[1] = target;
        lim.layer_range = std::make_pair(d ? ends[d - 1] : 0, ends[d]);
        lim.max_tokens = cfg.context;
        lim.max_checkpoints = 0;
        lim.max_state_bytes = {sizeof(int32_t), 0, 0, 0, 0};
        lim.max_kv_layers = s.order[d].size();
        for (const auto i : s.order[d]) {
            const auto& l = cfg.layers[i];
            const size_t n = l.capacity * l.row_bytes;
            lim.max_kv_bytes.push_back({n, n, 0, 0, 0});
        }
    }
    s.limits.admit = [](uint64_t, std::string&) { return false; };  // always replay bounded windows
    std::error_code ec;
    const auto root = fs::path(std::u8string(cfg.dir.begin(), cfg.dir.end())) / (devices > 1 ? "split" : "solo");
    if (!spill_detail::ensure_directory(root, ec)) {
        why = ec ? ec.message() : "not a directory";
        return false;
    }
    const auto avail = fs::space(root, ec).available;
    if (ec) { why = ec.message(); return false; }
    size_t adopted = 0;
    const auto cap = spill_start(s.store, root, avail, 0, disk_floor, &s.identity, why, nullptr, &adopted);
    if (!cap) return false;
    s.config = std::move(cfg);
    state_ = std::move(state);
    std::fprintf(stderr, "glimmer spill: cap=%llu adopted=%zu\n", (unsigned long long)cap, adopted);
    return true;
}

bool GlimmerSpill::save(const std::vector<int32_t>& ids, int64_t swa, int64_t draft, const Transfer& io) try {
    if (!state_ || ids.size() < 2 || ids.size() > size_t(state_->config.context)) return false;
    auto& s = *state_;
    const int n = int(ids.size()) - 1;
    if (s.store.best(ids, {}, false).tokens == n) return true;
    const auto r = s.boundary(n, int(std::min<int64_t>(draft, n)));
    if (swa > r.swa_from || r.draft_from < 0) return false;
    SavedConversation image;
    image.stage_images.resize(s.order.size() - 1);
    SessionStageSources sources(s.order.size());
    const int32_t floor = r.draft_from;
    for (size_t d = 0; d < s.order.size(); ++d) {
        auto& stage = d ? image.stage_images[d - 1] : image;
        const auto& lim = d ? s.limits.stage_limits[d - 1] : s.limits;
        stage.geometry = *lim.geometry;
        stage.layer_lo = lim.layer_range->first;
        stage.layer_hi = lim.layer_range->second;
        stage.cvec = false;
        stage.live.ids.assign(ids.begin(), ids.end() - 1);
        stage.live.gdn.resize(sizeof(floor));
        std::memcpy(stage.live.gdn.data(), &floor, sizeof(floor));
        for (const auto i : s.order[d]) {
            const auto& l = s.config.layers[i];
            const int start = s.first(l, r);
            const int rows = n - start;
            if (rows > l.capacity) return false;
            auto& k = sources[d].emplace_back();
            k.format = l.format;
            k.cells = rows;
            k.page_size = l.kind == Global ? 1 : 0;
            k.sizes[0] = k.sizes[1] = rows * l.row_bytes;
            k.read = [&, i, start](size_t part, size_t offset, void* dst, size_t bytes) {
                return transfer(io, s.config.layers[i], i, part, start, offset, static_cast<uint8_t*>(dst), bytes);
            };
        }
    }
    Provider::WriteOptions options;
    options.min_free_bytes = disk_floor;
    if (s.order.size() == 1) options.single = &sources.front();
    else options.split_kv = &sources;
    std::string why;
    if (!s.store.put(image, s.identity, why, nullptr, options)) {
        std::fprintf(stderr, "glimmer spill: save failed: %s\n", why.c_str());
        return false;
    }
    std::fprintf(stderr, "glimmer spill: saved slot=%d prefix=%d stages=%zu\n", io.slot, n, s.order.size());
    return true;
} catch (const std::bad_alloc&) {
    return false;
}

GlimmerSpill::Resume GlimmerSpill::restore(const std::vector<int32_t>& ids, const std::function<int(int)>& clamp,
                                          const Transfer& io, int native_tokens) try {
    if (!state_ || ids.size() < 2 || ids.size() > size_t(state_->config.context) ||
        native_tokens >= int(ids.size()) - 1) return {};
    auto& s = *state_;
    // Each Glimmer entry has one live boundary. A longer snapshot ending
    // inside an image cannot displace an earlier complete one.
    const auto hit = s.store.best_range([&](const SnapshotIndex& e) {
        const auto n = conversation_prefix(e.live, ids, {});
        const bool legal = n > native_tokens && !e.cvec && !e.loop_key && (!clamp || clamp(int(n)) == n);
        return std::pair{legal ? n : 0, true};
    });
    if (!hit.tokens) return {};
    SnapshotStore<Provider>::Request request{io.slot, ++s.generation, 0};
    SnapshotStore<Provider>::ReadLease lease(request);
    SessionReadStream stream;
    stream.budget = available_host_bytes().value_or(0);
    auto limits = s.limits;
    limits.stream = &stream;
    SavedConversation image;
    std::string why;
    if (!s.store.take_serial(hit.serial, s.identity, limits, image, why, &lease)) {
        std::fprintf(stderr, "glimmer spill: read failed: %s\n", why.c_str());
        return {};
    }
    int32_t floor;
    if (!stream.active() || image.live.gdn.size() != sizeof(floor)) {
        std::fprintf(stderr, "glimmer spill: missing stream or draft boundary\n");
        stream.close();
        lease.discard();
        return {};
    }
    std::memcpy(&floor, image.live.gdn.data(), sizeof(floor));
    const auto r = s.boundary(int(hit.tokens), floor);
    if (!s.valid(image, r, stream)) {
        std::fprintf(stderr, "glimmer spill: layer layout mismatch\n");
        stream.close();
        lease.discard();
        return {};
    }
    if (!io.prepare(r.tokens)) return {};
    for (size_t d = 0; d < s.order.size(); ++d) {
        const auto& stage = d ? image.stage_images[d - 1] : image;
        for (size_t j = 0; j < s.order[d].size(); ++j) {
            const size_t i = s.order[d][j];
            const auto& l = s.config.layers[i];
            const auto parts = session_kv_parts(stage.kv[j], &stream);
            for (size_t part = 0; part < 2; ++part) {
                if (!parts[part].visit(0, parts[part].size(), [&](const uint8_t* src, size_t bytes, size_t offset) {
                    return transfer(io, l, i, part, s.first(l, r), offset, src, bytes);
                })) {
                    const bool corrupt = stream.invalid();
                    std::fprintf(stderr, "glimmer spill: layer=%zu transfer failed: %s\n", i, stream.error());
                    stream.close();
                    if (corrupt) lease.discard();
                    return {};
                }
            }
        }
    }
    stream.close();
    if (!lease.commit(request)) return {};
    std::fprintf(stderr, "glimmer spill: restored slot=%d prefix=%d stages=%zu draft_from=%d\n",
                 io.slot, r.tokens, s.order.size(), r.draft_from);
    return r;
} catch (const std::bad_alloc&) {
    std::fprintf(stderr, "glimmer spill: not enough host memory for restore\n");
    return {};
}

} // namespace strata::glimmer
