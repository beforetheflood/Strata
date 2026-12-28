#include "hy4_snapshot.h"
#include "strata/core/conversation_file.hpp"
#include "strata/core/snapshot_store.hpp"
#include "strata/core/snapshot_publish.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>

namespace hy4 {
namespace {
using namespace strata::core;
namespace fs = std::filesystem;
using Pictures = RingStore::Pictures;
using Tokens = std::vector<int32_t>;
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;

File file(const fs::path& path) {
#ifdef _WIN32
    return File(_wfopen(path.c_str(), L"rb"), std::fclose);
#else
    return File(std::fopen(path.c_str(), "rb"), std::fclose);
#endif
}

int matching(const int32_t* ids, int n, const std::vector<ConversationImageKey>& pictures,
             const Tokens& next, const Pictures& incoming) {
    int end = 0;
    while (end < n && end < int(next.size()) && ids[end] == next[end]) ++end;
    size_t j = 0;
    for (const auto& x : incoming) {
        if (x.start >= end) break;
        if (j == pictures.size()) return x.start;
        const auto& old = pictures[j++];
        if (old.start != x.start || old.hash != x.hash || x.end > end || x.end == int(next.size()))
            return std::min(int(old.start), x.start);
    }
    if (j < pictures.size()) end = std::min(end, int(pictures[j].start));
    return end;
}

std::vector<ConversationImageKey> keys(const Pictures& p) {
    std::vector<ConversationImageKey> out;
    for (const auto& x : p) out.push_back({x.start, x.hash});
    return out;
}

// The earlier H4CC0001 format did not distinguish Q8 from FP16 rows or bind
// the saved cells to a model fingerprint. Keep those files out of this index.
struct Header {
    char magic[8];
    uint64_t model, config;
    int32_t tokens, checkpoint, pictures, reserved;
};
static_assert(sizeof(Header) == 40);

struct Snapshot {
    SnapshotIndex index;
    File in{nullptr, std::fclose};
    uint64_t seed = 0;
    int tokens() const { return int(index.live.ids.size()); }
    int checkpoint() const { return index.checkpoints.empty() ? -1 : int(index.checkpoints.front().ids.size()); }
};

struct Context {
    RingLayout layout;
    SessionFileIdentity id;
    const std::atomic<bool>* stop;
};
struct Source {
    const Context* ctx;
    const RingBuffers* buffers;
};

// Same order as the native cache: one or two complete sliding windows,
// followed by committed sparse MLA, indexer and pooled rows for each layer.
// The target can be shorter than the stored sequence. Chunk boundaries and
// checksums follow the stored size, never the requested restore length.
template<class Visit>
bool regions(const RingLayout& g, int n, bool checkpoint, int start, bool live, Visit visit) {
    for (int l = 0; l < g.layers; ++l)
        if (g.swa(l) && !visit(l, 0, g.ring_bytes(), live ? g.ring_bytes() : 0)) return false;
    if (checkpoint)
        for (int l = 0; l < g.layers; ++l)
            if (g.swa(l) && !visit(l, 3, g.ring_bytes(), live ? 0 : g.ring_bytes())) return false;
    for (int l = 0; l < g.layers; ++l) {
        if (g.swa(l)) continue;
        if (!visit(l, 0, size_t(n) * g.row_bytes, size_t(start) * g.row_bytes) ||
            !visit(l, 1, size_t(n) * 512, size_t(start) * 512) ||
            !visit(l, 2, size_t(n / 4 + 1) * 256, size_t(start / 4 + 1) * 256)) return false;
    }
    return true;
}

uint64_t size_of(const RingLayout& g, int n, int checkpoint, int pictures) {
    uint64_t bytes = sizeof(Header) + uint64_t(n) * 4 + uint64_t(pictures) * 16 + 8;
    regions(g, n, checkpoint > 0, n, true, [&](int, int, uint64_t len, size_t) {
        bytes += len + ((len + RingBuffers::window - 1) / RingBuffers::window) * 8;
        return true;
    });
    return bytes;
}

bool payload(FILE* f, const Context& ctx, const RingBuffers& b, int n, int ck, int start,
             bool live, bool write, uint64_t seed) {
    const auto& g = ctx.layout;
    if (b.layers.size() != size_t(g.layers) || !b.copy || !b.staging) return false;
    size_t ck_offset = 0;
    return regions(g, n, ck > 0, start, live, [&](int layer, int kind, size_t bytes, size_t prefix) {
        const auto& l = b.layers[layer];
        void* dst = kind == 1 ? l.ivg : kind == 2 ? l.pooled : l.kv;
        if (write && kind == 3) {
            if (!b.checkpoint) return false;
            dst = static_cast<uint8_t*>(b.checkpoint) + ck_offset;
            ck_offset += bytes;
        }
        if ((write || prefix) && !dst) return false;
        for (size_t at = 0; at < bytes; at += RingBuffers::window) {
            if (ctx.stop->load()) return false;
            const size_t len = std::min(bytes - at, RingBuffers::window);
            uint64_t sum;
            if (write) {
                b.copy(b.staging, static_cast<uint8_t*>(dst) + at, len);
                sum = session_hash64(b.staging, len, seed);
                if (std::fwrite(&sum, 8, 1, f) != 1 || std::fwrite(b.staging, 1, len, f) != len) return false;
            } else {
                if (std::fread(&sum, 8, 1, f) != 1 || std::fread(b.staging, 1, len, f) != len ||
                    sum != session_hash64(b.staging, len, seed)) return false;
                if (at < prefix)
                    b.copy(static_cast<uint8_t*>(dst) + at, b.staging, std::min(len, prefix - at));
            }
            seed = sum;
        }
        return true;
    });
}

struct Codec {
    using Image = Snapshot;
    using ReadLimits = Context;
    using WriteOptions = Source;
    static constexpr uint64_t format_id = 2;
    static constexpr const char* index_lock = ".hy4-ssd.lock";
    static bool owns(const fs::path& file) {
        const auto leaf = snapshot_utf8(file.extension() == ".tmp" ? file.stem() : file.filename());
        return leaf.starts_with("h4cc2-") && leaf.ends_with(".h4cc") && leaf.size() > 11 &&
               leaf.find_first_not_of("0123456789", 6) == leaf.size() - 5;
    }
    static std::string filename(const SnapshotIndex&, const SessionFileIdentity&, uint64_t serial) {
        return "h4cc2-" + std::to_string(serial) + ".h4cc";
    }
    static const SnapshotIndex& index(const Image& x) { return x.index; }
    static bool matches(const Image& x, const SnapshotIndex& e) { return x.index == e; }
    static uint64_t resident_bytes(const Image&) { return 0; }
    static uint64_t encoded_bytes(const Image& x, const Source& s) {
        return size_of(s.ctx->layout, x.tokens(), x.checkpoint(), int(x.index.live.imgs.size()));
    }
    static bool supersedes(const SnapshotIndex& next, const SnapshotIndex& old) {
        const auto& a = next.live;
        const auto& b = old.live;
        return a.ids.size() >= b.ids.size() && std::equal(b.ids.begin(), b.ids.end(), a.ids.begin()) &&
               a.imgs.size() >= b.imgs.size() && std::equal(b.imgs.begin(), b.imgs.end(), a.imgs.begin()) &&
               (a.imgs.size() == b.imgs.size() || a.imgs[b.imgs.size()].start >= int64_t(b.ids.size()));
    }
    static SessionError parse(const fs::path& p, const Context& c, Image& x, size_t& bytes, bool* compatible = nullptr) {
        std::error_code ec;
        if (!fs::is_regular_file(fs::symlink_status(p, ec)) || fs::hard_link_count(p, ec) != 1) return SessionError::io;
        x.in = file(p);
        if (!x.in) return SessionError::io;
        auto f = x.in.get();
        const auto failed = [&] { return std::ferror(f) ? SessionError::io : SessionError::invalid; };
        Header h{};
        if (std::fread(&h, sizeof h, 1, f) != 1 || std::memcmp(h.magic, "H4CC0002", 8)) return failed();
        if (h.model != c.id.model || h.config != c.id.config) {
            if (!compatible) return SessionError::invalid;
            *compatible = false;
            return SessionError::none;
        }
        if (h.tokens < 1 || h.tokens > c.layout.context || h.pictures < 0 || h.pictures > h.tokens ||
            h.checkpoint >= h.tokens || h.checkpoint < -1 || h.checkpoint == 0 || h.reserved) return SessionError::invalid;
        bytes = size_of(c.layout, h.tokens, h.checkpoint, h.pictures);
        if (fs::file_size(p, ec) != bytes) return ec ? SessionError::io : SessionError::invalid;
        auto& prefix = x.index.live;
        prefix.ids.resize(h.tokens);
        prefix.imgs.resize(h.pictures);
        const size_t tokens = size_t(h.tokens) * 4, images = size_t(h.pictures) * 16;
        static_assert(sizeof(ConversationImageKey) == 16);
        if (std::fread(prefix.ids.data(), 1, tokens, f) != tokens ||
            (images && std::fread(prefix.imgs.data(), 1, images, f) != images) ||
            std::fread(&x.seed, 8, 1, f) != 1) return failed();
        SessionHasher hash;
        hash.update(&h, sizeof h);
        hash.update(prefix.ids.data(), tokens);
        if (images) hash.update(prefix.imgs.data(), images);
        if (hash.digest() != x.seed) return SessionError::invalid;
        if (h.checkpoint > 0) {
            auto& ck = x.index.checkpoints.emplace_back();
            ck.ids.assign(prefix.ids.begin(), prefix.ids.begin() + h.checkpoint);
            ck.imgs = prefix.imgs;
        }
        return SessionError::none;
    }
    template<class Entry>
    static SessionError read_index(const fs::path& p, const Context& c, Entry& entry) {
        // Only a file conforming to this codec's name can reach this point.
        // Let the store charge an orphan if unlinking it fails.
        if (p.extension() == ".tmp") return SessionError::invalid;
        Image x;
        size_t bytes = 0;
        const auto result = parse(p, c, x, bytes, &entry.compatible);
        if (result == SessionError::none) static_cast<SnapshotIndex&>(entry) = std::move(x.index);
        return result;
    }
    static bool read(const std::string& path, const SessionFileIdentity&, Image& x, size_t& read,
                     std::string& error, const Context& c, SessionStatus* status) {
        status->error = parse(snapshot_path(path), c, x, read);
        if (status->error == SessionError::none) return true;
        error = "cannot reopen native conversation";
        return false;
    }
    static bool write(const std::string& path, const Image& x, const SessionFileIdentity& id, size_t& written,
                      std::string& error, const Source& source, SessionStatus* status) {
        SnapshotPublication tx(snapshot_path(path), *status);
        auto* f = tx.open();
        if (!f) { error = "cannot create temporary"; return false; }
        const auto& prefix = x.index.live;
        Header h{{}, id.model, id.config, x.tokens(), x.checkpoint(), int32_t(prefix.imgs.size()), 0};
        std::memcpy(h.magic, "H4CC0002", 8);
        SessionHasher hash;
        auto put = [&](const void* p, size_t len) {
            if (!len) return true;
            hash.update(p, len);
            return std::fwrite(p, 1, len, f) == len;
        };
        bool ok = put(&h, sizeof h) && put(prefix.ids.data(), prefix.ids.size() * 4) &&
                  put(prefix.imgs.data(), prefix.imgs.size() * 16);
        uint64_t seed = hash.digest();
        if (ok && std::fwrite(&seed, 8, 1, f) == 1 &&
            payload(f, *source.ctx, *source.buffers, h.tokens, h.checkpoint, h.tokens, true, true, seed) &&
            tx.commit(source.ctx->stop)) {
            written = encoded_bytes(x, source);
            return true;
        }
        error = "native snapshot write failed or cancelled";
        return false;
    }
};

class Disk final : public RingStore {
    using Store = SnapshotStore<Codec>;
    Context ctx{};
    Store store;
    Store::Request owner{-1, 0, 0}; // the native runner has one resident sequence
    std::optional<Store::ReadLease> lease;
    Snapshot image;
    Pick pick;
    bool live = false;
public:
    bool init(const RingLayout& layout, const std::string& path, uint64_t cap,
              const std::vector<std::string>& weights, const std::string& runtime, const std::atomic<bool>& stop) {
        // Direct token-ID clients omit the key. A managed launch that could
        // not establish its identity must not enter the raw-ID namespace.
        const char* frontend = std::getenv("STRATA_SPILL_FRONTEND_SHA256");
        if (frontend && !valid_split_frontend(frontend)) return false;
        ctx.layout = layout;
        ctx.stop = &stop;
        std::string error;
        std::vector<SessionModelFile> files;
        for (size_t i = 0; i < weights.size(); ++i)
            if (!weights[i].empty()) files.push_back({std::to_string(i), weights[i]});
        if (files.empty() || !session_model_fingerprint(files, ctx.id.model, error)) return false;
        SessionIdentityBuilder identity(Codec::format_id);
#ifdef STRATA_VERSION
        identity.str("engine", STRATA_VERSION);
#endif
        identity.str("runtime", runtime);
        if (frontend) identity.str("frontend", frontend);
        identity.i64("layers", layout.layers);
        identity.i64("window", layout.window);
        identity.i64("ring", layout.ring);
        identity.i64("context", layout.context);
        identity.i64("row", layout.row_bytes);
        identity.u64("swa", layout.swa_mask);
        ctx.id.config = identity.digest();
        return store.open_embedded(snapshot_path(path), cap, ctx.id, ctx, error);
    }

    size_t count() const override { return store.size(); }
    uint64_t used() const override { return store.budget().used; }
    void release() override {
        image = {};
        lease.reset();
        pick = {};
    }

    Pick pin(const Tokens& ids, const Pictures& next, int threshold) override try {
        release();
        auto best = store.best_range([&](const SnapshotIndex& s) {
            const auto& h = s.live;
            int n = matching(h.ids.data(), int(h.ids.size()), h.imgs, ids, next);
            auto start = [&](const SnapshotPrefix& p) {
                return ctx.layout.start_for(n, int(p.ids.size()), int(ids.size()));
            };
            const int a = start(h);
            const int b = s.checkpoints.empty() ? -1 : start(s.checkpoints.front());
            return std::pair{std::max(a, b), a >= b};
        });
        if (!best.serial || best.tokens <= threshold || ctx.stop->load()) return {};
        ++owner.sequence;
        ++owner.generation;
        lease.emplace(owner);
        std::string error;
        if (!store.take_serial(best.serial, ctx.id, ctx, image, error, &*lease)) {
            release();
            return {};
        }
        live = best.live;
        pick = {int(best.tokens), image.tokens(), live ? image.tokens() : image.checkpoint()};
        return pick;
    } catch (const std::bad_alloc&) {
        release();
        return {};
    }
    bool load(const RingBuffers& buffers) override {
        if (!lease || !lease->current(owner)) return false;
        const bool ok = payload(image.in.get(), ctx, buffers, image.tokens(), image.checkpoint(),
                                pick.start, live, false, image.seed);
        const bool io_error = std::ferror(image.in.get()) != 0;
        image.in.reset();
        if (!ok && !io_error && !ctx.stop->load()) lease->discard();
        const bool done = ok && !ctx.stop->load() && lease->commit(owner);
        release();
        return done;
    }
    bool save(const RingBuffers& buffers, const Tokens& ids, const Pictures& pictures, int fwd,
              int checkpoint, std::string& error) override {
        if (fwd < 1 || fwd > int(ids.size()) || fwd > ctx.layout.context || ctx.stop->load()) return false;
        try {
            Snapshot x;
            auto& tip = x.index.live;
            tip.ids.assign(ids.begin(), ids.begin() + fwd);
            tip.imgs = keys(pictures);
            if (checkpoint > 0 && checkpoint < fwd) {
                auto& ck = x.index.checkpoints.emplace_back();
                ck.ids.assign(ids.begin(), ids.begin() + checkpoint);
                ck.imgs = tip.imgs;
            }
            return store.put(x, ctx.id, error, nullptr, {&ctx, &buffers});
        } catch (const std::bad_alloc&) {
            error = "no host memory for snapshot";
            return false;
        }
    }
};
} // namespace

size_t RingLayout::checkpoint_bytes() const {
    size_t bytes = 0;
    for (int l = 0; l < layers; ++l) if (swa(l)) bytes += ring_bytes();
    return bytes;
}
int RingLayout::start_for(int common, int position, int prompt) const {
    const int s = std::min({common, position, prompt - 1});
    return s <= 0 || position - s > ring - window - 32 ? -1 : s;
}

PictureKey picture_key(int start, int cells, int height, int width, bool cpu, const std::vector<uint8_t>& pixels) {
    SessionIdentityBuilder identity(2);
    identity.i64("height", height);
    identity.i64("width", width);
    identity.i64("cells", cells);
    identity.i64("cpu", cpu);
    identity.bytes("pixels", pixels.data(), pixels.size());
    return {start, start + cells, identity.digest()};
}

int RingStore::common(const int32_t* previous, int n, const Pictures& pictures,
                      const Tokens& incoming, const Pictures& next) {
    return matching(previous, n, keys(pictures), incoming, next);
}

std::unique_ptr<RingStore> RingStore::open(const RingLayout& layout, const std::string& directory, uint64_t cap,
                                           const std::vector<std::string>& weights, const std::string& runtime,
                                           const std::atomic<bool>& stop) {
    if (directory.empty() || !cap || layout.layers <= 0 || layout.layers > 64 || layout.context <= 0 ||
        layout.ring <= layout.window || layout.row_bytes <= 0) return {};
    try {
        auto disk = std::make_unique<Disk>();
        if (!disk->init(layout, directory, cap, weights, runtime, stop)) return {};
        return disk;
    } catch (const std::bad_alloc&) { return {}; }
}
} // namespace hy4
