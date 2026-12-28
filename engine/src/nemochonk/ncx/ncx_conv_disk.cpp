// The NCX cache has one live recurrent chain with multiple valid restart
// boundaries. Persist only complete native parked conversations. No device
// pointer, slot owner, queue or LRU state forms part of the payload.
#include "ncx_conv_disk.hpp"
#include "strata/core/snapshot_store.hpp"
#include "strata/core/snapshot_publish.hpp"
#include "xxhash.h"

#include <cmath>
#include <cstdlib>
#include <fstream>

namespace {
namespace fs = std::filesystem;
using namespace strata::core;
constexpr uint64_t magic = 0x4e43585353443031ull;  // NCXSSD01

// Match the engine's normal sampled-file fingerprint: ordered roles, size
// and first/last MiB, including the actual draft and picture packs.
bool identity(const NcxDiskConfig& c, SessionFileIdentity& id) {
    std::vector<char> buf(1u << 20);
    id.model = magic;
    for (const auto* file : {&c.model, &c.draft, &c.vision}) {
        uint64_t n = 0;
        if (!file->empty()) {
            std::ifstream in(snapshot_path(*file), std::ios::binary | std::ios::ate);
            if (!in || in.tellg() <= 0) return false;
            n = static_cast<uint64_t>(in.tellg());
            const auto size = std::min<uint64_t>(n, buf.size());
            for (auto pos : {uint64_t{0}, n - size}) {
                if (!in.seekg(pos).read(buf.data(), size)) return false;
                id.model = XXH64(buf.data(), size, id.model);
                if (size == n) break;
            }
        }
        id.model = XXH64(&n, sizeof n, id.model);
    }
    const uint64_t layout[] = {uint64_t(c.context), uint64_t(c.checkpoints), uint64_t(c.vocab),
        uint64_t(c.kv_type), c.dsa_per_token, c.gdp_bytes, c.hidden, c.ring_bytes, uint64_t(c.ring_window)};
    id.config = XXH64(layout, sizeof layout, XXH64(c.engine.data(), c.engine.size(), magic));
    return true;
}

// NCX admits a checkpoint only between pictures. Count cell tokens (10)
// rather than all grid tokens: row and end markers are ordinary prompt IDs.
bool keys(const std::vector<int>& ids, const std::vector<NcxImgSig>& imgs,
          std::vector<ConversationImageKey>& out) {
    size_t at = 0;
    for (const auto& pic : imgs) {
        if (!pic.bytes || pic.n_tokens <= 0) return false;
        for (int i = 0; i < pic.n_tokens; ++i) {
            while (at < ids.size() && ids[at] != 10) ++at;
            if (at == ids.size()) return false;
            if (!i) {
                out.push_back({int64_t(at), pic.hash});
                out.push_back({int64_t(at), pic.bytes});
                out.push_back({int64_t(at), uint64_t(pic.n_tokens)});
            }
            ++at;
        }
    }
    return std::find(ids.begin() + at, ids.end(), 10) == ids.end();
}

bool prefix(const NcxCkpt& ck, const NcxParkedConv& p) {
    if (ck.toks.size() < 16 || ck.toks.size() > p.toks.size() ||
        !std::equal(ck.toks.begin(), ck.toks.end(), p.toks.begin()) || ck.imgs.size() > p.imgs.size()) return false;
    for (size_t i = 0; i < ck.imgs.size(); ++i) {
        const auto& a = ck.imgs[i];
        const auto& b = p.imgs[i];
        if (a.hash != b.hash || a.bytes != b.bytes || a.n_tokens != b.n_tokens) return false;
    }
    std::vector<ConversationImageKey> checked;
    return keys(ck.toks, ck.imgs, checked);
}

// Derive all tensor lengths from the loaded layout, never file-supplied
// byte counts. No struct padding, signed overflow or raw bool on disk.
struct Header {
    uint64_t tag, model, config;
    int32_t length, prompt, pics, checks;
    int32_t mtp_pos, mtp_lo, mtp_max, window;
};
static_assert(sizeof(Header) == 56 && sizeof(int) == 4);
struct Boundary { int32_t length, pics, mtp; };
static_assert(sizeof(Boundary) == 12);

struct File {
    FILE* fp;
    size_t total = 0;
    uint64_t checksum = magic;
    bool put(const void* data, size_t n) {
        if (!n) return true;
        if (std::fwrite(data, 1, n, fp) != n) return false;
        total += n;
        checksum = XXH64(data, n, checksum);
        return true;
    }
    bool get(void* data, size_t n) {
        if (!n) return true;
        if (std::fread(data, 1, n, fp) != n) return false;
        total += n;
        checksum = XXH64(data, n, checksum);
        return true;
    }
};

struct Provider {
    using Image = NcxParkedConv;
    using WriteOptions = const NcxDiskConfig*;
    using ReadLimits = const NcxDiskConfig*;
    static constexpr uint64_t format_id = magic;
    static SnapshotIndex index(const Image& p) {
        SnapshotIndex s;
        s.live.ids = p.toks;
        keys(p.toks, p.imgs, s.live.imgs);
        for (const auto& ck : p.ckpts) {
            if (ck.toks.size() == p.toks.size()) continue; // already indexed as live
            auto& cut = s.checkpoints.emplace_back();
            cut.ids = ck.toks;
            keys(ck.toks, ck.imgs, cut.imgs);
        }
        return s;
    }
    static bool matches(const Image& p, const SnapshotIndex& s) { return index(p) == s; }
    static uint64_t resident_bytes(const Image& p) { return p.total_bytes(); }
    static bool valid(const Header& h, const NcxDiskConfig& c) {
        if (h.length < 16 || h.length > c.context || h.prompt <= 0 || h.prompt > h.length ||
            h.pics < 0 || h.pics > h.length || h.checks < 1 || h.checks-1 > c.checkpoints) return false;
        if (!h.window) return h.mtp_pos == 0 && h.mtp_lo == 0 && h.mtp_max == 0;
        return h.window == c.ring_window && h.mtp_pos == h.length-1 && h.mtp_lo >= 0 &&
               h.mtp_max >= h.mtp_lo && h.mtp_max >= h.mtp_pos;
    }
    static uint64_t base_size(const Header& h, const NcxDiskConfig& c) {
        return sizeof(Header) + h.length * (4 + c.dsa_per_token) + uint64_t(h.pics)*20 +
               h.checks * (sizeof(Boundary) + c.gdp_bytes) + (h.window ? c.ring_bytes : 0) + 8;
    }
    static Header header(const Image& p, const SessionFileIdentity& id) {
        return {magic, id.model, id.config, p.saved_len, p.prompt_len, int(p.imgs.size()), int(p.ckpts.size()),
                p.mtp_mpos, p.mtp_mpos_lo, p.mtp_ring_max, p.mtp_w};
    }
    static uint64_t encoded_bytes(const Image& p, const WriteOptions& c) {
        const Header h = header(p, {});
        if (!c || !valid(h, *c) || p.toks.size() != size_t(h.length) ||
            p.dsa_kv.size() != h.length * c->dsa_per_token ||
            p.mtp_ring.size() != (h.window ? c->ring_bytes : 0)) return UINT64_MAX;
        uint64_t n = base_size(h, *c);
        bool end = false;
        for (const auto& ck : p.ckpts) {
            if (!prefix(ck, p) || ck.blob.size() != c->gdp_bytes || (ck.mtp_ok && !h.window) ||
                ck.hprev.size() != (ck.mtp_ok ? c->hidden : 0)) return UINT64_MAX;
            n += ck.hprev.size() * 2;
            end |= ck.toks.size() == p.toks.size() && ck.imgs.size() == p.imgs.size();
        }
        return end ? n : UINT64_MAX;
    }

    static bool write(const std::string& file, const Image& p, const SessionFileIdentity& id, size_t& bytes,
                      std::string& error, const WriteOptions&, SessionStatus* status) {
        error = "cannot publish NCX snapshot";
        SnapshotPublication tx(snapshot_path(file), *status);
        File f{tx.open()};
        if (!f.fp) return false;
        const Header h = header(p, id);
        if (!f.put(&h, sizeof h) || !f.put(p.toks.data(), p.toks.size()*4)) return false;
        for (const auto& img : p.imgs)
            if (!f.put(&img.hash, 8) || !f.put(&img.bytes, 8) || !f.put(&img.n_tokens, 4)) return false;
        for (const auto& ck : p.ckpts) {
            const Boundary cut{int(ck.toks.size()), int(ck.imgs.size()), ck.mtp_ok};
            if (!f.put(&cut, sizeof cut) || !f.put(ck.blob.data(), ck.blob.size()) ||
                !f.put(ck.hprev.data(), ck.hprev.size()*2)) return false;
        }
        if (!f.put(p.dsa_kv.data(), p.dsa_kv.size()) || !f.put(p.mtp_ring.data(), p.mtp_ring.size()) ||
            std::fwrite(&f.checksum, 1, 8, f.fp) != 8 || !tx.commit()) return false;
        bytes = f.total + 8;
        error.clear();
        return true;
    }

    static bool read(const std::string& file, const SessionFileIdentity& id, Image& p, size_t& bytes,
                     std::string& error, const ReadLimits& c, SessionStatus* status) {
        const auto path = snapshot_path(file);
        std::error_code ec;
        error = "invalid NCX snapshot";
        status->error = SessionError::invalid;
        const auto type = fs::symlink_status(path, ec);
        if (!ec && !fs::is_regular_file(type)) return false;
        const auto size = ec ? 0 : fs::file_size(path, ec);
        if (ec) {
            if (ec != std::errc::no_such_file_or_directory) {
                status->error = SessionError::io;
                error = "cannot stat NCX snapshot";
            }
            return false;
        }
        if (size > SIZE_MAX || size > c->gib * 1073741824.0) return false;
#ifdef _WIN32
        File f{_wfopen(path.c_str(), L"rb")};
#else
        File f{std::fopen(path.c_str(), "rb")};
#endif
        if (!f.fp) {
            status->error = SessionError::io;
            error = "cannot open NCX snapshot";
            return false;
        }
        std::unique_ptr<FILE, decltype(&std::fclose)> reader(f.fp, std::fclose);
        if (decode(f, size, id, p, bytes, error, c, status)) return true;
        // Only a clean EOF or invalid contents justify retiring the file.
        if (std::ferror(f.fp)) {
            status->error = SessionError::io;
            error = "cannot read NCX snapshot";
        }
        return false;
    }

    static bool decode(File& f, uint64_t size, const SessionFileIdentity& id, Image& p,
                       size_t& bytes, std::string& error, const ReadLimits& c, SessionStatus* status) {
        Header h;
        if (!f.get(&h, sizeof h) || h.tag != magic || h.model != id.model || h.config != id.config ||
            !valid(h, *c) || base_size(h, *c) > size) return false;
        // Account for the duplicated per-checkpoint tokens in the native
        // host representation even though the file stores each token once.
        const auto room = c->available ? c->available() : double(UINT64_MAX);
        auto fits = [&](uint64_t need) {
            if (room >= need) return true;
            error = "not enough host memory for NCX restore";
            status->error = SessionError::memory;
            return false;
        };
        uint64_t need = size + uint64_t(h.checks)*sizeof(NcxCkpt) + uint64_t(h.pics)*sizeof(NcxImgSig);
        if (!fits(need)) return false;
        p.saved_len = h.length;
        p.prompt_len = h.prompt;
        p.mtp_mpos = h.mtp_pos;
        p.mtp_mpos_lo = h.mtp_lo;
        p.mtp_ring_max = h.mtp_max;
        p.mtp_w = h.window;
        p.toks.resize(h.length);
        if (!f.get(p.toks.data(), p.toks.size()*4)) return false;
        for (int t : p.toks) if (t < 0 || t >= c->vocab) return false;
        p.imgs.resize(h.pics);
        for (auto& img : p.imgs)
            if (!f.get(&img.hash, 8) || !f.get(&img.bytes, 8) || !f.get(&img.n_tokens, 4)) return false;
        p.ckpts.resize(h.checks);
        uint64_t expected = base_size(h, *c);
        for (auto& ck : p.ckpts) {
            Boundary cut;
            if (!f.get(&cut, sizeof cut) || cut.length < 16 || cut.length > h.length ||
                cut.pics < 0 || cut.pics > h.pics || (cut.mtp != 0 && (cut.mtp != 1 || !h.window))) return false;
            if (cut.mtp) expected += 2*c->hidden;
            need += uint64_t(cut.length)*4 + uint64_t(cut.pics)*sizeof(NcxImgSig);
            if (expected > size || !fits(need)) return false;
            ck.toks.assign(p.toks.begin(), p.toks.begin() + cut.length);
            ck.imgs.assign(p.imgs.begin(), p.imgs.begin() + cut.pics);
            ck.mtp_ok = cut.mtp != 0;
            ck.blob.resize(c->gdp_bytes);
            if (ck.mtp_ok) ck.hprev.resize(c->hidden);
            if (!f.get(ck.blob.data(), ck.blob.size()) || !f.get(ck.hprev.data(), ck.hprev.size()*2)) return false;
        }
        if (expected != size) return false;
        p.dsa_kv.resize(c->dsa_per_token * h.length);
        if (h.window) p.mtp_ring.resize(c->ring_bytes);
        uint64_t sum;
        if (!f.get(p.dsa_kv.data(), p.dsa_kv.size()) || !f.get(p.mtp_ring.data(), p.mtp_ring.size()) ||
            std::fread(&sum, 1, 8, f.fp) != 8 || f.checksum != sum || encoded_bytes(p, c) != size) return false;
        status->error = SessionError::none;
        error.clear();
        bytes = size;
        return true;
    }
};
using Store = SnapshotStore<Provider>;
} // namespace

struct NcxConvDisk::Impl {
    NcxDiskConfig cfg;
    SessionFileIdentity id;
    Store store;
};
struct NcxConvDisk::Read::State {
    std::shared_ptr<Impl> owner;
    Store::ReadLease lease;
    // Native NCX GEN has a generation but no selectable decode slot.
    State(std::shared_ptr<Impl> store, uint64_t gen) : owner(std::move(store)), lease({-1, gen, gen}) {}
};
NcxConvDisk::Read::Read() = default;
NcxConvDisk::Read::~Read() = default;
bool NcxConvDisk::Read::commit(uint64_t generation) {
    return state && state->lease.commit({-1, generation, generation});
}
NcxConvDisk::NcxConvDisk() = default;
NcxConvDisk::~NcxConvDisk() { if (impl) impl->store.close(); }
size_t NcxConvDisk::count() const { return impl ? impl->store.size() : 0; }
uint64_t NcxConvDisk::bytes() const { return impl ? impl->store.bytes() : 0; }

bool NcxConvDisk::open(const NcxDiskConfig& c, std::string& error) try {
    if (impl) impl->store.close();
    impl.reset();
    const double cap = c.gib * 1073741824.0;
    if (!(cap >= 1 && cap < double(UINT64_MAX)) || c.directory.empty() || c.model.empty() ||
        !c.dsa_per_token || !c.gdp_bytes || c.context < 16 || c.checkpoints <= 0) {
        error = "invalid NCX disk configuration";
        return false;
    }
    auto s = std::make_shared<Impl>();
    s->cfg = c;
    if (!identity(c, s->id)) {
        error = "cannot identify NCX pack";
        return false;
    }
    // Direct clients without a frontend keep the original configuration.
    // Reject an invalid server identity before inspecting the SSD folder.
    if (const char* frontend = std::getenv("STRATA_SPILL_FRONTEND_SHA256")) {
        if (!valid_split_frontend(frontend)) {
            error = "invalid NCX tokenizer/template fingerprint";
            return false;
        }
        s->id.config = XXH64(frontend, 64, s->id.config);
        // Checkpoints include decoded tokens. Bind the active decode path,
        // not the raw FUSE2 switch (ignored with trunk DP or a peer).
        const int32_t execution[] = {c.tmax, c.pp_max, c.trunk_dp, c.fused_decode};
        s->id.config = XXH64(execution, sizeof execution, s->id.config);
    }
    if (!s->store.open(strata::core::snapshot_path(c.directory), uint64_t(cap), error, nullptr, &s->id)) return false;
    if (!s->store.persistent()) {
        error = "another process owns the NCX cache";
        return false;
    }
    impl = std::move(s);
    return true;
} catch (const std::exception& ex) {
    error = ex.what();
    return false;
}

bool NcxConvDisk::save(const NcxParkedConv& p, std::string& error) try {
    if (!impl) return false;
    error.clear();
    if (impl->store.size()) {
        // The common lookup keeps one token for forward. Probe the full
        // saved boundary before rewriting the same state on shutdown.
        auto probe = p.toks;
        probe.push_back(-1);
        std::vector<ConversationImageKey> sig;
        if (keys(p.toks, p.imgs, sig)) {
            const auto seen = impl->store.best(probe, sig, false);
            if (seen.live && size_t(seen.tokens) == p.toks.size()) {
                auto old = impl->store.find(seen.serial);
                if (old && Provider::matches(p, *old)) return false;
            }
        }
    }
    return impl->store.put(p, impl->id, error, nullptr, &impl->cfg);
} catch (const std::exception& ex) {
    error = ex.what();
    return false;
}

const NcxCkpt* NcxConvDisk::load(const std::vector<int>& tokens, const std::vector<NcxImgSig>& images,
                                 size_t minimum, uint64_t generation, Read& read, std::string& error) try {
    read.state.reset();
    read.parked = {};
    std::vector<ConversationImageKey> sig;
    if (!impl || !keys(tokens, images, sig)) return nullptr;
    const auto best = impl->store.best(tokens, sig, false);
    if (!best.tokens || size_t(best.tokens) < minimum) return nullptr;
    auto state = std::make_unique<Read::State>(impl, generation);
    if (!impl->store.take_serial(best.serial, impl->id, &impl->cfg, read.parked, error, &state->lease)) return nullptr;
    for (const auto& ck : read.parked.ckpts) {
        if (ck.toks.size() != size_t(best.tokens)) continue;
        read.state = std::move(state);
        return &ck;
    }
    return nullptr;
} catch (const std::exception& ex) {
    error = ex.what();
    return nullptr;
}
