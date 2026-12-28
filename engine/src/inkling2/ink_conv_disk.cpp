// Keep INKCONV1 byte-compatible: the header is the lookup index, and the
// backend owns the opaque checkpoint (ShortConv, SWA, global K/V and draft).
#include "ink_conv_disk.h"
#include "strata/core/snapshot_store.hpp"
#include "strata/core/snapshot_publish.hpp"

#include <cstdlib>

namespace ink2 {
namespace {
namespace fs = std::filesystem;
using namespace strata::core;

struct Image {
    std::vector<int32_t> tokens;
    std::vector<PicSpan> pics;
    std::vector<uint8_t> bytes;
};

// Every word of the digest participates in the comparison, in order. Each
// word shares its picture's start so a prefix includes all of it or none.
std::vector<ConversationImageKey> picture_keys(const std::vector<PicSpan>& pics, size_t n) {
    std::vector<ConversationImageKey> keys;
    keys.reserve(pics.size() * 5);
    for (const auto& p : pics) {
        if (static_cast<size_t>(p.start) >= n) continue;
        keys.push_back({p.start, static_cast<uint64_t>(p.rows)});
        for (size_t i = 0; i < p.digest.size(); i += 8) {
            uint64_t word;
            std::memcpy(&word, p.digest.data() + i, sizeof word);
            keys.push_back({p.start, word});
        }
    }
    return keys;
}

struct Codec {
    std::string identity_;
    uint64_t id_hash_;
    size_t dropped = 0;
    uint64_t cap;
    Codec(const std::string& text, uint64_t bytes)
        : identity_(text), id_hash_(conv_hash64(text.data(), text.size())), cap(bytes) {}

    static constexpr char kMagic[8] = {'I', 'N', 'K', 'C', 'O', 'N', 'V', '1'};

    uint64_t header_bytes(size_t n_tok, size_t n_pic) const {
        return 8 + 4 + 8 + 4 + identity_.size() + 4 + n_tok * 4 + 4 + n_pic * (4 + 4 + 32) + 8 + 8;
    }
    static bool put(FILE* f, const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; }
    static bool get(FILE* f, void* p, size_t n) { return std::fread(p, 1, n, f) == n; }

    bool write_header(FILE* f, const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics, const void* payload, size_t payload_bytes) const {
        const uint32_t ver = 1, idlen = static_cast<uint32_t>(identity_.size()), nt = static_cast<uint32_t>(tokens.size()), np = static_cast<uint32_t>(pics.size());
        const uint64_t plen = payload_bytes, phash = conv_hash64(payload, payload_bytes, id_hash_);
        bool ok = put(f, kMagic, 8) && put(f, &ver, 4) && put(f, &id_hash_, 8) && put(f, &idlen, 4) && put(f, identity_.data(), identity_.size());
        ok = ok && put(f, &nt, 4) && put(f, tokens.data(), tokens.size() * 4) && put(f, &np, 4);
        for (const PicSpan& s : pics) {
            const int32_t a = s.start, b = s.rows;
            ok = ok && put(f, &a, 4) && put(f, &b, 4) && put(f, s.digest.data(), 32);
        }
        return ok && put(f, &plen, 8) && put(f, &phash, 8);
    }

    SessionError decode(const fs::path& path, uint64_t size, Image& image, bool payload) const {
        if (size < header_bytes(1, 0)) return SessionError::invalid;
#ifdef _WIN32
        FILE* f = _wfopen(path.c_str(), L"rb");
#else
        FILE* f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return SessionError::io;
        struct Close { FILE* f; ~Close() { std::fclose(f); } } closer{f};
        const auto failed = [&] { return std::ferror(f) ? SessionError::io : SessionError::invalid; };
        char magic[8];
        uint32_t ver, len, nt, np;
        uint64_t hash, plen, phash;
        if (!get(f, magic, 8) || std::memcmp(magic, kMagic, 8) || !get(f, &ver, 4) || ver != 1 ||
            !get(f, &hash, 8) || hash != id_hash_ || !get(f, &len, 4) || len != identity_.size()) return failed();
        std::string text(len, '\0');
        if ((len && !get(f, text.data(), len)) || text != identity_) return failed();
        if (!get(f, &nt, 4) || !nt || nt > (1u << 26) || header_bytes(nt, 0) > size) return failed();
        image.tokens.resize(nt);
        if (!get(f, image.tokens.data(), size_t(nt) * 4) || !get(f, &np, 4) ||
            np > 4096 || header_bytes(nt, np) > size) return failed();
        image.pics.resize(np);
        int64_t end = 0;
        for (auto& pic : image.pics) {
            if (!get(f, &pic.start, 4) || !get(f, &pic.rows, 4) || !get(f, pic.digest.data(), 32) ||
                pic.start < end || pic.rows <= 0) return failed();
            end = int64_t(pic.start) + pic.rows;
            if (pic.start < int64_t(nt) && end > nt) return SessionError::invalid;
        }
        if (!get(f, &plen, 8) || !get(f, &phash, 8) || plen != size - header_bytes(nt, np) ||
            plen > image.bytes.max_size()) return failed();
        if (payload) {
            image.bytes.resize(size_t(plen));
            if (plen && !get(f, image.bytes.data(), image.bytes.size())) return failed();
            if (conv_hash64(image.bytes.data(), image.bytes.size(), id_hash_) != phash) return SessionError::invalid;
        }
        return SessionError::none;
    }
};

struct InkProvider {
    using Image = ink2::Image;
    using ReadLimits = Codec*;
    struct WriteOptions { const Codec* codec; const void* bytes; size_t n; };
    static constexpr uint64_t format_id = 0x494e4b434f4e5631ull;
    static constexpr const char* index_lock = ".ink-conv.lock";

    static SnapshotIndex index(const Image& img) {
        SnapshotIndex s;
        s.live = {img.tokens, picture_keys(img.pics, img.tokens.size())};
        return s;
    }
    static bool matches(const Image& img, const SnapshotIndex& s) {
        return s.live.ids == img.tokens && s.live.imgs == picture_keys(img.pics, img.tokens.size());
    }
    static bool supersedes(const SnapshotIndex& next, const SnapshotIndex& old) {
        return old.live == next.live || conversation_prefix(old.live, next.live.ids, next.live.imgs) > 0;
    }
    static uint64_t resident_bytes(const Image& img) { return img.bytes.size(); }
    static uint64_t encoded_bytes(const Image& img, const WriteOptions& opt) {
        if (!opt.codec || (opt.n && !opt.bytes) || img.tokens.empty() || img.tokens.size() > (1u << 26) ||
            img.pics.size() > 4096) return UINT64_MAX;
        int64_t end = 0;
        for (const auto& p : img.pics) {
            if (p.start < end || p.rows <= 0) return UINT64_MAX;
            end = int64_t(p.start) + p.rows;
            if (p.start < int64_t(img.tokens.size()) && end > int64_t(img.tokens.size())) return UINT64_MAX;
        }
        const uint64_t header = opt.codec->header_bytes(img.tokens.size(), img.pics.size());
        return opt.n > SIZE_MAX - header ? UINT64_MAX : header + opt.n;
    }
    static bool owns(const fs::path& path) {
        const auto name = snapshot_utf8(path.filename());
        return name.starts_with("conv-") && (name.ends_with(".inc") || name.ends_with(".inc.tmp"));
    }
    // Older files had a hash of only the tokens in their name. Also bind
    // pictures, and allow an older file to stay pinned during replacement.
    static std::string key(const SnapshotIndex& s, uint64_t seed) {
        uint64_t h = conv_hash64(s.live.ids.data(), s.live.ids.size() * 4, seed);
        for (const auto& k : s.live.imgs) {
            h = conv_hash64(&k.start, sizeof k.start, h);
            h = conv_hash64(&k.hash, sizeof k.hash, h);
        }
        char name[32];
        std::snprintf(name, sizeof name, "conv-%016llx", static_cast<unsigned long long>(h));
        return name;
    }
    static std::string filename(const SnapshotIndex& s, const SessionFileIdentity& id, uint64_t serial) {
        return key(s, id.model) + "-" + std::to_string(serial) + ".inc";
    }
    static bool valid_key(const fs::path& path, const SnapshotIndex& s, uint64_t seed) {
        const auto stem = snapshot_utf8(path.stem());
        if (stem.size() == 21) {   // v1 legacy name
            uint64_t h = conv_hash64(s.live.ids.data(), s.live.ids.size() * 4, seed);
            char name[32];
            std::snprintf(name, sizeof name, "conv-%016llx", static_cast<unsigned long long>(h));
            return stem == name;
        }
        return stem.starts_with(key(s, seed) + "-");
    }
    template<class Entry>
    static SessionError read_index(const fs::path& file, Codec* codec, Entry& entry) {
        if (file.extension() == ".tmp") return SessionError::invalid;
        Image image;
        auto result = codec->decode(file, entry.bytes, image, false);
        if (result == SessionError::none) {
            static_cast<SnapshotIndex&>(entry) = index(image);
            if (!valid_key(file, entry, codec->id_hash_)) result = SessionError::invalid;
        }
        if (result == SessionError::invalid) ++codec->dropped;
        return result;
    }
    static bool read(const std::string& file, const SessionFileIdentity& id, Image& image, size_t& bytes,
                     std::string& error, Codec* codec, SessionStatus* status) {
        const auto path = snapshot_path(file);
        std::error_code ec;
        const auto size = fs::is_regular_file(fs::symlink_status(path, ec)) ? fs::file_size(path, ec) : UINT64_MAX;
        if (ec || size > SIZE_MAX || size > codec->cap) {
            status->error = ec && ec != std::errc::no_such_file_or_directory ? SessionError::io : SessionError::invalid;
        } else {
            bytes = static_cast<size_t>(size);
            status->error = codec->decode(path, bytes, image, true);
            if (status->error == SessionError::none && !valid_key(path, index(image), id.model))
                status->error = SessionError::invalid;
        }
        if (status->error == SessionError::none) return true;
        error = status->error == SessionError::invalid ? "damaged conversation file" : "cannot read conversation file";
        return false;
    }

    static bool write(const std::string& file, const Image& image, const SessionFileIdentity&,
                      size_t& bytes, std::string& error, const WriteOptions& opt, SessionStatus* status) {
        SnapshotPublication tx(snapshot_path(file), *status);
        FILE* f = tx.open();
        if (!f) { error = "cannot create the conversation file"; return false; }
        if (!opt.codec->write_header(f, image.tokens, image.pics, opt.bytes, opt.n) ||
            (opt.n && std::fwrite(opt.bytes, 1, opt.n, f) != opt.n) || !tx.commit()) {
            error = "cannot publish the conversation file";
            return false;
        }
        bytes = encoded_bytes(image, opt);
        return true;
    }
};
using Store = SnapshotStore<InkProvider>;
} // namespace

struct ConvDisk::Impl {
    Store store;
    Codec codec;
    SessionFileIdentity id;
    uint64_t written = 0, sequence = 0;
    Impl(const std::string& identity, uint64_t bytes) : codec(identity, bytes) {
        id.model = codec.id_hash_;
        id.config = InkProvider::format_id;
    }
};

struct ConvDisk::Read::State {
    std::shared_ptr<Impl> owner;
    Store::Request request;
    Store::ReadLease lease;
    State(std::shared_ptr<Impl> store, int slot, uint64_t seq)
        : owner(std::move(store)), request{slot, seq, seq}, lease(request) {}
};

ConvDisk::Read::Read() = default;
ConvDisk::Read::~Read() = default;
bool ConvDisk::Read::commit(int slot) {
    if (!state_) return false;
    auto now = state_->request;
    now.slot = slot;
    return state_->lease.commit(now);
}

ConvDisk::ConvDisk() = default;
ConvDisk::~ConvDisk() { close(); }
void ConvDisk::close() {
    if (impl_) impl_->store.close();
    impl_.reset();
}
bool ConvDisk::open(const std::string& dir, uint64_t bytes, const std::string& identity, std::string& err) {
    close();
    // Keep the original INKCONV1 identity for direct clients. Never let
    // a failed server fingerprint start a scan under the wrong identity.
    const char* frontend = std::getenv("STRATA_SPILL_FRONTEND_SHA256");
    if (frontend && !valid_split_frontend(frontend)) {
        err = "invalid Inkling tokenizer/template fingerprint";
        return false;
    }
    auto impl = std::make_shared<Impl>(frontend ? identity + ";frontend=" + frontend : identity, bytes);
    if (!impl->store.open_embedded(strata::core::snapshot_path(dir), bytes, impl->id, &impl->codec, err)) return false;
    impl_ = std::move(impl);
    return true;
}
uint64_t ConvDisk::total_bytes() const { return impl_ ? impl_->store.bytes() : 0; }
size_t ConvDisk::count() const { return impl_ ? impl_->store.size() : 0; }
size_t ConvDisk::dropped() const { return impl_ ? impl_->codec.dropped : 0; }
uint64_t ConvDisk::cap() const { return impl_ ? impl_->store.budget().cap : 0; }
size_t ConvDisk::evicted() const { return impl_ ? impl_->store.evicted() : 0; }
size_t ConvDisk::superseded() const { return impl_ ? impl_->store.superseded() : 0; }
uint64_t ConvDisk::written_bytes() const { return impl_ ? impl_->written : 0; }

bool ConvDisk::save(const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics,
                    const void* payload, size_t payload_bytes, std::string& err) {
    if (!impl_) return false;
    const Image image{tokens, pics, {}};
    const InkProvider::WriteOptions options{&impl_->codec, payload, payload_bytes};
    if (!impl_->store.put(image, impl_->id, err, nullptr, options)) return false;
    impl_->written += InkProvider::encoded_bytes(image, options);
    return true;
}
bool ConvDisk::has(const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics) {
    return impl_ && impl_->store.covered(InkProvider::index({tokens, pics, {}}), true);
}
bool ConvDisk::covered(const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics) {
    return impl_ && impl_->store.covered(InkProvider::index({tokens, pics, {}}), false);
}

bool ConvDisk::load_best(const std::vector<int32_t>& ids, const std::vector<PicSpan>& pics,
                         std::vector<uint8_t>& payload, int& n_prefix, std::string& note,
                         int min_prefix, Read* read, int slot) {
    if (read) read->state_.reset();
    if (!impl_) return false;
    const auto keys = picture_keys(pics, ids.size());
    for (;;) {
        const auto best = impl_->store.best(ids, keys, false);
        if (!best.tokens || best.tokens <= min_prefix) return false;
        if (read) read->state_ = std::make_unique<Read::State>(impl_, slot, ++impl_->sequence);
        Image image;
        if (!impl_->store.take_serial(best.serial, impl_->id, &impl_->codec, image, note,
                                      read ? &read->state_->lease : nullptr)) {
            // Only a corrupt file is discarded. Never retry a busy or memory-
            // constrained restore in a tight loop.
            if (impl_->store.find(best.serial)) return false;
            ++impl_->codec.dropped;
            continue;
        }
        payload = std::move(image.bytes);
        n_prefix = static_cast<int>(best.tokens);
        return true;
    }
}

} // namespace ink2
