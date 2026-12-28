#pragma once
// DS4 owns the slot bytes, checkpoint positions and .meta format. Let the
// shared store own files, publication, accounting and read leases.
#include "ds4_slotmeta.hpp"
#include "strata/core/sha256.hpp"
#include "strata/core/snapshot_store.hpp"
#include <atomic>
#include <mutex>
#define XXH_INLINE_ALL
#include "../../third_party/zstd-dec/common/xxhash.h"
#undef XXH_INLINE_ALL

namespace strata::ds4::slots {
namespace fs = std::filesystem;
using core::SessionError;
using core::SessionFileIdentity;
using core::SessionStatus;

struct Config {
    std::string identity;
    int64_t context;
    int vocab;
    double days;
    int image_token = -1;
    size_t refused = 0;
    // The .bin and the engine's slot_load still match the native identity.
    // Only the persistent index needs the frontend and resolved runtime.
    std::string managed_identity{};
    bool bind_frontend(const char* digest, const std::string& runtime) {
        if (!digest) return true;
        if (!core::valid_split_frontend(digest) || runtime.empty()) return false;
        managed_identity = identity + " frontend=" + digest + runtime;
        return true;
    }
    const std::string& index_identity() const { return managed_identity.empty() ? identity : managed_identity; }
};

inline std::array<uint8_t, 32> picture_digest(int32_t width, int32_t height, const std::vector<uint8_t>& rgb) {
    core::Sha256 h;
    const int32_t shape[] = {width, height};
    h.update(reinterpret_cast<const uint8_t*>(shape), sizeof(shape));
    h.update(rgb.data(), rgb.size());
    return h.finish();
}

struct Index : core::SnapshotIndex {
    std::vector<int64_t> positions; // one token chain plus native offsets
    std::vector<SlotPicture> pictures;

    bool validate_pictures(int token) {
        if (!slot_pictures_valid(pictures, live.ids, token)) return false;
        size_t rows = 0;
        live.imgs.clear();
        for (const auto& p : pictures) {
            rows += p.len;
            for (int64_t c : positions) if (c > p.start && uint64_t(c - p.start) < p.len) return false;
            // Compact key for supersession. Restore selection always compares
            // the entire digest; equality of token ids alone is insufficient.
            uint64_t key;
            std::memcpy(&key, p.digest.data(), sizeof(key));
            live.imgs.push_back({p.start, key});
        }
        // An image marker without its recorded span is not a text slot.
        return token < 0 || rows == size_t(std::count(live.ids.begin(), live.ids.end(), token));
    }
    slotmeta::Cand candidate(const std::vector<SlotPicture>& want) const {
        size_t i = 0;
        while (i < pictures.size() && i < want.size() &&
               pictures[i].start == want[i].start && pictures[i].digest == want[i].digest) ++i;
        const size_t held = i < pictures.size() ? size_t(pictures[i].start) : SIZE_MAX;
        const size_t asked = i < want.size() ? size_t(want[i].start) : SIZE_MAX;
        return {&live.ids, &positions, std::min(held, asked)};
    }
};

struct Slot : Index {
    std::shared_ptr<std::vector<uint8_t>> data;
    uint64_t used = 0;
};

struct Provider {
    using Image = Slot;
    using ReadLimits = Config*;
    using WriteOptions = const Config*;
    static constexpr uint64_t format_id = 0x31544f4c53345344ull; // DS4SLOT1
    static constexpr const char* index_lock = ".ds4-slots.lock";

    static Index index(const Image& s) { return s; }
    static bool matches(const Image& s, const Index& e) {
        return s.live == e.live && s.positions == e.positions && s.pictures == e.pictures;
    }
    static bool supersedes(const core::SnapshotIndex& next, const core::SnapshotIndex& old) {
        return old.live == next.live || core::conversation_prefix(old.live, next.live.ids, next.live.imgs) > 0;
    }
    static uint64_t resident_bytes(const Image& s) { return s.data->size(); }
    static uint64_t encoded_bytes(const Image& s, const WriteOptions& cfg) {
        if (!cfg || !s.data || !valid_header(s.data->data(), s.data->size(), *cfg, s.live.ids)) return UINT64_MAX;
        return s.data->size();
    }

    static bool owns(const fs::path& p) {
        return p.extension() == ".bin" && p.filename().native().starts_with(fs::path("slot-").native());
    }
    static fs::path sidecar(fs::path p) { return p.replace_extension(".meta"); }
    static std::string filename(const core::SnapshotIndex&, const SessionFileIdentity&, uint64_t serial) {
        const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        return "slot-v3-" + std::to_string(stamp) + "-" + std::to_string(serial) + ".bin";
    }
    static uint64_t checksum(const Image& s) {
        auto h = XXH64(s.positions.data(), s.positions.size() * sizeof(int64_t), format_id);
        for (const auto& p : s.pictures) {
            h = XXH64(&p.start, 8, h);
            h = XXH64(&p.len, 8, h);
            h = XXH64(p.digest.data(), p.digest.size(), h);
        }
        return XXH64(s.data->data(), s.data->size(), h);
    }

    // Old slots have no payload checksum. At a minimum, never trust an
    // index for a different model, position or sequence of actual tokens.
    static bool valid_header(const uint8_t* data, size_t size, const Config& cfg, const std::vector<int32_t>& ids) {
        if (ids.empty() || ids.size() > uint64_t(cfg.context) || size < 32 + cfg.identity.size() + ids.size()*4) return false;
        const uint64_t il = cfg.identity.size(), n = ids.size();
        return !std::memcmp(data, &format_id, 8) && !std::memcmp(data + 8, &il, 8) &&
               !std::memcmp(data + 16, cfg.identity.data(), il) && !std::memcmp(data + 16 + il, &n, 8) &&
               !std::memcmp(data + 24 + il, ids.data(), n*4) && !std::memcmp(data + size - 8, &format_id, 8);
    }
    static SessionError file_error(std::error_code ec) {
        return ec && ec != std::errc::no_such_file_or_directory ? SessionError::io : SessionError::invalid;
    }
    static SessionError metadata(const fs::path& file, const Config& cfg, Index& e, uint64_t& bytes, uint64_t& sum, bool& checked) {
        std::error_code ec;
        const auto meta = sidecar(file);
        checked = file.filename().native().starts_with(fs::path("slot-v3-").native());
        if (!fs::is_regular_file(fs::symlink_status(meta, ec)) || !fs::is_regular_file(fs::symlink_status(file, ec)))
            return file_error(ec);
        std::ifstream in(meta, std::ios::binary);
        if (!in) return SessionError::io;
        const bool valid = slotmeta::read(in, cfg.index_identity(), cfg.context, e.live.ids, bytes, e.positions,
                                          checked ? &sum : nullptr, &e.pictures);
        // Only invalid entries are unlinked. A short EOF is damage; a failed read (even the final peek) is not.
        if (in.bad()) return SessionError::io;
        if (!valid || bytes < 32 + cfg.identity.size() + e.live.ids.size()*4 || bytes > SIZE_MAX)
            return SessionError::invalid;
        if (fs::file_size(file, ec) != bytes || ec) return file_error(ec);
        for (int t : e.live.ids) if (t < 0 || t >= cfg.vocab) return SessionError::invalid;
        return e.validate_pictures(cfg.image_token) ? SessionError::none : SessionError::invalid;
    }
    template<class Entry>
    static SessionError read_index(const fs::path& file, Config* cfg, Entry& e) {
        const auto reject = [&]() { ++cfg->refused; return SessionError::invalid; };
        std::error_code ec;
        const auto stamp = fs::last_write_time(sidecar(file), ec);
        if (ec && file_error(ec) == SessionError::io) return SessionError::io;
        if (ec || std::chrono::duration<double>(fs::file_time_type::clock::now() - stamp).count() > cfg->days * 86400.0)
            return reject();
        uint64_t bytes, sum;
        bool checked;
        const auto result = metadata(file, *cfg, e, bytes, sum, checked);
        if (result == SessionError::io) return result;
        if (result != SessionError::none || bytes != e.bytes) return reject();
        // Validate just the prefix and trailer at adoption. The full checksum
        // is paid on demand, not for the entire cache at every engine start.
        std::ifstream f(file, std::ios::binary);
        if (!f) return SessionError::io;
        const size_t n = 24 + cfg->identity.size() + e.live.ids.size()*4;
        std::vector<uint8_t> header(n+8);
        if (!f.read((char*)header.data(), n) || !f.seekg(-8, std::ios::end).read((char*)header.data()+n, 8))
            return SessionError::io;
        if (!valid_header(header.data(), header.size(), *cfg, e.live.ids)) return reject();
        return SessionError::none;
    }

    static bool read(const std::string& path, const SessionFileIdentity&, Image& s, size_t& bytes,
                     std::string& error, Config* cfg, SessionStatus* status) {
        const auto file = core::snapshot_path(path);
        uint64_t n, sum;
        bool checked;
        status->error = metadata(file, *cfg, s, n, sum, checked);
        if (status->error != SessionError::none) {
            error = status->error == SessionError::io ? "reading the slot's index failed" : "the slot's index no longer matches";
            return false;
        }
        std::ifstream in(file, std::ios::binary);
        s.data = std::make_shared<std::vector<uint8_t>>(n);
        if (!in.read((char*)s.data->data(), n)) {
            status->error = SessionError::io;
            error = "reading the slot failed";
            return false;
        }
        if (!valid_header(s.data->data(), n, *cfg, s.live.ids) || (checked && checksum(s) != sum)) {
            status->error = SessionError::invalid;
            error = "the slot is damaged";
            return false;
        }
        bytes = n;
        error.clear();
        status->error = SessionError::none;
        return true;
    }
    static bool write(const std::string& path, const Image& s, const SessionFileIdentity&, size_t& bytes,
                      std::string& error, const WriteOptions& cfg, SessionStatus* status) {
        const auto file = core::snapshot_path(path);
        error = "publishing the slot failed";
        core::SnapshotPublication tx(file, *status);
        auto* f = tx.open();
        if (!f || std::fwrite(s.data->data(), 1, s.data->size(), f) != s.data->size() || !tx.commit()) return false;
        bytes = s.data->size();
        const auto sum = checksum(s);
        if (!slotmeta::write(sidecar(file), cfg->index_identity(), s.live.ids, bytes, s.positions, &sum, s.pictures, status))
            return false;
        error.clear();
        return true;
    }
};
using Store = core::SnapshotStore<Provider>;

// The stdin thread records STOP under mu. Keep its ordering with the
// acknowledgement, without holding up stdin during disk or device I/O.
struct RequestStops {
    std::mutex mu;
    std::atomic<bool> stop{false};
    // --parallel: `STOP <rid>` ends that request alone (stop_rids), a bare STOP, QUIT or the input's end all of them
    std::vector<long long> stop_rids;
    std::atomic<bool> stop_all{false};
    bool stopped(long long rid) {
        if (stop_all.load()) return true;
        std::lock_guard<std::mutex> lk(mu);
        return stopped_locked(rid);
    }
    bool stopped_locked(long long rid) const {
        return stop_all.load() || std::find(stop_rids.begin(), stop_rids.end(), rid) != stop_rids.end();
    }
    void forget(long long rid) {   // (the request is over: a late STOP of it changes nothing)
        std::lock_guard<std::mutex> lk(mu);
        stop_rids.erase(std::remove(stop_rids.begin(), stop_rids.end(), rid), stop_rids.end());
    }
    bool confirm(bool multi, long long rid, Store::ReadLease& lease, Store::Request now, bool& cancelled) {
        std::lock_guard<std::mutex> lk(mu);
        cancelled = multi ? stopped_locked(rid) : stop.load();
        if (!cancelled) return lease.commit(now);
        lease.cancel();
        return false;
    }
};

struct Disk {
    Config cfg;
    uint64_t budget;
    Store store;
    SessionFileIdentity id{Provider::format_id};
    Disk(Config c, uint64_t cap) : cfg(std::move(c)), budget(cap) {}
    bool open(const fs::path& root, std::string& error) {
        // The native DS4 limit is soft and applies after a successful write.
        // On restart even the newest conversation must fit that limit.
        if (!store.open_embedded(root, UINT64_MAX, id, &cfg, error)) return false;
        std::error_code ec;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const auto p = it->path();
            std::error_code err;
            if (!p.filename().native().starts_with(fs::path("slot-").native()) ||
                !fs::is_regular_file(it->symlink_status(err))) continue;
            if (p.extension() == ".tmp" && (p.stem().extension() == ".bin" || p.stem().extension() == ".meta"))
                fs::remove(p, err);
            if (p.extension() == ".meta") {
                auto bin = p;
                bin.replace_extension(".bin");
                if (fs::symlink_status(bin, err).type() == fs::file_type::not_found) fs::remove(p, err);
            }
        }
        store.trim_to(budget);
        return true;
    }
    bool write(Slot& slot, std::string& error) {
        if (!slot.validate_pictures(cfg.image_token)) {
            error = "the picture spans do not match the saved conversation";
            return false;
        }
        uint64_t serial;
        if (!store.put(slot, id, error, &serial, &cfg)) return false;
        store.trim_to(budget, serial);
        return true;
    }
    uint64_t pick(const std::vector<int>& prompt, size_t floor, size_t& len,
                  const std::vector<SlotPicture>& pictures = {}) const {
        uint64_t serial = 0;
        store.inspect_embedded([&](const auto& entries) {
            std::vector<slotmeta::Cand> candidates;
            for (const auto& e : entries) {
                auto c = e.candidate(pictures);
                if (!e.compatible || e.readers) c.limit = 0;
                candidates.push_back(c);
            }
            const auto chosen = slotmeta::pick(candidates, prompt, floor, &len);
            if (chosen != SIZE_MAX && entries[chosen].compatible) serial = entries[chosen].serial;
        });
        return serial;
    }
};
} // namespace strata::ds4::slots
