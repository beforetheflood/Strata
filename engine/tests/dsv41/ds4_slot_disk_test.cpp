// Native DS4 metadata and publication policy. The synthetic body below is
// opaque to the host index; only the engine can load it onto a device.
#include "ds4_os.hpp"
#include "ds4_slot_disk.hpp"

#include <random>
#include <stdexcept>

using namespace strata::ds4::slots;
namespace sm = strata::ds4::slotmeta;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)

namespace {
struct Temp {
    fs::path root = fs::temp_directory_path() / ("ds4-slots-" + std::to_string(std::random_device{}()));
    Temp() { CHECK(fs::create_directory(root)); }
    ~Temp() { std::error_code ec; fs::remove_all(root, ec); }
};
const Config config{"native-v1", 10000, 6000, 7};
Slot snapshot(std::vector<int32_t> ids, size_t padding = 64) {
    Slot s;
    s.live.ids = std::move(ids);
    s.positions = {1, 2};
    s.data = std::make_shared<std::vector<uint8_t>>();
    const auto append = [&](const void* p, size_t n) {
        auto src = static_cast<const uint8_t*>(p);
        s.data->insert(s.data->end(), src, src+n);
    };
    const uint64_t il = config.identity.size(), nt = s.live.ids.size();
    append(&Provider::format_id, 8);
    append(&il, 8);
    append(config.identity.data(), il);
    append(&nt, 8);
    append(s.live.ids.data(), nt*4);
    s.data->resize(s.data->size() + padding, 11);
    append(&Provider::format_id, 8);
    return s;
}
void legacy(const fs::path& path, const Slot& s) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char*)s.data->data(), s.data->size());
    f.close();
    CHECK(f && sm::write(Provider::sidecar(path), config.identity, s.live.ids, s.data->size(), s.positions));
}
void old_slots() {
    Temp temp;
    const auto root = temp.root;
    auto good = snapshot({1, 2, 3, 4});
    const auto bin = root / "slot-12345-1.bin";
    const auto meta = Provider::sidecar(bin);
    legacy(bin, good);
    auto mismatch = snapshot({5, 6, 7});
    mismatch.live.ids[1] = 9;
    legacy(root / "slot-tokens.bin", mismatch);
    mismatch.live.ids[1] = 6;
    mismatch.data->at(16) ^= 1;
    legacy(root / "slot-model.bin", mismatch);
    legacy(root / "slot-old.bin", good);
    auto now = fs::file_time_type::clock::now();
    fs::last_write_time(root / "slot-old.meta", now - std::chrono::hours(192));
    std::ofstream(root / "slot-orphan.bin");
    std::ofstream(root / "slot-orphan2.meta");
    std::ofstream(root / "slot-interrupted.meta.tmp");
    std::ofstream(root / "unrelated.bin");
    std::string err;
    Disk disk(config, 1024), locked(config, 1024);
    CHECK(disk.open(root, err));
    CHECK(!locked.open(root, err));
    CHECK(disk.store.size() == 1 && disk.store.bytes() == good.data->size());
    CHECK(fs::exists(root / "unrelated.bin"));
    for (auto name : {"slot-model.bin", "slot-model.meta", "slot-tokens.bin", "slot-tokens.meta",
                      "slot-old.bin", "slot-old.meta", "slot-orphan.bin", "slot-orphan2.meta", "slot-interrupted.meta.tmp"})
        CHECK(!fs::exists(root / name));
    size_t len;
    auto serial = disk.pick({1, 2, 3, 4, 5}, 0, len);
    CHECK(serial && len == 4);
    CHECK(disk.pick({1, 2, 9, 1}, 0, len) == serial && len == 2);
    CHECK(!disk.pick({1, 2, 9, 1}, 2, len));
    CHECK(disk.pick({1, 2, 3, 4}, 0, len) == serial && len == 2);
    fs::last_write_time(meta, now - std::chrono::hours(24));
    auto age = fs::last_write_time(meta);
    Store::Request req{2, 101, 3};
    Store::ReadLease lease(req);
    Slot s;
    auto take = [&] { return disk.store.take_serial(serial, disk.id, &disk.cfg, s, err, &lease); };
    CHECK(take() && *s.data == *good.data && s.positions == good.positions);
    disk.store.trim_to(0);
    CHECK(fs::exists(bin) && fs::exists(meta));
    CHECK(!lease.commit({1, 101, 3}));
    CHECK(take());
    lease.cancel();
    CHECK(fs::last_write_time(meta) == age);
    RequestStops in;
    bool cancelled = false;
    CHECK(take());
    in.stop = true;
    CHECK(!in.confirm(false, 0, lease, req, cancelled) && cancelled && !lease.commit(req));
    CHECK(take());
    in.stop_rids.push_back(13);
    CHECK(!in.confirm(true, 13, lease, req, cancelled) && cancelled && !lease.commit(req));
    CHECK(take());
    in.stop_all = true;
    CHECK(!in.confirm(true, 14, lease, req, cancelled) && cancelled && !lease.commit(req));
    CHECK(fs::last_write_time(meta) == age);
    in.stop_all = false;
    CHECK(take() && in.confirm(true, 14, lease, req, cancelled) && !cancelled);
    CHECK(fs::last_write_time(meta) > age && !lease.commit(req));
    in.forget(13);
    CHECK(take() && in.confirm(true, 13, lease, req, cancelled) && !cancelled);
    in.stop = false;
    CHECK(take() && in.confirm(false, 0, lease, req, cancelled) && !cancelled);
    CHECK(take());
    disk.store.clear();
    CHECK(fs::exists(bin) && !lease.commit(req) && !fs::exists(bin) && !fs::exists(meta));
}
void quota() {
    Temp temp;
    std::string err;
    auto a = snapshot({1, 2, 3}), b = snapshot({4, 5, 6}), c = snapshot({7, 8, 9});
    const size_t bytes = a.data->size();
    size_t len;
    {
        Disk disk(config, bytes*2);
        CHECK(disk.open(temp.root, err));
        CHECK(disk.write(a, err) && disk.write(b, err) && disk.store.bytes() == bytes*2);
        const auto serial = disk.pick({1, 2, 3, 4}, 0, len);
        Slot read;
        Store::Request who{0, 1, 1};
        Store::ReadLease lease(who);
        CHECK(disk.store.take_serial(serial, disk.id, &disk.cfg, read, err, &lease) && lease.commit(who));
        CHECK(disk.write(c, err) && disk.store.bytes() == bytes*2);
        CHECK(!disk.pick({4, 5, 6, 7}, 0, len));
    }
    {
        Disk disk(config, bytes*2);
        CHECK(disk.open(temp.root, err));
        CHECK(disk.pick({1, 2, 3, 4}, 0, len) && disk.pick({7, 8, 9, 10}, 0, len));
        auto big = snapshot({2, 3, 4}, 512);
        CHECK(disk.write(big, err));
        CHECK(disk.store.size() == 1 && disk.store.bytes() == big.data->size());
        big.live.ids[0] = 77;
        CHECK(!disk.write(big, err) && disk.store.size() == 1);
    }
    Disk disk(config, bytes*2);
    CHECK(disk.open(temp.root, err) && !disk.store.bytes() && !disk.store.size());
    for (const auto& f : fs::directory_iterator(temp.root))
        CHECK(f.path().extension() != ".meta" && f.path().extension() != ".bin");
}
void pictures() {
    using strata::ds4::SlotPicture;
    Temp temp;
    std::string err;
    Config cfg = config;
    cfg.image_token = 9;
    std::vector<uint8_t> rgb(12, 32);
    SlotPicture first{2, 3, picture_digest(2, 2, rgb)};
    CHECK(first.digest != picture_digest(1, 4, rgb));
    rgb.back()++;
    SlotPicture second{6, 2, picture_digest(2, 2, rgb)};
    CHECK(first.digest != second.digest);
    auto a = snapshot({1, 2, 9, 9, 9, 3, 9, 9, 4});
    a.positions = {2, 5, 6, 8};
    {
        Disk disk(cfg, 1024);
        CHECK(disk.open(temp.root, err));
        CHECK(!disk.write(a, err)); // missing identities
        a.pictures = {second, first};
        CHECK(!disk.write(a, err));
        a.pictures = {first, second};
        a.pictures[0].digest = {};
        CHECK(!disk.write(a, err));
        a.pictures[0] = first;
        a.pictures[0].len = UINT64_MAX;
        CHECK(!disk.write(a, err));
        a.pictures[0] = first;
        a.positions.push_back(4);
        CHECK(!disk.write(a, err)); // checkpoint inside a picture
        a.positions.pop_back();
        CHECK(disk.write(a, err));
    }
    fs::path meta;
    for (auto& f : fs::directory_iterator(temp.root)) if (Provider::owns(f.path())) meta = Provider::sidecar(f.path());
    std::vector<int32_t> tokens;
    std::vector<int64_t> positions;
    uint64_t bytes;
    {
        std::ifstream input(meta, std::ios::binary);
        CHECK(input && !sm::read(input, cfg.identity, cfg.context, tokens, bytes, positions)); // text-only reader
    }
    const std::vector<int> prompt{1, 2, 9, 9, 9, 3, 9, 9, 4, 5};
    size_t len;
    first.len = second.len = 0; // no encoding on a replay
    Disk disk(cfg, 1024);
    CHECK(disk.open(temp.root, err));
    auto serial = disk.pick(prompt, 0, len, {first, second});
    CHECK(serial && len == 9);
    CHECK(disk.pick(prompt, 0, len, {first}) == serial && len == 6);
    CHECK(disk.pick(prompt, 0, len) == serial && len == 2);
    CHECK(!disk.pick(prompt, 2, len));
    SlotPicture changed = second;
    changed.digest.back() ^= 1;
    CHECK(disk.pick(prompt, 0, len, {first, changed}) == serial && len == 6);
    CHECK(disk.pick({1, 2, 9, 9, 4}, 0, len, {first}) == serial && len == 2);
    CHECK(disk.pick({1, 2, 9, 9, 9, 3, 9, 9, 7}, 0, len, {first, second}) == serial && len == 8);
    Slot restored;
    CHECK(disk.store.take_serial(serial, disk.id, &disk.cfg, restored, err));
    CHECK(restored.pictures == a.pictures && restored.live == a.live);
    {
        std::fstream f(meta, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(f.seekp(-17, std::ios::end).put(char(changed.digest.back())));
    }
    CHECK(!disk.store.take_serial(serial, disk.id, &disk.cfg, restored, err));
    CHECK(!disk.store.size() && !fs::exists(meta));
}
namespace os = strata::ds4::os;
struct HostPack {
    std::vector<fs::path> files;
    std::vector<os::fd_t> fds;
    mutable size_t bytes = 0;
    bool readable = true;
    explicit HostPack(std::vector<fs::path> paths) : files(std::move(paths)) {
        for (const auto& p : files) fds.push_back(os::open_ro(strata::core::snapshot_utf8(p)));
    }
    ~HostPack() { for (auto f : fds) os::close_fd(f); }
    bool read_at(int i, uint64_t off, uint64_t n, void* out) const {
        bytes += n;
        return readable && os::pread_full(fds.at(i), out, n, off);
    }
};
void managed_slots() {
    const std::string digest(64, 'a'), changed(64, 'b');
    Config native = config;
    CHECK(native.bind_frontend(nullptr, {}) && native.index_identity() == native.identity);
    CHECK(!native.bind_frontend("", " experts=6"));
    CHECK(!native.bind_frontend(std::string(64, 'x').c_str(), " experts=6"));
    CHECK(!native.bind_frontend(digest.c_str(), {}));
    auto a = snapshot({11, 12, 13});
    Config managed = config;
    CHECK(managed.bind_frontend(digest.c_str(), " experts=6") && managed.identity == native.identity);
    Config other = config, runtime = config;
    CHECK(other.bind_frontend(changed.c_str(), " experts=6"));
    CHECK(runtime.bind_frontend(digest.c_str(), " experts=5"));
    auto reopen = [&](const Config& writer, const Config& reader, bool hit) {
        Temp temp;
        std::string err;
        {
            Disk disk(writer, 1024);
            CHECK(disk.open(temp.root, err) && disk.write(a, err));
        }
        Disk disk(reader, 1024);
        CHECK(disk.open(temp.root, err));
        size_t len = 0;
        auto serial = disk.pick({11, 12, 13, 14}, 0, len);
        CHECK(bool(serial) == hit);
        if (hit) {
            Slot out;
            CHECK(disk.store.take_serial(serial, disk.id, &disk.cfg, out, err));
            CHECK(out.data && *out.data == *a.data); // native slot bytes are unchanged
        } else {
            CHECK(disk.cfg.refused == 1 && !disk.store.size());
        }
    };
    reopen(managed, managed, true);
    reopen(managed, other, false);
    reopen(managed, runtime, false);
    reopen(managed, native, false);
    reopen(native, managed, false);
    reopen(native, native, true);

    // Replacing either component in place leaves the old name + size unchanged.
    Temp temp;
    const auto model = temp.root / "model.gguf", engram = temp.root / "engram.gguf";
    std::ofstream(model, std::ios::binary) << std::string(1536 << 10, 'M');
    std::ofstream(engram, std::ios::binary) << std::string(3 << 20, 'E');
    auto bound = [&] {
        HostPack pk({model, engram});
        Config cfg = config;
        const auto sample = os::slot_weight_digest(pk);
        CHECK(!sample.empty() && pk.bytes == (1536 + 2048) * 1024);
        CHECK(cfg.bind_frontend(digest.c_str(), " experts=6 weights=" + sample));
        CHECK(cfg.identity == config.identity);
        pk.readable = false;
        CHECK(os::slot_weight_digest(pk).empty());
        return cfg;
    };
    auto original = bound();
    reopen(original, bound(), true);
    CHECK(std::fstream(model, std::ios::binary | std::ios::in | std::ios::out).put('X'));
    auto new_model = bound();
    reopen(original, new_model, false);
    CHECK(std::fstream(engram, std::ios::binary | std::ios::in | std::ios::out).seekp(-1, std::ios::end).put('Y'));
    reopen(new_model, bound(), false);
}
#if !defined(_WIN32)
// Fail after both native files exist, with unlink unavailable until the test
// restores write access. Use a deterministic clock to exercise name reuse.
struct DelayedCleanup : Provider {
    static inline bool refuse = false;
    static inline bool before_rename = false;
    static std::string filename(const Index&, const SessionFileIdentity&, uint64_t serial) {
        return "slot-v3-12345-" + std::to_string(serial) + ".bin";
    }
    static bool write(const std::string& path, const Image& s, const SessionFileIdentity& id, size_t& bytes,
                      std::string& error, const WriteOptions& cfg, SessionStatus* status) {
        if (!Provider::write(path, s, id, bytes, error, cfg, status)) return false;
        if (!refuse) return true;
        if (before_rename) {
            const auto meta = sidecar(strata::core::snapshot_path(path));
            auto tmp = meta;
            tmp += ".tmp";
            fs::rename(meta, tmp);
            status->sidecar_published = false;
            status->unremoved_temp = strata::core::snapshot_utf8(tmp.filename());
        }
        fs::permissions(strata::core::snapshot_path(path).parent_path(), fs::perms::owner_write, fs::perm_options::remove);
        return false;
    }
};
void inaccessible_index(bool adopt) {
    if (::geteuid() == 0) return;
    Temp temp;
    std::string err;
    auto a = snapshot({11, 12, 13});
    Disk disk(config, 1024);
    CHECK(disk.open(temp.root, err) && disk.write(a, err));
    fs::path bin;
    for (const auto& f : fs::directory_iterator(temp.root)) if (Provider::owns(f.path())) bin = f.path();
    CHECK(!bin.empty());
    const auto meta = Provider::sidecar(bin);
    size_t len;
    Slot out;
    const auto take = [&] {
        const auto serial = disk.pick({11, 12, 13, 14}, 0, len);
        return serial && disk.store.take_serial(serial, disk.id, &disk.cfg, out, err);
    };
    if (adopt) disk.store.close();
    fs::permissions(meta, fs::perms::none);
    CHECK(!(adopt ? disk.open(temp.root, err) : take()));
    CHECK(fs::exists(bin) && fs::exists(meta) && !disk.cfg.refused);
    fs::permissions(meta, fs::perms::owner_read | fs::perms::owner_write);
    if (adopt) CHECK(disk.open(temp.root, err));
    CHECK(take() && *out.data == *a.data);
}
void retry_sidecar(bool rollback, bool reopen, bool before_rename = false) {
    if (::geteuid() == 0) return; // root can unlink in a read-only directory
    Temp temp;
    Config cfg = config;
    std::string err;
    const SessionFileIdentity id{Provider::format_id};
    strata::core::SnapshotStore<DelayedCleanup> store;
    CHECK(store.open_embedded(temp.root, UINT64_MAX, id, &cfg, err));
    auto a = snapshot({1, 2, 3}), b = snapshot({4, 5, 6}), c = snapshot({7, 8, 9});
    const auto bin = temp.root / "slot-v3-12345-1.bin";
    auto meta = Provider::sidecar(bin);
    if (before_rename) meta += ".tmp";
    DelayedCleanup::refuse = rollback;
    DelayedCleanup::before_rename = before_rename;
    bool wrote = store.put(a, id, err, nullptr, &cfg);
    DelayedCleanup::refuse = false;
    if (!rollback) {
        fs::permissions(temp.root, fs::perms::owner_write, fs::perm_options::remove);
        store.clear();
    }
    fs::permissions(temp.root, fs::perms::owner_write, fs::perm_options::add);
    CHECK(wrote != rollback && !store.size() && !store.budget().reserved);
    CHECK(fs::exists(bin) && fs::exists(meta) && store.bytes() == a.data->size());
    if (reopen) {
        // The lock is released only at close. A later owner may reuse
        // serial 1; the previous owner's pending deletes must not survive.
        store.close();
        CHECK(fs::remove(bin) && fs::remove(meta));
        decltype(store) next;
        CHECK(next.open_embedded(temp.root, UINT64_MAX, id, &cfg, err));
        CHECK(next.put(b, id, err, nullptr, &cfg));
        next.close();
        CHECK(store.open_embedded(temp.root, UINT64_MAX, id, &cfg, err));
    } else {
        CHECK(store.put(b, id, err, nullptr, &cfg));
    }
    CHECK(store.size() == 1 && store.bytes() == b.data->size());
    CHECK(fs::exists(bin) == reopen);
    CHECK(fs::exists(meta) == reopen);
    if (reopen) {
        CHECK(store.put(c, id, err, nullptr, &cfg));
        Slot read;
        CHECK(store.take_serial(1, id, &cfg, read, err) && *read.data == *b.data);
    }
}
#endif
void damage(bool truncate_index) {
    Temp temp;
    std::string err;
    auto a = snapshot({11, 12, 13});
    {
        Disk disk(config, 1024);
        CHECK(disk.open(temp.root, err) && disk.write(a, err));
    }
    fs::path bin;
    for (auto& f : fs::directory_iterator(temp.root)) if (Provider::owns(f.path())) bin = f.path();
    CHECK(!bin.empty());
    if (!truncate_index) {
        std::fstream f(bin, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(f.seekp(-9, std::ios::end).put('!'));
    }
    Disk disk(config, 1024);
    CHECK(disk.open(temp.root, err));
    size_t len;
    auto serial = disk.pick({11, 12, 13, 14}, 0, len);
    if (truncate_index) fs::resize_file(Provider::sidecar(bin), 3);
    Slot out;
    CHECK(serial && !disk.store.take_serial(serial, disk.id, &disk.cfg, out, err));
    CHECK(!fs::exists(bin) && !fs::exists(Provider::sidecar(bin)) && !disk.store.size());
}
} // namespace

int main() {
    CHECK(sm::close_order({0, 0}).empty());
    CHECK(sm::close_order({10, 0, 4, 15}) == std::vector<int>({2, 0, 3}));
    CHECK(sm::close_order({1, 8}) == std::vector<int>({0, 1}));
    old_slots();
    managed_slots();
    quota();
    pictures();
    damage(false);
    damage(true);
#if !defined(_WIN32)
    inaccessible_index(true);
    inaccessible_index(false);
    retry_sidecar(false, true);
    retry_sidecar(true, false);
    retry_sidecar(true, false, true);
    retry_sidecar(false, false);
#endif
    std::puts("ds4_slot_disk_test: ok");
}
