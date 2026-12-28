// Synthetic native checkpoints, no accelerator or production cache.
#include "ncx_conv_disk.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
namespace fs = std::filesystem;
namespace {
void frontend(const std::string& value = {}) {
    constexpr auto name = "STRATA_SPILL_FRONTEND_SHA256";
#if defined(_WIN32)
    _putenv_s(name, value.c_str());
#else
    if (value.empty()) unsetenv(name); else setenv(name, value.c_str(), 1);
#endif
}
double room = 1e8;
double available() { return room; }
NcxParkedConv sample(int token, bool mtp = true) {
    NcxParkedConv p;
    p.saved_len = 48;
    p.prompt_len = 32;
    p.toks.assign(p.saved_len, token);
    p.toks[18] = p.toks[19] = 10;
    p.toks[20] = 13;
    p.imgs = {{13, 100, 2}};
    p.dsa_kv.assign(48*12, 23);
    if (mtp) {
        p.mtp_mpos = 47;
        p.mtp_mpos_lo = 32;
        p.mtp_ring_max = 48;
        p.mtp_w = 16;
        p.mtp_ring.assign(160, 33);
    }
    for (int n : {16, 32, 48}) {
        NcxCkpt ck;
        ck.toks.assign(p.toks.begin(), p.toks.begin()+n);
        if (n > 18) ck.imgs = p.imgs;
        ck.blob.assign(128, uint8_t(n));
        ck.mtp_ok = mtp;
        if (mtp) ck.hprev.assign(8, uint16_t(n));
        p.ckpts.push_back(std::move(ck));
    }
    return p;
}
}
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "%d: %s (%s)\n", __LINE__, #cond, why.c_str()); return 1; } } while (0)
int main() {
    frontend();
    const auto root = fs::temp_directory_path() / ("ncx-conv-" + std::to_string(std::random_device{}()));
    std::string why;
    CHECK(fs::create_directory(root));
    struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
    NcxDiskConfig cfg;
    cfg.directory = (root/"cache").string();
    cfg.model = (root/"model").string();
    cfg.vision = (root/"picture").string();
    cfg.draft = (root/"draft").string();
    cfg.engine = "test";
    for (const auto& path : {cfg.model, cfg.vision, cfg.draft}) std::ofstream(path) << path;
    cfg.gib = 3000.0 / 1073741824.0;
    cfg.context = 256;
    cfg.checkpoints = 3;
    cfg.vocab = 300;
    cfg.dsa_per_token = 12;
    cfg.gdp_bytes = 128;
    cfg.hidden = 8;
    cfg.ring_bytes = 160;
    cfg.ring_window = 16;
    cfg.available = available;
    auto p = sample(42);
    auto ids = p.toks;
    ids.push_back(51);
    NcxConvDisk disk;
    CHECK(disk.open(cfg, why) && disk.save(p, why) && disk.count() == 1 && disk.bytes() <= 3000);
    CHECK(disk.open(cfg, why) && disk.count() == 1);
    CHECK(!disk.save(p, why) && why.empty());  // don't rewrite the same boundaries
    NcxConvDisk::Read r;
    const auto* ck = disk.load(ids, p.imgs, 16, 1, r, why);
    CHECK(ck && ck->toks == p.toks && ck->blob == p.ckpts.back().blob && ck->hprev == p.ckpts.back().hprev);
    CHECK(r.parked.mtp_ring == p.mtp_ring && r.parked.dsa_kv == p.dsa_kv && r.parked.mtp_mpos_lo == p.mtp_mpos_lo);
    CHECK(!disk.save(sample(43), why));  // leased file cannot be evicted
    CHECK(!r.commit(2) && !r.commit(1));
#ifndef _WIN32
    // Remove directory search permission for one lookup. Privileged users
    // can still stat the payload, so only assert the failure when observed.
    const auto perms = fs::status(cfg.directory).permissions();
    const auto charged = disk.bytes();
    fs::permissions(cfg.directory, fs::perms::owner_read);
    std::error_code ec;
    (void)fs::symlink_status(fs::path(cfg.directory) / "probe", ec);
    if (ec == std::errc::permission_denied) ck = disk.load(ids, p.imgs, 16, 20, r, why);
    fs::permissions(cfg.directory, perms);
    if (ec == std::errc::permission_denied) {
        CHECK(!ck && disk.count() == 1 && disk.bytes() == charged);
        CHECK(disk.load(ids, p.imgs, 16, 21, r, why) && r.commit(21));
    }
#endif
    CHECK(!disk.load(ids, p.imgs, 49, 3, r, why));
    CHECK(!disk.load(ids, {{14, 100, 2}}, 17, 4, r, why));
    ck = disk.load(ids, {{14, 100, 2}}, 16, 5, r, why);
    CHECK(ck && ck->toks.size() == 16 && ck->imgs.empty() && r.commit(5) && !r.commit(5));
    ids[35]++;
    room = 1;
    CHECK(!disk.load(ids, p.imgs, 16, 6, r, why) && disk.count() == 1);
    room = 1e8;
    ck = disk.load(ids, p.imgs, 16, 7, r, why);
    CHECK(ck && ck->toks.size() == 32 && ck->blob == p.ckpts[1].blob && r.commit(7));
    auto bad = p;
    bad.ckpts[0].blob.pop_back();
    NcxConvDisk invalid;
    auto invalid_cfg = cfg;
    invalid_cfg.directory = (root/"invalid").string();
    CHECK(invalid.open(invalid_cfg, why));
    CHECK(!invalid.save(bad, why) && !why.empty() && invalid.count() == 0);
    bad = p;
    bad.mtp_ring.pop_back();
    CHECK(!invalid.save(bad, why) && !why.empty());
    bad = p;
    bad.dsa_kv.pop_back();
    CHECK(!invalid.save(bad, why) && !why.empty());
    bad = p;
    bad.ckpts[1].imgs[0].bytes++;
    CHECK(!invalid.save(bad, why) && !why.empty());
    auto q = sample(43, false);
    CHECK(disk.save(q, why) && disk.count() == 1 && disk.bytes() <= 3000);
    CHECK(!disk.load(ids, p.imgs, 16, 8, r, why));
    auto tail = q.toks;
    tail.push_back(42);
    ck = disk.load(tail, q.imgs, 16, 9, r, why);
    CHECK(ck && !ck->mtp_ok && ck->hprev.empty() && r.parked.mtp_ring.empty() && r.commit(9));
    for (const auto& f : fs::recursive_directory_iterator(cfg.directory)) if (f.path().extension() == ".session") {
        std::fstream payload(f.path(), std::ios::in | std::ios::out | std::ios::binary);
        payload.seekp(-12, std::ios::end);
        payload.put(0);
    }
    CHECK(!disk.load(tail, q.imgs, 16, 10, r, why) && disk.count() == 0);
    CHECK(disk.save(q, why));
    for (const auto& f : fs::recursive_directory_iterator(cfg.directory))
        if (f.path().extension() == ".session") fs::resize_file(f.path(), 3);
    CHECK(!disk.load(tail, q.imgs, 16, 22, r, why) && disk.count() == 0);
    CHECK(disk.save(p, why));
    cfg.kv_type++;
    CHECK(disk.open(cfg, why) && disk.count() == 0);
    for (const auto& path : {cfg.model, cfg.vision, cfg.draft}) {
        CHECK(disk.save(p, why));
        std::ofstream(path, std::ios::app) << "changed";
        CHECK(disk.open(cfg, why) && disk.count() == 0);
    }
    CHECK(disk.save(p, why) && disk.load(ids, p.imgs, 16, 11, r, why));
    CHECK(disk.open(cfg, why) && !r.commit(11));
    // A failed frontend must not adopt or clean even a compatible folder.
    frontend("invalid");
    const bool rejected = !disk.open(cfg, why);
    frontend();
    // Direct token clients keep their original identity across execution settings.
    cfg.tmax = 32;
    cfg.pp_max = 64;
    cfg.trunk_dp = true;
    CHECK(disk.open(cfg, why) && disk.count() == 1);
    frontend(std::string(64, 'a'));
    const bool isolated = disk.open(cfg, why) && disk.count() == 0;
    if (!rejected || !isolated)
        std::fprintf(stderr, "invalid rejected: %d; separate from direct: %d\n", rejected, isolated);
    CHECK(rejected && isolated);
    CHECK(disk.save(p, why) && disk.open(cfg, why) && disk.count() == 1);
    auto front_prompt = p.toks;
    front_prompt.push_back(51);
    ck = disk.load(front_prompt, p.imgs, 16, 12, r, why);
    CHECK(ck && ck->toks == p.toks && r.commit(12));
    cfg.tmax = 16;
    CHECK(disk.open(cfg, why) && disk.count() == 0);
    CHECK(disk.save(p, why));
    cfg.pp_max = 0;
    CHECK(disk.open(cfg, why) && disk.count() == 0);
    CHECK(disk.save(p, why) && disk.open(cfg, why) && disk.count() == 1);
    cfg.trunk_dp = false;
    CHECK(disk.open(cfg, why) && disk.count() == 0);
    CHECK(disk.save(p, why));
    cfg.fused_decode = true;
    CHECK(disk.open(cfg, why) && disk.count() == 0);
    CHECK(disk.save(p, why) && disk.open(cfg, why) && disk.count() == 1);
    frontend(std::string(64, 'b'));
    CHECK(disk.open(cfg, why) && disk.count() == 0);
    frontend();
    std::puts("ncx_conv_disk_test: ok");
    return 0;
}
