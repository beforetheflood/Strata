#include "hy4_snapshot.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {
using namespace hy4;
using Bytes = std::vector<uint8_t>;
namespace fs = std::filesystem;
void check(bool ok, const char* label) {
    if (!ok) throw std::runtime_error(label);
}

void frontend(const char* key) {
    constexpr auto name = "STRATA_SPILL_FRONTEND_SHA256";
#ifdef _WIN32
    check(_putenv_s(name, key ? key : "") == 0, "set frontend");
#else
    check((key ? setenv(name, key, 1) : unsetenv(name)) == 0, "set frontend");
#endif
}

void run(const fs::path& root, int width) {
    RingLayout layout{3, 660, 512, width, 1024, 5};
    constexpr int n = 750, ck = 392;
    check(layout.start_for(n - 116, n, n) == n - 116 &&
          layout.start_for(n - 117, n, n) < 0, "SWA rewind bound");

    Bytes ring1(layout.ring_bytes(), 1), ring2(layout.ring_bytes(), 2);
    Bytes kv(n * width, 3), ivg(n * 512, 4), pool((n / 4 + 1) * 256, 5);
    Bytes checkpoint(layout.checkpoint_bytes(), 6), staging(std::max(kv.size(),ring1.size()));
    std::fill_n(checkpoint.begin(), layout.ring_bytes(), 7);
    RingBuffers b{{{ring1.data(), nullptr, nullptr}, {kv.data(), ivg.data(), pool.data()},
                   {ring2.data(), nullptr, nullptr}}, checkpoint.data(), staging.data(), [](void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); }};
    const auto dir = root / std::to_string(width);
    fs::create_directory(dir);
    const auto model = dir/"synthetic-model";
    std::ofstream(model) << "test";
    std::ofstream(dir/"old.h4cc") << "H4CC0001";
    std::ofstream(dir/"user.tmp") << "unrelated";
    std::ofstream(dir/"h4cc2-1.h4cc.tmp") << "interrupted write";
    std::atomic<bool> stop{false};
    auto open = [&](uint64_t cap = 1ull << 30, const char* runtime = "host") {
        auto result = RingStore::open(layout, dir.string(), cap, {model.string()}, runtime, stop);
        check(bool(result), "open");
        return result;
    };
    frontend(nullptr);
    auto disk = open();
    check(!fs::exists(dir/"h4cc2-1.h4cc.tmp"), "stale temporary");
    std::vector<int32_t> ids(n, 38);
    RingStore::Pictures images{picture_key(5, 6, 64, 64, false, {1,2,3})};
    std::string err;
    check(disk->save(b, ids, images, n, ck, err), "capture");
    const auto budget = disk->used();
    check(disk->count() == 1 && budget > kv.size(), "account bytes");
    disk.reset();
    disk = open(budget);
    check(disk->used()==budget, "restart");
    auto next = ids;
    next.push_back(32);
    auto wrong = images;
    wrong[0] = picture_key(5, 6, 64, 64, false, {3,2,1});
    check(!disk->pin(next, wrong, 0).start && !disk->pin(next, {}, 0).start, "wrong/missing picture");
    check(!disk->pin(next, images, n).start, "native cost threshold");
#ifdef __linux__
    // Make the pinned stream fail on its next refill, without touching the snapshot's bytes.
    if (fs::is_directory("/proc/self/fd")) {
        check(disk->pin(next, images, 0).start == n, "pin for failed read");
        const auto file = fs::canonical(dir/"h4cc2-1.h4cc");
        const auto stamp = fs::last_write_time(file);
        for (const auto& fd : fs::directory_iterator("/proc/self/fd")) {
            std::error_code ec;
            if (fs::read_symlink(fd.path(), ec) != file) continue;
            const int stream = std::stoi(fd.path().filename().string());
            const int deny = ::open(file.c_str(), O_WRONLY);
            check(deny >= 0 && ::dup2(deny, stream) == stream, "inject read error");
            ::close(deny);
            break;
        }
        check(!disk->load(b), "I/O error must not hit");
        check(disk->count() == 1 && disk->used() == budget && fs::last_write_time(file) == stamp,
              "retain snapshot and recency after I/O error");
    }
#endif
    check(disk->pin(next, images, 0).start == n, "live selected");
    auto other = ids;
    ++other[0];
    check(!disk->save(b, other, images, n, ck, err), "pin survives eviction pressure");
    auto clear = [&] {
        for (auto* v : {&kv,&ivg,&pool,&ring1,&ring2}) std::fill(v->begin(),v->end(),0);
    };
    clear();
    check(disk->load(b) && ring1.back()==1 && ring2.back()==2 && kv.back()==3 && ivg.back()==4 && pool.back()==5,
          "full row restore");
    next.resize(ck);
    auto p = disk->pin(next, images, 0);
    check(p.start==ck-1 && p.ring_position==ck, "prompt-end rewind");
    clear();
    check(disk->load(b) && ring1.back()==7 && ring2.back()==6, "second SWA set");
    check(kv[(ck-1)*width-1]==3 && !kv[(ck-1)*width] && ivg[(ck-1)*512-1]==4 &&
          !ivg[(ck-1)*512] && pool[(ck/4)*256-1]==5 && !pool[(ck/4)*256], "sparse prefix bounds");
    check(disk->pin(next, images, 0).start==ck-1, "lease renewal");
    stop = true;
    check(!disk->load(b) && !disk->save(b,other,images,n,ck,err), "cancel");
    stop = false;
    check(disk->count()==1, "cancel did not consume entry");
    disk.reset();
    disk = open(budget,"other");
    check(!disk->pin(next,images,0).start, "identity");
    disk.reset();
    disk = open(budget);
    check(disk->pin(next, images, 0).start==ck-1, "compatible again");
    disk->release();
    for (const auto& ent : fs::directory_iterator(dir)) {
        if (!ent.path().filename().string().starts_with("h4cc2-")) continue;
        std::fstream f(ent.path(),std::ios::in|std::ios::out|std::ios::binary);
        f.seekp(-1,std::ios::end);
        f.put(93);
    }
    check(disk->pin(next, images,0).start==ck-1 && !disk->load(b), "corrupt payload");
    check(!disk->count() && !disk->used(), "discard corrupt entry");
    check(fs::exists(dir/"old.h4cc") && fs::exists(dir/"user.tmp"), "unrelated files preserved");
    check(disk->save(b, ids, images, n, ck, err), "raw save");
    disk.reset();
    frontend("invalid");
    check(!RingStore::open(layout, dir.string(), budget, {model.string()}, "host", stop),
          "invalid managed frontend must disable SSD");
    frontend(std::string(64, 'a').c_str());
    disk = open();
    check(!disk->pin(next, images, 0).start, "managed frontend cannot reuse raw ids");
    check(disk->save(b, ids, images, n, ck, err), "managed save");
    disk.reset();
    frontend(std::string(64, 'b').c_str());
    check(!open()->pin(next, images, 0).start, "different frontend");
    frontend(std::string(64, 'a').c_str());
    check(open()->pin(next, images, 0).start == ck-1, "same frontend again");
    frontend(nullptr);
    check(open()->pin(next, images, 0).start == ck-1, "raw still available");
}
} // namespace
int main() {
    const auto root = fs::temp_directory_path() / ("hy4-test-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(root)) return 2;
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{root};
    for (int width : {656,1152}) run(root,width);
}
