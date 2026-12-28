// Host-only round trips. Each slot owns independent, strided rows, including
// the scales and the draft block. The two destinations start as sentinels.
#include "q36_snapshot.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace strata::qwen35;
namespace {
void check(bool ok, const char* label) {
    if (!ok) throw std::runtime_error(label);
}

using Bytes = std::vector<uint8_t>;
struct Slot {
    Bytes conv = Bytes(48), state = Bytes(72), last = Bytes(128);
    std::array<Bytes, 8> kv;
};

void run(const fs::path& root, int fmt) {
    constexpr size_t context = 64, heads = 2, n = 32;
    const size_t row = size_t(128 >> fmt), scale = fmt < 2 ? 0 : (fmt == 2 ? 4 : 2);
    size_t fences = 0;
    SnapshotLayout layout{int(context), 16, int(heads), 32, fmt, 2, 4, row, scale, {}, {}, {}, {}};
    layout.upload = layout.download = [](void* dst, const void* src, size_t len) { std::memcpy(dst, src, len); };
    layout.fence = [&] { ++fences; };
    Slot target, source;
    for (auto* s : {&target, &source}) {
        auto& device = layout.slots.emplace_back();
        for (auto* region : {&s->conv, &s->state, &s->last})
            device.recurrent.push_back({region->data(), region->size()});
        for (size_t i = 0; i < s->kv.size(); ++i)
            s->kv[i].resize(heads * context * (i % 4 < 2 ? row : scale));
        for (size_t i : {0, 4})
            device.attention.push_back({s->kv[i].data(), s->kv[i+1].data(), s->kv[i+2].data(), s->kv[i+3].data()});
    }
    for (auto* region : {&source.conv, &source.state, &source.last}) std::fill(region->begin(), region->end(), 7);
    for (size_t i = 0; i < source.kv.size(); ++i)
        for (size_t j = 0; j < source.kv[i].size(); ++j) source.kv[i][j] = uint8_t(7 + i + j % 113);
    const auto model = (root / "tiny").string();
    std::ofstream(model) << "fixture";
    SpillOptions opt;
    opt.directory = (root / std::to_string(fmt)).string();
    opt.disk_floor_mib = opt.ram_floor_mib = 0;
    opt.mib = 128;
    opt.persist = true;
    const std::string key(64, 'a');
    auto open = [&](std::string frontend) { return SessionDisk::open(layout, opt, model, frontend, "runtime"); };
    check(!open(""), "missing frontend");
    auto disk = open(key);
    check(bool(disk), "open");
    std::vector<int32_t> empty;
    std::vector<ImgKey> no_pics;
    const HeldSession none{empty, no_pics, 0, {}};
    std::vector<ImgKey> pics{{4, 4, 55, -2}, {20, 6, 77, -5}};
    check(image_boundary(pics, 20) && !image_boundary(pics, 22) && image_boundary(pics, 26),
          "the start and end, but no inner row, can resume the second picture");
    const auto ready = [] { return false; };
    std::vector<int32_t> ids(n, 42), prompt(n + 6, 42);
    Bytes cp(48 + 72 + 128, 5);
    HeldSession held{ids, pics, n, {{16, cp.data(), cp.size()}, {22, cp.data(), cp.size()}}};
    size_t resident = 0;
    auto park = [&] { disk->replace(1, held, empty, no_pics, resident, true, ready); };
    park();
    check(fences == 1, "captured from slot 1");
    disk.reset();
    opt.ram_floor_mib = 1ull << 40;
    resident = 8;
    check(!open(key)->replace(0, none, prompt, pics, resident, false, ready) &&
          resident == 8 && fences == 1, "memory refusal keeps resident fallback");
    opt.ram_floor_mib = 0;
    disk = open(key);
    auto resume = [&](const auto& p, const auto& images) {
        return disk->replace(0, none, p, images, resident, false, ready);
    };
    resident = 0;
    auto wrong = pics;
    ++wrong.front().hash;
    check(!resume(prompt, wrong) && !resume(prompt, no_pics), "picture content and presence");
    wrong = pics;
    ++wrong.front().cell;
    check(!resume(prompt, wrong), "picture position");
    wrong = pics;
    std::swap(wrong[0].hash, wrong[1].hash);
    check(!resume(prompt, wrong), "picture order");
    check(fences == 1 && !target.conv[0], "no copy on mismatch");
    auto shorter = prompt;
    shorter.resize(24);
    auto branch = prompt;
    ++branch[27]; // both pictures match, but the newest legal disk checkpoint is at 16
    auto unexpected = []() -> bool { throw std::runtime_error("touched control queue on resident hit"); };
    // A changed second picture still leaves a resident checkpoint at 20.
    // The earlier SSD checkpoint at 16 must not displace it.
    wrong = pics;
    ++wrong.back().hash;
    resident = image_rewind_limit(pics, wrong, n, prompt.size(), &held.committed);
    check(resident == 20 && !disk->replace(0, none, prompt, wrong, resident, false, unexpected) &&
          resident == 20 && fences == 1, "resident before changed picture beats SSD");
    const size_t committed = 16;
    check(image_rewind_limit(pics, wrong, n, prompt.size(), &committed) == 16, "confirmed MTP prefix");
    wrong.pop_back();
    auto one_row = pics;
    one_row.back().n = 1;
    check(image_rewind_limit(one_row, wrong, 21, 21, &held.committed) == 19, "leave two fresh MTP rows");
    check(image_rewind_limit(wrong, pics, n, prompt.size(), nullptr) == 20, "missing held picture");
    check(image_rewind_limit(pics, wrong, n, prompt.size(), nullptr) == 20, "missing incoming picture");
    wrong = pics;
    wrong.back().cell = 18;
    check(image_rewind_limit(pics, wrong, n, prompt.size(), nullptr) == 18 &&
          image_rewind_limit(wrong, pics, n, prompt.size(), nullptr) == 18, "earlier start on either side");
    ++wrong.front().hash;
    check(image_rewind_limit(pics, wrong, n, prompt.size(), nullptr) == 4, "first picture changed");
    for (size_t cells : {16, 20}) {
        resident = cells;
        check(!disk->replace(0, held, branch, pics, resident, false, unexpected) &&
              resident == cells && fences == 1 && !target.conv[0],
              "resident tie or longer: no upload, no parking");
    }
    resident = 8;
    check(resume(shorter, pics) == 16 && !resident, "longer SSD checkpoint, skip inside an image");
    check(target.conv.back() == 5 && target.state.back() == 5 && target.last.back() == 5, "checkpoint, hlast");
    auto check_rows = [&](size_t cells) {
        for (size_t i = 0; i < source.kv.size(); ++i) {
            const size_t stride = source.kv[i].size() / heads;
            for (size_t j = 0; j < source.kv[i].size(); ++j)
                check(target.kv[i][j] == (j % stride < stride * cells / context ? source.kv[i][j] : 0),
                      "strided KV, scales and MTP rows");
        }
    };
    check_rows(16);
    shorter.resize(n + 1, 42);
    check(resume(shorter, pics) == 16, "avoid an unseeded single decode row");
    resident = 16;
    check(resume(prompt, pics) == n && !resident, "longer SSD live state, cross-slot");
    check(target.conv.back() == 7 && target.state.back() == 7 && target.last.back() == 7, "live, hlast");
    check_rows(n);
    const size_t cancel_at = fences + 1;
    resident = 16;
    check(!disk->replace(0, none, prompt, pics, resident, false, [&] { return fences == cancel_at; }) &&
          !resident, "cancelled device acknowledgement invalidates resident fallback");
    check(fences == cancel_at && resume(prompt, pics) == n, "cancelled lease retry");
    auto changed = prompt;
    changed[0] = ids[0] = 43;
    held.committed = n - 1;
    park();
    check(resume(changed, pics) == 16, "only confirmed MTP prefix survives");
    disk.reset();
    for (const auto& f : fs::recursive_directory_iterator(opt.directory))
        if (f.path().extension() == ".session") fs::resize_file(f.path(), 30);
    disk = open(key);
    check(!resume(prompt, pics), "truncated file");
    park();
    disk.reset();
    disk = open(std::string(64, 'b'));
    check(!resume(changed, pics), "frontend changed");
    disk.reset();
    opt.persist = false;
    disk = open(key);
    park();
    check(resume(changed, pics) == 16 && !resume(changed, pics), "private tier consumes valid lease once");
}
} // namespace

int main() {
    const auto root = fs::temp_directory_path() / ("q36-test-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(root)) return 2;
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{root};
    for (int fmt = 0; fmt < 4; ++fmt) run(root, fmt);
}
