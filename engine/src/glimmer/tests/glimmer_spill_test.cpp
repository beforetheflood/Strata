#include "glimmer_spill.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

namespace fs = std::filesystem;
using Spill = strata::glimmer::GlimmerSpill;
namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
void frontend(const std::string& value) {
#if defined(_WIN32)
    _putenv_s("STRATA_SPILL_FRONTEND_SHA256", value.c_str());
#else
    if (value.empty()) unsetenv("STRATA_SPILL_FRONTEND_SHA256");
    else setenv("STRATA_SPILL_FRONTEND_SHA256", value.c_str(), 1);
#endif
}
void run(const fs::path& root, bool split, bool paged) {
    constexpr int n = 160;
    constexpr size_t stride = 16384;
    const auto model = root / "target";
    std::ofstream(model) << "synthetic target";
    Spill::Config cfg;
    cfg.dir = root.string();
    cfg.version = "test";
    cfg.files.emplace_back("target", model.string());
    cfg.context = 256;
    cfg.prefill_chunk = 128;
    cfg.swa_window = 8;
    cfg.architectures = {"sm_86"};
    if (split) cfg.architectures.emplace_back("sm_89");
    cfg.layers = {{0, 10, Spill::Global, 256, stride},
                  {int(split), 3, Spill::Sliding, 12, 20},
                  {0, 2, Spill::Draft, 16, 10}};
    const std::vector<int32_t> p1{3, 0, 2}, p2{4, 2, 1};
    std::vector<int32_t> prompt(n + 1, 35);
    prompt[30] = -99; // expanded image ID
    std::vector<std::vector<uint8_t>> src, dst;
    for (const auto& l : cfg.layers) {
        const size_t size = (l.kind == Spill::Global ? 5 * 64 : l.capacity) * l.row_bytes;
        for (int part = 0; part < 2; ++part) {
            auto& s = src.emplace_back(size);
            for (size_t i = 0; i < s.size(); ++i) s[i] = uint8_t(i + (i / l.row_bytes) * 3 + 25 * part);
            dst.emplace_back(size, 0);
        }
    }
    bool saving = true;
    int prepared = 0;
    Spill::Transfer io;
    io.slot = paged ? 3 : 0;
    io.prepare = [&](int tokens) { ++prepared; return tokens == n; };
    io.view = [&](size_t i) {
        auto& data = saving ? src : dst;
        const auto* pages = paged && i == 0 ? (saving ? p1 : p2).data() : nullptr;
        return Spill::View{data[2 * i].data(), data[2 * i + 1].data(), pages, 5};
    };
    int devices = 0;
    io.copy = [&](int d, void* out, const void* in, size_t bytes) {
        devices |= 1 << d;
        std::memcpy(out, in, bytes);
    };
    std::string error;
    {
        Spill spill;
        check(!spill.enabled(), "off by default");
        check(spill.open(cfg, error), "open");
        check(!spill.save(prompt, 154, 155, io), "evicted target rows");
        const std::vector<int32_t> earlier(prompt.begin(), prompt.end() - 10);
        check(spill.save(earlier, 143, 145, io), "earlier boundary");
        check(spill.save(prompt, 149, 155, io), "write");
        check(devices == (split ? 3 : 1), "save device set");
    }
    saving = false;
    frontend("invalid");
    {
        Spill refused;
        check(!refused.open(cfg, error), "invalid identity refused without scanning the cache");
    }
    frontend(std::string(64, 'a'));
    devices = 0;
    io.slot = paged ? 1 : 0;
    {
        Spill spill;
        check(spill.open(cfg, error), "restart");
        auto different = prompt;
        different[30] = -100;
        check(!spill.restore(different, {}, io).tokens && !prepared, "different image");
        check(!spill.restore(prompt, [](int m) { return m - 2; }, io).tokens && !prepared,
              "cannot land in a partial image");
        auto extended = prompt;
        extended.push_back(16);
        check(!spill.restore(extended, {}, io, n).tokens && !spill.restore(extended, {}, io, n + 1).tokens &&
              !prepared && !devices, "equal or longer native hit wins before preparing the slot");
        auto result = spill.restore(prompt, {}, io, 1);
        check(result.tokens == n && result.swa_from == 153 && result.draft_from == 155 &&
              prepared == 1 && devices == (split ? 3 : 1), "restore boundaries");
        for (size_t i = 0; i < cfg.layers.size(); ++i) {
            const auto& l = cfg.layers[i];
            const int first = i == 0 ? 0 : i == 1 ? 153 : 155;
            for (int j = first; j < n; ++j) {
                const int a = paged && !i ? p1[j / 64] * 64 + j % 64 : j % l.capacity;
                const int b = paged && !i ? p2[j / 64] * 64 + j % 64 : j % l.capacity;
                for (size_t k = 2 * i; k < 2 * i + 2; ++k)
                    check(!std::memcmp(src[k].data() + a * l.row_bytes, dst[k].data() + b * l.row_bytes,
                                       l.row_bytes), "replayed bytes");
            }
        }
        auto short_io = io;
        short_io.prepare = [](int tokens) { return tokens == n - 10; };
        check(spill.restore(prompt, [](int m) { return m == n ? m - 2 : m; }, short_io, 1).tokens == n - 10,
              "an incomplete image cannot mask an earlier legal hit");
        auto fail = io;
        fail.prepare = [](int) { return false; };
        devices = 0;
        check(!spill.restore(prompt, {}, fail, 1).tokens && !devices, "destination unavailable");
        fail.prepare = io.prepare;
        fail.view = [&](size_t layer) { return layer ? Spill::View{} : io.view(layer); };
        check(!spill.restore(prompt, {}, fail, 1).tokens && devices, "failure after a copied layer");
        check(spill.restore(prompt, {}, io, 1).tokens == n, "retry completes after a failed transfer");
    }
    for (bool direct : {false, true}) {
        if (direct && (split || paged)) continue;
        if (direct) frontend("");
        auto variant = cfg;
        variant.dir = (root / (direct ? "direct" : "managed")).string();
        {
            Spill writer;
            saving = true;
            check(writer.open(variant, error) && writer.save(prompt, 149, 155, io), "seed chunk identity");
            saving = false;
        }
        variant.prefill_chunk = 64;
        Spill reader;
        check(reader.open(variant, error) && reader.restore(prompt, {}, io).tokens == (direct ? n : 0),
              "a changed prefill chunk invalidates managed snapshots only");
    }
    const auto other = std::string(64, 'b');
    frontend(other);
    {
        Spill different;
        check(different.open(cfg, error) && !different.restore(prompt, {}, io).tokens,
              "another template must not match");
    }
    frontend(std::string(64, 'a'));
    for (const auto& f : fs::recursive_directory_iterator(root)) {
        if (f.path().extension() == ".session") fs::resize_file(f.path(), 1);
    }
    Spill after;
    check(after.open(cfg, error) && !after.restore(prompt, {}, io).tokens, "corrupt file after restart");
}
} // namespace

int main() {
    frontend(std::string(64, 'a'));
    const auto root = fs::temp_directory_path() / ("glimmer-spill-test-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(root)) return 1;
    try {
        for (int mode = 0; mode < 3; ++mode) {
            const auto dir = root / std::to_string(mode);
            fs::create_directory(dir);
            run(dir, mode == 2, mode == 1);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "glimmer_spill_test: %s\n", error.what());
        fs::remove_all(root);
        return 1;
    }
    fs::remove_all(root);
    std::puts("glimmer_spill_test: solo, paged slot migration, split, SWA and draft passed");
}
