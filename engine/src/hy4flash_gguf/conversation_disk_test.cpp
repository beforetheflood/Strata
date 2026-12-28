#include "conversation_disk.hpp"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

using namespace strata::hy4_flash;
namespace fs = std::filesystem;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

void mixed_prefix(const fs::path& dir, bool from_picture, bool mtp) {
    const Pictures picture{{13,19,123}}, none;
    const auto& saved = from_picture ? picture : none;
    const auto& next = from_picture ? none : picture;
    std::vector<int32_t> text(32,7), media = text;
    std::fill(media.begin()+13, media.begin()+19, 120120);
    const auto& ids = from_picture ? media : text;
    const auto& prompt = from_picture ? text : media;
    const int text_width = mtp ? 72 : 32;
    auto open = [&](GroupDisk& d) {
        d.cancelled = [] { return false; };
        CHECK(d.open(dir.string(), 64, true, {101,202}, 512, 4, text_width, 32));
    };
    {
        GroupDisk d;
        open(d);
        GroupImage image;
        image.ids = ids;
        image.pictures = picture_keys(saved);
        image.blocks.resize_for_overwrite(8 * (from_picture ? 32 : text_width));
        image.visit(0, image.blocks.size(), [](auto p, size_t n, size_t) { std::memset(p, 42, n); });
        d.park(image);
    }
    GroupDisk d;
    open(d);
    GroupImage restored;
    const int expected = mtp ? 0 : 12;
    CHECK(d.take(prompt, next, 0, restored) == expected);
    if (expected) CHECK(d.acknowledge(expected));
    if (from_picture) {
        // A literal placeholder in text cannot extend the match through a picture.
        CHECK(d.take(media, none, 0, restored) == expected);
        if (expected) CHECK(d.acknowledge(expected));
        // A prompt cut before the picture must still replay its final token.
        CHECK(d.take(std::vector<int32_t>(12, 7), none, 0, restored) == (mtp ? 0 : 8));
        if (!mtp) CHECK(d.acknowledge(8));
    }
    CHECK(d.take(ids, saved, 0, restored) == 28); // a layout mismatch did not discard the source
    CHECK(d.acknowledge(28));
}

int main() {
    const auto dir = fs::temp_directory_path() / ("hy4-gguf-" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(dir)) return 1;
    struct Cleanup { fs::path path; ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); } } cleanup{dir};
    for (bool mtp : {false, true}) {
        mixed_prefix(dir / (mtp ? "mtp-text" : "text"), false, mtp);
        mixed_prefix(dir / (mtp ? "mtp-photo" : "photo"), true, mtp);
    }
    bool cancelled = false;
    auto init = [&](GroupDisk& disk) {
        disk.cancelled = [&] { return cancelled; };
        CHECK(disk.open(dir.string(), 64, true, {101, 202}, 512, 4, 72, 32));
    };
    std::vector<int32_t> ids(32, 7);
    const Pictures pictures{{5,11,123}, {21,26,456}};
    const Pictures changed{{5,11,123}, {21,26,789}};
    CHECK(group_boundary(24,4,pictures) == 20);
    CHECK(group_boundary(28,4,pictures) == 28);
    {
        GroupDisk disk;
        init(disk);
        for (bool vision : {false,true}) {
            GroupImage source;
            source.ids = ids;
            if (vision) source.pictures = picture_keys(pictures);
            source.blocks.resize_for_overwrite(8 * (vision ? 32 : 72));
            source.visit(0,source.blocks.size(),[&](auto p, size_t n, size_t at) {
                for (size_t i = 0; i < n; ++i) p[i] = uint8_t(at + i + vision);
            });
            disk.park(source);
        }
    }
    {
        GroupDisk disk;
        init(disk);
        GroupImage restored;
        disk.ram_floor = UINT64_MAX;
        CHECK(!disk.take(ids, {}, 0, restored));
        disk.ram_floor = 0;
        CHECK(disk.take(ids, {}, 0, restored) == 28);
        CHECK(restored.blocks.size() == 8 * 72);
        CHECK(disk.acknowledge(28));
        CHECK(!disk.acknowledge(28));
        CHECK(disk.take(ids, changed, 20, restored) == 0);
        CHECK(disk.take(ids, changed, 0, restored) == 20);
        CHECK(restored.blocks.size() == 8 * 32);
        restored.visit(33, 64, [](auto p, size_t n, size_t at) {
            for (size_t i = 0; i < n; ++i) CHECK(p[i] == uint8_t(at + i + 34));
        });
        cancelled = true;
        CHECK(!disk.acknowledge(20));
        CHECK(!disk.take(ids, pictures, 0, restored));
        cancelled = false;
        CHECK(disk.take(ids, pictures, 0, restored) == 28);
        CHECK(disk.acknowledge(28));
        ids[9]++;
        CHECK(disk.take(ids, pictures, 0, restored) == 4);
        CHECK(disk.acknowledge(4));
        CHECK(disk.take(ids, {}, 0, restored) == 8);
        CHECK(disk.acknowledge(8));
        for (const auto& e : fs::recursive_directory_iterator(dir))
            if (e.path().extension() == ".session") fs::resize_file(e.path(), 1);
        CHECK(disk.take(ids, {}, 0, restored) == 0);
    }
    return 0;
}
