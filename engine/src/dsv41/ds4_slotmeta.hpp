// The kept-conversation (slot) bookkeeping that needs no GPU: a slot's .meta file (identity, size, tokens, checkpoint
// positions) and the choice of which kept conversation a prompt continues, and from where.  The engine's serve loop
// (ds4_main.cpp) uses these; tests/dsv41/ds4_slot_disk_test.cpp checks them alone.
//
// Slot .meta layout (little endian), "DS4META2":
//   u64 magic, u64 identity length, identity bytes, u64 .bin bytes, u64 token count, i32 tokens[],
//   u64 checkpoint count (0..19), i64 checkpoints[], u64 magic
// New slot-v3- files append a u64 checksum after the original trailer.
// Older engines can still read the unchanged text slot and its index.
// Picture slots use DS4META3: after the checkpoint positions, u64 count
// and (i64 start, u64 rows, 32-byte digest) per picture, then magic/checksum.
// A text-only reader must never interpret an image slot as plain token ids.
// The magic at both ends and the .bin size make a half-written or foreign file refused, never read.
#pragma once

#include "ds4_marks.hpp"   // kMarksMax
#include "ds4_slot_picture.hpp"
#include "strata/core/snapshot_publish.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace strata::ds4::slotmeta {

constexpr uint64_t kMagic = 0x324154454d345344ull;   // "DS4META2"
constexpr uint64_t kPictures = 0x334154454d345344ull; // "DS4META3"

// Publish the native metadata last. A different entry may already own this name.
inline bool write(const std::filesystem::path& path, const std::string& identity, const std::vector<int32_t>& toks,
                  uint64_t bytes, const std::vector<int64_t>& cks, const uint64_t* checksum = nullptr,
                  const std::vector<SlotPicture>& pictures = {}, core::SessionStatus* status = nullptr) {
    if (!pictures.empty() && !checksum) return false;
    const uint64_t magic = pictures.empty() ? kMagic : kPictures;
    core::SessionStatus local;
    core::SnapshotPublication tx(path, status ? *status : local, true);
    auto* f = tx.open();
    if (!f) return false;
    auto put = [f](const void* p, size_t n) {
        return !n || std::fwrite(p, 1, n, f) == n;
    };
    const uint64_t il = identity.size(), nt = toks.size(), nc = cks.size();
    if (!put(&magic, 8) || !put(&il, 8) || !put(identity.data(), il) || !put(&bytes, 8) ||
        !put(&nt, 8) || !put(toks.data(), nt * sizeof(int32_t)) || !put(&nc, 8) ||
        !put(cks.data(), nc * sizeof(int64_t))) return false;
    if (!pictures.empty()) {
        const uint64_t np = pictures.size();
        if (!put(&np, 8)) return false;
        for (const auto& p : pictures)
            if (!put(&p.start, 8) || !put(&p.len, 8) || !put(p.digest.data(), p.digest.size())) return false;
    }
    return put(&magic, 8) && (!checksum || put(checksum, 8)) && tx.commit();
}

// false: foreign (another identity), damaged, cut short, or not plausible (no tokens, more than max_ctx, a checkpoint
// outside the tokens).
inline bool read(std::istream& f, const std::string& identity, int64_t max_ctx, std::vector<int32_t>& toks,
                 uint64_t& bytes, std::vector<int64_t>& cks, uint64_t* checksum = nullptr,
                 std::vector<SlotPicture>* pictures = nullptr) {
    uint64_t m0 = 0, il = 0, nt = 0, nc = 0, m1 = 0;
    if (!f.read((char*) &m0, 8) || (m0 != kMagic && m0 != kPictures) ||
        !f.read((char*) &il, 8) || il != identity.size()) return false;
    std::string id(il, '\0');
    if (!f.read(id.data(), (std::streamsize) il) || id != identity) return false;
    if (!f.read((char*) &bytes, 8) || !f.read((char*) &nt, 8) || nt == 0 || nt > (uint64_t) max_ctx) return false;
    toks.resize(nt);
    if (!f.read((char*) toks.data(), (std::streamsize) (nt * sizeof(int32_t))) || !f.read((char*) &nc, 8) || nc > 3 + (uint64_t) kMarksMax)
        return false;
    cks.resize(nc);
    if (!f.read((char*) cks.data(), (std::streamsize) (nc * sizeof(int64_t)))) return false;
    if (pictures) pictures->clear();
    if (m0 == kPictures) {
        uint64_t np = 0;
        if (!pictures || !checksum || !f.read((char*) &np, 8) || !np || np > nt) return false;
        for (uint64_t i = 0; i < np; ++i) {
            SlotPicture p;
            if (!f.read((char*) &p.start, 8) || !f.read((char*) &p.len, 8) ||
                !f.read((char*) p.digest.data(), p.digest.size())) return false;
            pictures->push_back(p);
        }
    }
    if (!f.read((char*) &m1, 8) || m1 != m0) return false;
    for (int64_t c : cks)
        if (c <= 0 || (uint64_t) c > nt) return false;
    if (checksum && (!f.read((char*) checksum, 8) || f.peek() != std::char_traits<char>::eof())) return false;
    return true;
}

// The kept conversation `prompt` continues the furthest, and where: *len is the number of the slot's tokens that are
// the prompt's (0: none).  A conversation the prompt continues whole comes back whole (len == its size); one the prompt
// leaves part way - a retried prompt, a history re-rendered without the earlier reasoning - comes back at its latest
// checkpoint the prompt still agrees with.  Only a match longer than `floor` (what the model itself can go back to)
// counts.  The last prompt token is never covered (a prompt always reads its last token).  Ties keep the earlier slot.
struct Cand {
    const std::vector<int32_t>* tokens;
    const std::vector<int64_t>* cks;
    size_t limit = SIZE_MAX;   // first picture not shared with the prompt
};
inline size_t pick(const std::vector<Cand>& slots, const std::vector<int>& prompt, size_t floor, size_t* len) {
    *len = 0;
    if (prompt.size() < 2) return SIZE_MAX;
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < slots.size(); ++i) {
        const std::vector<int32_t>& t = *slots[i].tokens;
        const size_t lim = std::min({t.size(), prompt.size() - 1, slots[i].limit});
        size_t c = 0;
        while (c < lim && t[c] == prompt[c]) ++c;
        size_t u = c == t.size() ? c : 0;
        if (u == 0)
            for (int64_t k : *slots[i].cks)
                if ((size_t) k <= c && (size_t) k > u) u = (size_t) k;
        if (u > *len && u > floor) {
            best = i;
            *len = u;
        }
    }
    return best;
}

// Save each completed conversation exactly once, newest last so that it
// retains DS4's normal protection if a folder is over its soft quota.
inline std::vector<int> close_order(const std::vector<uint64_t>& finished) {
    std::vector<int> out;
    for (size_t i = 0; i < finished.size(); ++i)
        if (finished[i]) out.push_back((int) i);
    std::sort(out.begin(), out.end(), [&](int a, int b) { return finished[a] < finished[b]; });
    return out;
}

}  // namespace strata::ds4::slotmeta
