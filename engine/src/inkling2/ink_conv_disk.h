// ink_conv_disk.h - the disk layer of the Inkling conversation cache (0.2.25 item 1), GPU-free and backend-free.
//
// One file per parked conversation: a header that says what the bytes mean (an identity string the backend builds: model files, engine build, K/V type and layout, window),
// the token ids of the prefix the state belongs to, the pictures inside it (ink_pic_reuse.h), and the opaque payload the backend exported (ParkedState).  A file whose identity
// differs from the running engine's, whose hash does not match, or that is cut short is refused and removed: the turn then reads its prompt cold.  The total size is capped
// (--conversation-cache-gb): the least recently used files go first.  Writes go to a temporary name and are renamed, so a crash leaves no half file under a real name.
// The hash detects accidental damage (a 64-bit word-mix hash, NOT cryptographic): restore only files this engine wrote.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "ink_pic_reuse.h"

namespace ink2 {

inline uint64_t conv_hash64(const void* data, size_t n, uint64_t seed = 0x9E3779B97F4A7C15ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (n * 0xC2B2AE3D27D4EB4Full);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h ^= w * 0x9E3779B185EBCA87ull;
        h = (h << 31) | (h >> 33);
        h *= 0xC2B2AE3D27D4EB4Full;
    }
    uint64_t t = 0;
    for (size_t k = 0; i + k < n; ++k) t |= static_cast<uint64_t>(p[i + k]) << (8 * k);
    h ^= t * 0x165667B19E3779F9ull;
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
    return h;
}

// Native INKCONV1 files use the same shared prefix index, reservations and
// eviction as other engines. Keep the C++20 store out of CUDA sampler headers.
class ConvDisk {
public:
    ConvDisk();
    ~ConvDisk();
    ConvDisk(const ConvDisk&) = delete;
    ConvDisk& operator=(const ConvDisk&) = delete;
    bool open(const std::string& dir, uint64_t cap_bytes, const std::string& identity, std::string& err);
    void close();

    bool save(const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics,
              const void* payload, size_t payload_bytes, std::string& err);
    bool has(const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics);
    bool covered(const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics);

    // Pin a selected file until the caller has restored all state into the
    // target slot. Destruction without commit leaves recency unchanged.
    class Read {
        friend class ConvDisk;
        struct State;
        std::unique_ptr<State> state_;
    public:
        Read();
        ~Read();
        bool commit(int slot);
    };

    bool load_best(const std::vector<int32_t>& ids, const std::vector<PicSpan>& pics,
                   std::vector<uint8_t>& payload, int& n_prefix, std::string& note,
                   int min_prefix = 0, Read* read = nullptr, int slot = -1);

    uint64_t total_bytes() const;
    size_t count() const;
    size_t dropped() const;
    uint64_t cap() const;
    size_t evicted() const;
    size_t superseded() const;
    uint64_t written_bytes() const;
private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace ink2
