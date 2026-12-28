// Host-side adapter for the native Hy4 .strata serve loop. The runner owns
// device buffers and the pinned staging window throughout each synchronous call.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hy4 {
struct RingLayout {
    int layers, ring, window, row_bytes, context;
    uint64_t swa_mask;
    bool swa(int l) const { return (swa_mask >> l) & 1; }
    size_t ring_bytes() const { return size_t(ring) * row_bytes; }
    size_t checkpoint_bytes() const;
    int start_for(int common, int position, int prompt) const;
};

struct PictureKey {
    int start, end;
    uint64_t hash;
};
PictureKey picture_key(int start, int cells, int height, int width, bool cpu, const std::vector<uint8_t>& pixels);

struct RingBuffers {
    struct Layer { void *kv, *ivg, *pooled; };
    std::vector<Layer> layers;
    void* checkpoint;
    uint8_t* staging;
    void (*copy)(void*, const void*, size_t);
    static constexpr size_t window = size_t(64) << 20;
};

class RingStore {
public:
    struct Pick { int start = 0, saved = 0, ring_position = 0; };
    using Pictures = std::vector<PictureKey>;
    virtual ~RingStore() = default;
    static std::unique_ptr<RingStore> open(const RingLayout&, const std::string& directory, uint64_t cap,
                                            const std::vector<std::string>& weights, const std::string& runtime,
                                            const std::atomic<bool>& stop);
    virtual size_t count() const = 0;
    virtual uint64_t used() const = 0;
    // Pin before the previous conversation is parked: eviction can reorder
    // the file index, or evict the intended restore entirely.
    virtual Pick pin(const std::vector<int32_t>& ids, const Pictures&, int threshold) = 0;
    virtual void release() = 0;
    virtual bool load(const RingBuffers&) = 0;
    virtual bool save(const RingBuffers&, const std::vector<int32_t>& tokens, const Pictures&,
                      int fwd, int checkpoint, std::string& error) = 0;
    static int common(const int32_t* previous, int n, const Pictures& pictures,
                      const std::vector<int32_t>& incoming, const Pictures& next);
};
} // namespace hy4
