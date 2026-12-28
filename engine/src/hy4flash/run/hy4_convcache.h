// Device side of the .strata SSD cache: the native live and prompt-end SWA
// rings plus sparse MLA, indexer and pooled rows. One resident sequence.
#pragma once
#include "hy4_graph.hip.h"
#include "hy4_snapshot.h"

#if defined(HY4_CUDA) && HY4_CUDA && !defined(hipMemcpyDefault)
#define hipMemcpyDefault cudaMemcpyDefault
#endif

namespace hy4 {
class ConvCache {
    RingLayout layout{};
    std::unique_ptr<RingStore> disk;
    uint8_t* staging = nullptr;
    uint8_t* ckbuf = nullptr;
    RingBuffers buffers(Runner& r) {
        RingBuffers b{{}, ckbuf, staging, [](void* dst, const void* src, size_t len) {
            HCK(hipMemcpy(dst, src, len, hipMemcpyDefault));
        }};
        for (int l = 0; l < layout.layers; ++l)
            b.layers.push_back({r.kcache[l], r.ivg[l], r.pooled[l]});
        return b;
    }

public:
    bool on = false;
    int min_tokens = 1024;
    int ck_pos = -1;
    RingStore::Pictures held;
    using Pick = RingStore::Pick;

    ~ConvCache() {
        if (staging) (void)hipHostFree(staging);
        if (ckbuf) (void)hipHostFree(ckbuf);
    }

    bool init(Runner& r, const std::string& dir, double gib, int min_tok,
              const std::vector<std::string>& weights, const std::string& runtime, const std::atomic<bool>& stop) {
        if (!(gib > 0 && gib < double(UINT64_MAX) / 1073741824.0) || r.c.n_layers > 64) return false;
        const uint64_t budget = uint64_t(gib * 1073741824.0);
        min_tokens = std::max(64, min_tok);
        layout = {r.c.n_layers, r.ring, r.c.window, r.kv_q8 ? MLA_ROW_Q8_BYTES : MLA_ROW * 2, r.max_ctx, 0};
        for (int l = 0; l < layout.layers; ++l)
            if (r.c.is_swa[l]) layout.swa_mask |= 1ull << l;
        disk = RingStore::open(layout, dir, budget, weights, runtime, stop);
        if (!disk) return false;
        if (hipHostMalloc((void**)&staging, RingBuffers::window, hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc((void**)&ckbuf, layout.checkpoint_bytes(), hipHostMallocDefault) != hipSuccess) {
            (void)hipGetLastError();
            disk.reset();
            return false;
        }
        on = true;
        fprintf(stderr, "[convcache] %s: %zu parked conversation(s), %.2f of %.1f GiB, ring %d, rewind up to %d tokens, parks sequences of %d+ tokens\n",
                dir.c_str(), disk->count(), disk->used() / 1073741824.0, gib, layout.ring,
                layout.ring - layout.window - 32, min_tokens);
        return true;
    }
    int start_for(int n, int pos, int prompt) const { return layout.start_for(n, pos, prompt); }
    int parked() const { return int(disk->count()); }

    void checkpoint(Runner& r, int pos) {
        if (!on) return;
        HCK(hipStreamSynchronize(r.st));
        size_t off = 0;
        for (int l = 0; l < layout.layers; ++l)
            if (layout.swa(l)) {
                HCK(hipMemcpy(ckbuf + off, r.kcache[l], layout.ring_bytes(), hipMemcpyDefault));
                off += layout.ring_bytes();
            }
        ck_pos = pos;
    }

    void restore_checkpoint(Runner& r) {
        HCK(hipStreamSynchronize(r.st));
        size_t off = 0;
        for (int l = 0; l < layout.layers; ++l)
            if (layout.swa(l)) {
                HCK(hipMemcpy(r.kcache[l], ckbuf + off, layout.ring_bytes(), hipMemcpyDefault));
                off += layout.ring_bytes();
            }
    }

    Pick best(const std::vector<int32_t>& ids, const RingStore::Pictures& pictures, int threshold) {
        return disk->pin(ids, pictures, threshold);
    }

    bool park(Runner& r, const std::vector<int32_t>& tok, int fwd) {
        if (!on || fwd < min_tokens || int(tok.size()) < fwd) return false;
        const double t0 = now_s();
        HCK(hipDeviceSynchronize());
        std::string error;
        if (!disk->save(buffers(r), tok, held, fwd, ck_pos, error)) {
            fprintf(stderr, "[convcache] parking skipped: %s\n", error.c_str());
            return false;
        }
        fprintf(stderr, "[convcache] parked %d tokens (ring at %d, checkpoint %d) in %.0f ms\n",
                fwd, fwd, ck_pos, (now_s() - t0) * 1000.0);
        return true;
    }

    bool restore(Runner& r, const Pick& p, std::string& err) {
        const double t0 = now_s();
        if (!r.kv_ensure(p.start + 16)) {
            err = "context too small for the parked sequence";
            disk->release();
            return false;
        }
        // kv_ensure can move the sparse buffers, so collect addresses here.
        HCK(hipDeviceSynchronize());
        if (!disk->load(buffers(r))) {
            err = "cannot restore parked sequence";
            return false;
        }
        ck_pos = -1;
        fprintf(stderr, "[convcache] restored %d of %d parked tokens (ring set at %d) in %.0f ms\n",
                p.start, p.saved, p.ring_position, (now_s() - t0) * 1000.0);
        return true;
    }
};
}  // namespace hy4
