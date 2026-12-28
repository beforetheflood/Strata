#pragma once
// Host checkpoint shared by the native NCX RAM cache and its SSD provider.
// The CUDA and HIP translation units use C++17. SnapshotStore stays in the
// C++20 host implementation, independent of device headers.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct NcxImgSig {
    uint64_t hash = 0;
    uint64_t bytes = 0;
    int n_tokens = 0;
};

struct NcxCkpt {
    std::vector<int> toks;      // tokens covered by the state (size == pos)
    std::vector<uint8_t> blob;  // per GDP layer: q_conv, k_conv, v_conv, ssm
    std::vector<NcxImgSig> imgs;  // complete images whose [IMG] placeholders lie inside toks
    uint64_t used = 0;
    // MTP drafter state (sp-draft): its K/V cells are positional like the trunk KV (cell j = token j+1 paired with the hidden of j), so a
    // checkpoint only needs the hidden of its last token. mtp_ok == the MTP cells cover exactly [0, toks.size()-1) when it was saved.
    bool mtp_ok = false;
    std::vector<uint16_t> hprev;
};

struct NcxParkedConv {
    std::vector<int> toks;
    std::vector<NcxImgSig> imgs;
    std::vector<NcxCkpt> ckpts;
    std::vector<uint8_t> dsa_kv;  // per DSA layer: kc [saved_len, kv_rb], vc [saved_len, kv_rb], ikc [saved_len, IDX_HD * 2]
    std::vector<uint8_t> mtp_ring;  // Fast Partial-MTP bounded INT8 KV ring (kc_i8, vc_i8, ks_f32, vs_f32)
    int saved_len = 0;
    int prompt_len = 0;  // token length of the turn's prompt so thinking-turn follow-ups supersede prior snapshots (#10551)
    int mtp_mpos = 0, mtp_mpos_lo = 0, mtp_ring_max = 0, mtp_w = 0;
    uint64_t used = 0;
    size_t total_bytes() const {
        size_t bytes = dsa_kv.size() + mtp_ring.size() + toks.size() * sizeof(int);
        for (const auto& c : ckpts) bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        return bytes;
    }
};

struct NcxDiskConfig {
    std::string directory, model, draft, vision, engine;
    double gib = 0;
    int context = 0, checkpoints = 0, vocab = 0, kv_type = 0;
    int tmax = 0, pp_max = 0;
    bool trunk_dp = false, fused_decode = false;
    size_t dsa_per_token = 0, gdp_bytes = 0, hidden = 0, ring_bytes = 0;
    int ring_window = 0;
    double (*available)() = nullptr;
};

class NcxConvDisk {
    struct Impl;
    std::shared_ptr<Impl> impl;
public:
    NcxConvDisk();
    ~NcxConvDisk();
    bool open(const NcxDiskConfig& cfg, std::string& error);
    size_t count() const;
    uint64_t bytes() const;
    bool save(const NcxParkedConv& conv, std::string& error);

    struct Read {
        struct State;
        std::unique_ptr<State> state;
        NcxParkedConv parked;
        Read();
        ~Read();
        bool commit(uint64_t generation);
    };
    // A hit is borrowed until ncx_park_restore has synchronized the stream.
    const NcxCkpt* load(const std::vector<int>& tokens, const std::vector<NcxImgSig>& images,
                        size_t minimum, uint64_t generation, Read& read, std::string& error);
};
