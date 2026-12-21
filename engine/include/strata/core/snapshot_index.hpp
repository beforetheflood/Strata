#pragma once
// Shared by RAM and disk. No model buffers, device pointers or GPU headers.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

// What the file is bound to: the model files it was computed with, and the engine settings that change what the
// saved bytes mean.  A read with any other identity is refused before the payload is parsed.
struct SessionFileIdentity {
    uint64_t model = 0, config = 0;
    // Split only: same settings apart from the layer cuts and resident KV.
    // Used for retention, never for authorizing a restore.
    uint64_t layout_family = 0;
    std::vector<std::string> stage_arch{};
};

// Why a session file operation failed, for the caller's answer (the server maps it to an HTTP status):
//   invalid   refused: not a session file, corrupt, another model or configuration, over this engine's limits, a
//             link, nothing to save (400; nothing changed)
//   storage   no room on the disk: the free-space preflight, or ENOSPC / EDQUOT / EFBIG (507)
//   memory    the RAM preflight refused it, or an allocation failed (503)
//   io        any other failure: permissions, read/write/flush/rename errors, a missing folder (500)
enum class SessionError { none, invalid, storage, memory, io };
const char* session_error_name(SessionError e);
struct SessionStatus {
    SessionError error = SessionError::none;
    // write: the new file has replaced `path` (the rename happened).  Together with a failure: the file's bytes are
    // complete and flushed, but the folder flush after the rename failed, so the new name may not survive a power loss
    bool published = false;
    // write (POSIX): this filesystem cannot flush a folder (fsync EINVAL); the save succeeded without that flush
    bool dir_flush_unsupported = false;
    // Failed write: basename of our exclusive temporary if cleanup also failed.
    std::string unremoved_temp;
};

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

// The key includes the grid and the content hash. End positions come from
// the validated input, not the disk, and are only needed for checkpointing.
inline bool snapshot_boundary(const std::vector<ConversationImageKey>& images,
                              const std::vector<int64_t>& ends, int64_t at) {
    if (ends.size() != images.size()) return false;
    for (size_t i = 0; i < images.size(); ++i)
        if (images[i].start < at && at < ends[i]) return false;
    return true;
}

struct SnapshotMatch {
    size_t index = 0;
    int64_t tokens = 0;
    bool live = false;
    uint64_t serial = 0;   // the entry's identity; its index shifts when entries before it go
};

// Owned metadata for a committed boundary. Payloads may use a different
// representation; providers only project tokens and image identifiers here.
struct SnapshotPrefix {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;

    bool operator==(const SnapshotPrefix&) const = default;
};

struct SnapshotIndex {
    SnapshotPrefix live;
    std::vector<SnapshotPrefix> checkpoints;
    bool cvec = false;
    uint64_t loop_key = 0;

    bool operator==(const SnapshotIndex&) const = default;
};

template<class Token, class Prefix>
int64_t conversation_prefix(const Prefix& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

} // namespace strata::core
