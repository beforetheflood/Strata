#include "strata/core/conversation_file.hpp"
#include "strata/core/snapshot_publish.hpp"
#include "strata/platform/aux_cpus.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <unordered_map>
#include <optional>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <process.h>
#else
#include <fcntl.h>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>
#endif

// Format v1 stores integers and floats as this machine holds them in memory; it is defined as little-endian with
// IEEE-754 floats, so a build where that is not the memory layout is refused rather than writing another format.
static_assert(std::endian::native == std::endian::little, "session files (format v1) are little-endian only");
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,
              "session files (format v1) need IEEE-754 floats");

namespace strata::core {
namespace {
constexpr char kMagic[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x01'};
constexpr char kEnd[8] = {'S', 'T', 'R', 'S', 'E', 'N', 'D', '\x01'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kSplitVersion = 2;
constexpr size_t kMaxStages = kMaxSessionStages;
constexpr size_t kArchBytes = 128;  // zero-padded backend:architecture, no native structs on disk
constexpr size_t kFrameBytes = 3 * sizeof(uint64_t) + kArchBytes;
constexpr size_t kHeader = 64, kTrailer = 16;

// Progress for a transfer: one report after every block that was handed to (or read from) the OS, whatever its size
// - the last, partial block included - so a small file reports too, and each report follows real movement.
class Ticker {
public:
    explicit Ticker(const SessionProgress& fn) : fn_(fn) {}
    void operator()(uint64_t done, uint64_t total) { if (fn_) fn_(done, total); }
private:
    SessionProgress fn_;
};

SessionError errno_kind(int e) {
    switch (e) {
        case ENOSPC:
#ifdef EDQUOT
        case EDQUOT:
#endif
        case EFBIG: return SessionError::storage;
        case ENOMEM: return SessionError::memory;
        default: return SessionError::io;
    }
}

constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull,
                   P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
uint64_t round1(uint64_t acc, uint64_t w) { return rotl(acc + w * P2, 31) * P1; }
uint64_t load64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// ---- file I/O in aligned 16 MiB blocks.  Linux: O_DIRECT when the filesystem takes it (no page cache, so a
// 1.2 GB session neither evicts other files nor is charged to the engine's memory cgroup), buffered I/O otherwise
// (tmpfs, a filesystem that refuses an aligned direct transfer, or STRATA_SESSION_BUFFERED=1).  Windows and other
// systems: ordinary buffered I/O, same blocks.
constexpr size_t kAlign = 4096, kBlock = 16u << 20;
#ifdef _WIN32
struct AlignedFree { void operator()(uint8_t* p) const { _aligned_free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block() { return Aligned(static_cast<uint8_t*>(_aligned_malloc(kBlock, kAlign))); }
#else
struct AlignedFree {
#ifdef __linux__
    bool mapped = false;
#endif
    void operator()(uint8_t* p) const {
#ifdef __linux__
        if (mapped) { ::munmap(p, kBlock); return; }
#endif
        std::free(p);
    }
};
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block() { return Aligned(static_cast<uint8_t*>(std::aligned_alloc(kAlign, kBlock))); }
#endif

Aligned read_block([[maybe_unused]] bool split) {
#ifdef __linux__
    // A refused restore can strand a 16 MiB heap block that the streaming
    // retry cannot reuse. Release its address space along with the reader.
    if (split) {
        void* p = ::mmap(nullptr, kBlock, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) return Aligned(static_cast<uint8_t*>(p), AlignedFree{true});
    }
#endif
    return aligned_block();
}

uint64_t random64() {
    std::random_device rd;
    uint64_t r = (uint64_t(rd()) << 32) ^ rd();
    r ^= (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * P1;
#ifdef _WIN32
    r ^= (uint64_t) _getpid() * P2;
#else
    r ^= (uint64_t) ::getpid() * P2;
#endif
    return r;
}

// The temporary name beside the destination: hidden (a leading dot, which the server never accepts as a session
// name), unique, and short enough for any filesystem whatever the destination's length.
std::string temp_name(const std::string& leaf) {
    size_t keep = std::min<size_t>(leaf.size(), 64);
    while (keep > 0 && keep < leaf.size() && (uint8_t(leaf[keep]) & 0xC0) == 0x80) --keep;   // whole UTF-8 chars
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) random64());
    return "." + leaf.substr(0, keep) + "." + hex + ".tmp";
}

// a test's injected failure at `step`: its errno value (0 = none)
int injected(const std::function<int(const char*)>* fault, const char* step) {
    return fault && *fault ? (*fault)(step) : 0;
}

bool split_path(const std::string& path, std::string& dir, std::string& leaf, std::string& error) {
    const size_t cut = path.find_last_of(
#ifdef _WIN32
        "/\\"
#else
        "/"
#endif
    );
    dir = cut == std::string::npos ? std::string() : path.substr(0, cut == 0 ? 1 : cut);
    leaf = cut == std::string::npos ? path : path.substr(cut + 1);
    if (leaf.empty() || leaf == "." || leaf == "..") { error = "session file: " + path + " names no file"; return false; }
    return true;
}

#ifdef _WIN32
// paths reach the engine as UTF-8 (the server writes its commands as UTF-8); invalid UTF-8 is refused, not replaced
bool wide(const std::string& s, std::wstring& w) {
    w.clear();
    if (s.empty()) return true;
    if (s.size() > (size_t) INT_MAX) return false;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    w.assign((size_t) n, L'\0');
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), w.data(), n) == n;
}

SessionError win_kind(DWORD code) {
    switch (code) {
        case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: case ERROR_FILE_TOO_LARGE: return SessionError::storage;
        case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY: return SessionError::memory;
        default: return SessionError::io;
    }
}

std::string last_error(DWORD code = GetLastError()) {
    char msg[256] = {};
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, msg,
                                   sizeof msg, nullptr);
    std::string s(msg, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s.empty() ? "error " + std::to_string(code) : s;
}

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (CREATE_NEW: never an existing file or link)
    bool create_new(const std::wstring& path) {
        h_ = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        return true;
    }
    // a session to restore: the name itself is opened, never what a link or reparse point there points to; it must be
    // an ordinary disk file with one name
    bool open_session(const std::string& path, uint64_t& size) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD code = GetLastError();
            missing_ = code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND;
            kind_ = win_kind(code); error_ = last_error(code);
            return false;
        }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h_, &info)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { refused_ = true; error_ = "a link or reparse point, not a file"; return false; }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || GetFileType(h_) != FILE_TYPE_DISK) {
            refused_ = true;
            error_ = "not a regular file";
            return false;
        }
        if (info.nNumberOfLinks != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        size = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                         nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD code = GetLastError();
            missing_ = code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND;
            kind_ = win_kind(code); error_ = last_error(code);
            return false;
        }
        LARGE_INTEGER s{};
        if (!GetFileSizeEx(h_, &s)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        size = (uint64_t) s.QuadPart;
        return true;
    }
    bool is_open() const { return h_ != INVALID_HANDLE_VALUE; }
    bool direct() const { return false; }
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            DWORD w = 0;
            const DWORD want = (DWORD) std::min<size_t>(n, size_t(1) << 30);
            if (!WriteFile(h_, p, want, &w, nullptr) || w == 0) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
            p += w; n -= w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        DWORD r = 0;
        if (!ReadFile(h_, p, (DWORD) std::min<size_t>(n, size_t(1) << 30), &r, nullptr)) {
            { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
            return -1;
        }
        return (long long) r;
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) offset;
        if (!SetFilePointerEx(h_, at, nullptr, FILE_BEGIN)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        while (n) {
            const long long r = read_some(p, n);
            if (r <= 0) { if (r == 0) error_ = "file ends early"; return false; }
            p += r; n -= (size_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) n;
        if (SetFilePointerEx(h_, at, nullptr, FILE_BEGIN) && SetEndOfFile(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool sync() {
        if (FlushFileBuffers(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool close() {
        if (h_ == INVALID_HANDLE_VALUE) return true;
        const bool ok = CloseHandle(h_) != 0;
        if (!ok) { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        h_ = INVALID_HANDLE_VALUE;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    SessionError kind_ = SessionError::io;
    bool refused_ = false;
    bool missing_ = false;
    std::string error_;
};

// Where the file is published.  MoveFileExW replaces an existing destination (std::rename does not on Windows); the
// replacement is a rename on one volume, but Windows promises no transaction on every filesystem.  A directory cannot
// be flushed on Windows: the file's data was flushed (FlushFileBuffers) before the move, and the move is write-through.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir, leaf;
        if (!split_path(path, dir, leaf, error)) return false;
        std::wstring wdir, wleaf;
        if (!wide(dir, wdir) || !wide(leaf, wleaf)) { error = "session file: the path is not valid UTF-8"; return false; }
        prefix_ = wdir.empty() ? std::wstring() : (wdir.back() == L'\\' || wdir.back() == L'/' ? wdir : wdir + L"\\");
        final_ = prefix_ + wleaf;
        leaf_ = leaf;
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            std::wstring name;
            temp_leaf_ = temp_name(leaf_);
            wide(temp_leaf_, name);
            temp_ = prefix_ + name;
            if (f.create_new(temp_)) { own_ = true; return true; }
            if (GetLastError() != ERROR_FILE_EXISTS && GetLastError() != ERROR_ALREADY_EXISTS) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool, bool new_entry, SessionStatus& st, const std::function<int(const char*)>* fault) {
        if (const int e = injected(fault, "rename")) { error = std::strerror(e); st.error = errno_kind(e); return false; }
        const DWORD flags = MOVEFILE_WRITE_THROUGH | (new_entry ? 0 : MOVEFILE_REPLACE_EXISTING);
        if (MoveFileExW(temp_.c_str(), final_.c_str(), flags)) {
            own_ = false;
            st.published = true;
            // Windows has no folder flush; a test can still make this step fail after the move
            if (const int e = injected(fault, "dir_flush")) {
                error = std::string("flushing the directory: ") + std::strerror(e);
                st.error = errno_kind(e);
                return false;
            }
            return true;
        }
        const DWORD c = GetLastError();
        st.error = win_kind(c);
        error = last_error(c);
        return false;
    }
    SessionError kind() const { return SessionError::io; }
    explicit Publisher(SessionStatus& status) : status_(status) {}
    ~Publisher() {
        if (own_ && !DeleteFileW(temp_.c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND)
            status_.unremoved_temp = std::move(temp_leaf_);
    }
private:
    SessionStatus& status_;
    std::string temp_leaf_;
    std::wstring prefix_, final_, temp_;
    std::string leaf_;
    bool own_ = false;
};

bool free_space(const std::string& path, uint64_t& out) {
    std::wstring w;
    if (!wide(session_free_space_dir(path, true), w)) return false;
    ULARGE_INTEGER avail{};
    if (!GetDiskFreeSpaceExW(w.empty() ? nullptr : w.c_str(), &avail, nullptr, nullptr)) return false;
    out = avail.QuadPart;
    return true;
}
#else
#ifndef O_DIRECT
#define O_DIRECT 0            // not offered by this system: buffered I/O
#endif

bool buffered_forced() {
    const char* e = std::getenv("STRATA_SESSION_BUFFERED");
    return e != nullptr && e[0] == '1';
}

static_assert(sizeof(off_t) >= 8, "session files need 64-bit file offsets (large-file support)");

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (O_CREAT|O_EXCL: never an existing file or link), readable by its owner only
    bool create_new(int dirfd, const std::string& name) {
        fd_ = ::openat(dirfd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        try_direct();
        return true;
    }
    // a session to restore: the name itself is opened, never what a symbolic link there points to; it must be a
    // regular file with one name (no hard link to a file elsewhere).  Checked on the opened descriptor.
    bool open_session(const std::string& path, uint64_t& size) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);   // NONBLOCK: a FIFO cannot hang
        if (fd_ < 0) {
            missing_ = errno == ENOENT;
            refused_ = errno == ELOOP;
            kind_ = errno_kind(errno);
            error_ = errno == ELOOP ? std::string("a symbolic link, not a file") : std::string(std::strerror(errno));
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { refused_ = true; error_ = "not a regular file"; return false; }
        if (st.st_nlink != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0) ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
        size = (uint64_t) st.st_size;
        try_direct();
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) { missing_ = errno == ENOENT; kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { error_ = "not a regular file"; return false; }
        size = (uint64_t) st.st_size;
        return true;
    }
    bool is_open() const { return fd_ >= 0; }
    bool direct() const { return direct_; }
#if defined(__linux__) && defined(POSIX_FADV_WILLNEED)
    void hint_page(size_t bytes) const {
        (void)::posix_fadvise(fd_, 0, off_t(bytes), POSIX_FADV_WILLNEED);
    }
#endif
#ifdef __linux__
    // Restore may have just populated this page. Bypass the cache only for
    // cold or partially resident donors; the hint never replaces the read.
    void prefer_cached_page(size_t n) {
        if (!direct_ || !n || n > SnapshotPage::max_bytes) return;
        const long step = ::sysconf(_SC_PAGESIZE);
        if (step < long(kAlign)) return;
        unsigned char present[SnapshotPage::max_bytes / kAlign];
        void* addr = ::mmap(nullptr, n, PROT_NONE, MAP_PRIVATE, fd_, 0);
        if (addr == MAP_FAILED) return;
        const bool ok = ::mincore(addr, n, present) == 0;
        ::munmap(addr, n);
        if (ok && std::all_of(present, present + 1 + (n - 1) / step,
                              [](unsigned char v) { return v & 1; })) leave_direct();
    }
#endif
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            const ssize_t w = ::write(fd_, p, n);
            if (w < 0 && errno == EINTR) continue;
            // a filesystem that took O_DIRECT at open but refuses this transfer: nothing was written, go buffered
            if (w < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (w <= 0) { kind_ = w < 0 ? errno_kind(errno) : SessionError::io; error_ = w < 0 ? std::strerror(errno) : "short write"; return false; }
            p += w; n -= (size_t) w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        for (;;) {
            const ssize_t r = ::read(fd_, p, n);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (r < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
            return (long long) r;
        }
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        while (n) {
            const ssize_t r = ::pread(fd_, p, n, (off_t) offset);
            if (r < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { kind_ = r < 0 ? errno_kind(errno) : SessionError::io; error_ = r < 0 ? std::strerror(errno) : "file ends early"; return false; }
            p += r; n -= (size_t) r; offset += (uint64_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        if (::ftruncate(fd_, (off_t) n) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool sync() {
        if (::fsync(fd_) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool close() {
        if (fd_ < 0) return true;
        const bool ok = ::close(fd_) == 0;
        if (!ok) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
        fd_ = -1;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    // O_DIRECT is switched on the open descriptor: a filesystem that refuses it (EINVAL, e.g. tmpfs) keeps buffered
    // I/O, and the file is never opened twice
    void try_direct() {
        if (O_DIRECT == 0 || buffered_forced()) return;
        const int fl = ::fcntl(fd_, F_GETFL);
        direct_ = fl >= 0 && ::fcntl(fd_, F_SETFL, fl | O_DIRECT) == 0;
    }
    bool leave_direct() {
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
        direct_ = false;
        return true;
    }
    int fd_ = -1;
    bool direct_ = false, missing_ = false, refused_ = false;
    SessionError kind_ = SessionError::io;
    std::string error_;
};

// The destination directory is opened once; the temporary file is created in it exclusively, renamed over the
// final name in the same directory (a symbolic link at the final name is replaced, never written through), and the
// directory is flushed after the rename so the new name survives a power loss.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir;
        if (!split_path(path, dir, leaf_, error)) return false;
        dirfd_ = ::open(dir.empty() ? "." : dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dirfd_ < 0) {
            kind_ = errno_kind(errno);
            error = "session file: cannot open the directory of " + path + ": " + std::strerror(errno);
            return false;
        }
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            temp_ = temp_name(leaf_);
            if (f.create_new(dirfd_, temp_)) { own_ = true; return true; }
            if (errno != EEXIST) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool durable, bool new_entry, SessionStatus& st, const std::function<int(const char*)>* fault) {
        int e = injected(fault, "rename");
        if (!e) {
            if (new_entry) e = snapshot_publish_new(dirfd_, temp_.c_str(), leaf_.c_str(), st.published);
            else if (::renameat(dirfd_, temp_.c_str(), dirfd_, leaf_.c_str()) != 0) e = errno;
        }
        if (e) {
            error = std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        own_ = false;
        st.published = true;   // the new file is at its name now: a failure below cannot bring the old one back
        if (!durable) return true;
        e = injected(fault, "dir_flush");
        if (!e && ::fsync(dirfd_) != 0) e = errno;
        if (e == EINVAL) { st.dir_flush_unsupported = true; return true; }   // this filesystem cannot flush a folder
        if (e) {
            error = std::string("flushing the directory: ") + std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        return true;
    }
    SessionError kind() const { return kind_; }
    explicit Publisher(SessionStatus& status) : status_(status) {}
    ~Publisher() {
        if (own_ && ::unlinkat(dirfd_, temp_.c_str(), 0) < 0 && errno != ENOENT)
            status_.unremoved_temp = std::move(temp_);
        if (dirfd_ >= 0) ::close(dirfd_);
    }
private:
    SessionStatus& status_;
    int dirfd_ = -1;
    std::string leaf_, temp_;
    bool own_ = false;
    SessionError kind_ = SessionError::io;
};

bool free_space(const std::string& path, uint64_t& out) {
    struct statvfs s {};
    if (::statvfs(session_free_space_dir(path, false).c_str(), &s) != 0) return false;
    out = (uint64_t) s.f_bavail * (uint64_t) s.f_frsize;
    return true;
}
#endif

// Preserve the codec's UTF-8 spelling, including a Windows drive or UNC prefix.
std::string page_dir(const std::string& path) {
#ifdef _WIN32
    return path.substr(0, path.find_last_of("/\\") + 1);
#else
    return path.substr(0, path.rfind('/') + 1);
#endif
}

class FileSink {
public:
    explicit FileSink(RawFile& f) : buf_(aligned_block()), f_(f) {}
    void pages(SnapshotPageWriter& writer, const std::string& path, bool durable, uint64_t spare, uint64_t due) {
        writer_ = &writer;
        dir_ = page_dir(path);
        durable_ = durable;
        spare_ = spare;
        due_ = due;
        // Divide the existing block, not another full buffer per layer.
        inline_block_ = kBlock - 2 * SnapshotPage::max_bytes;
    }
    bool ok() const { return buf_ != nullptr; }
    std::string error() const {
        if (!buf_) return "out of memory for the write buffer";
        return fault_ ? fault_msg_ : f_.error();
    }
    SessionError kind() const { return buf_ ? (fault_ ? fault_kind_ : f_.kind()) : SessionError::memory; }
    // room in the block for in-place production (avoids a staging copy)
    uint8_t* span(size_t& room) {
        room = inline_block_ - used_;
        if (writer_ && next_ < writer_->pages.size()) {
            const auto& page = writer_->pages[next_];
            if (total_ >= page.offset) {
                room = size_t(page.bytes - (total_ - page.offset));
                return buf_.get() + inline_block_ + (total_ - page.offset);
            }
            room = std::min(room, size_t(page.offset - total_));
        }
        return buf_.get() + used_;
    }
    bool commit(size_t n) {
        if (writer_ && next_ < writer_->pages.size()) {
            auto& page = writer_->pages[next_];
            if (total_ >= page.offset) {
                total_ += n;
                if (total_ != page.offset + page.bytes) return true;
                if (!save_page(page)) return false;
                skipped_ += page.bytes;
                ++next_;
                if (progress) (*progress)(total_, expected);
                return true;
            }
        }
        used_ += n;
        total_ += n;
        return used_ < inline_block_ || drain();
    }
    bool write(const void* p, size_t n) {
        const uint8_t* s = static_cast<const uint8_t*>(p);
        while (n) {
            size_t room = 0;
            uint8_t* d = span(room);
            const size_t c = std::min(room, n);
            std::memcpy(d, s, c);
            if (!commit(c)) return false;
            s += c; n -= c;
        }
        return true;
    }
    // last block padded to the alignment for direct I/O, then the file cut back to its exact size and flushed
    bool finish(bool durable) {
        if (!f_.is_open()) return false;
        if (!fault_ && used_ && write_fault) fail_with(write_fault);
        if (fault_) { f_.close(); return false; }
        const size_t padded = f_.direct() ? (used_ + kAlign - 1) / kAlign * kAlign : used_;
        std::memset(buf_.get() + used_, 0, padded - used_);
        bool ok = f_.write_all(buf_.get(), padded);
        if (ok && used_ && progress) (*progress)(total_, expected);   // the last, partial block
        ok = ok && (padded == used_ || f_.truncate(total_ - skipped_));
        if (ok && durable && phase) phase("flush", total_);
        if (ok && durable && flush_fault) { fail_with(flush_fault); ok = false; }
        ok = ok && (!durable || f_.sync());
        ok = f_.close() && ok;
        return ok;
    }
    std::optional<Ticker> progress;
    SessionPhase phase;
    uint64_t expected = 0;
    std::function<bool()> cancelled;
    int write_fault = 0, flush_fault = 0;   // tests: errno values injected at the first block write / the file flush
private:
    bool save_page(SnapshotPage& page) {
        if (cancelled && cancelled()) { fail_with(ECANCELED); return false; }
        if (write_fault) { fail_with(write_fault); return false; }
        const auto* data = buf_.get() + inline_block_;
        if (page.owner != writer_->serial) {
            RawFile old;
            uint64_t size = 0;
            auto* other = buf_.get() + inline_block_ + SnapshotPage::max_bytes;
            if (old.open_session(dir_ + page.name(), size) && size == page.bytes) {
#ifdef __linux__
                old.prefer_cached_page(size_t(size));
#endif
                if (old.read_at(0, other, size_t(size)) && !std::memcmp(data, other, size_t(size))) return true;
            }
            old.close();
            // An earlier replacement may already have evicted a file. Credit
            // only actual free space, before asking the LRU for another page.
            if (page.bytes > spare_ && next_) {
                uint64_t avail;
                if (free_space(dir_ + page.name(), avail) && avail > due_) spare_ = avail - due_;
            }
            if (page.bytes > spare_ || !writer_->replace(next_)) { fail_with(ENOSPC); return false; }
            spare_ -= page.bytes;
        } else {
            due_ -= page.bytes;
        }
        // These names are private until the sidecar commit. An exclusive
        // create and a file flush suffice: the session rename syncs the dir.
        RawFile block;
#ifdef _WIN32
        std::wstring path;
        if (!wide(dir_ + page.name(), path) || !block.create_new(path)) {
#else
        if (!block.create_new(AT_FDCWD, dir_ + page.name())) {
#endif
            fail_with(block.kind() == SessionError::storage ? ENOSPC : EIO);
            return false;
        }
        page.created = true;
        if (block.write_all(data, size_t(page.bytes)) && (!durable_ || block.sync()) && block.close()) return true;
        fail_with(block.kind() == SessionError::storage ? ENOSPC : EIO);
        return false;
    }
    SnapshotPageWriter* writer_ = nullptr;
    std::string dir_;
    size_t next_ = 0, inline_block_ = kBlock;
    uint64_t skipped_ = 0, spare_ = 0;
    uint64_t due_ = 0;   // disk floor plus unflushed bytes charged at preflight
    bool durable_ = false;
    void fail_with(int e) { fault_ = true; fault_kind_ = errno_kind(e); fault_msg_ = std::strerror(e); }
    bool drain() {
        if (cancelled && cancelled()) { fail_with(ECANCELED); return false; }
        if (write_fault) { fail_with(write_fault); return false; }
        if (!f_.write_all(buf_.get(), used_)) return false;
        if (writer_) due_ -= used_;
        used_ = 0;
        if (progress) (*progress)(total_, expected);
        return true;
    }
    Aligned buf_;
    RawFile& f_;
    bool fault_ = false;
    SessionError fault_kind_ = SessionError::io;
    std::string fault_msg_;
    size_t used_ = 0;
    uint64_t total_ = 0;
};

// Present the original v2 byte stream to both the checked parser and
// the replay pass. Open at most one page file at a time. The store lease
// holds every referenced page until the device restore has completed.
class SessionInput {
public:
    bool open(const std::string& path, uint64_t& size, std::shared_ptr<const SnapshotPages> pages) {
        if (!base_.open_session(path, size)) return false;
        if (!pages || pages->empty()) return true;
        pages_ = std::move(pages);
        dir_ = page_dir(path);
        uint64_t end = 0, skip = 0;
        for (const auto& page : *pages_) {
            if (page.offset < end || page.offset > size || !page.bytes || page.bytes > SnapshotPage::max_bytes ||
                page.skipped != skip || UINT64_MAX - size < page.bytes) return bad_map();
            skip += page.bytes;
            size += page.bytes;
            end = page.offset + page.bytes;
        }
        size_ = size;
        return true;
    }
    bool direct() const { return !pages_ && base_.direct(); }
    bool refused() const { return page_error_ == SessionError::invalid || base_.refused(); }
    SessionError kind() const { return page_error_ == SessionError::none ? base_.kind() : page_error_; }
    std::string error() const { return page_error_ == SessionError::none ? base_.error() : page_message_; }
    long long read_some(uint8_t* dst, size_t n) {
        if (!pages_) return base_.read_some(dst, n);
        n = size_t(std::min<uint64_t>(n, size_ - cursor_));
        if (!read_at(cursor_, dst, n)) return -1;
        cursor_ += n;
        return (long long)n;
    }
    bool read_at(uint64_t at, uint8_t* dst, size_t n) {
        if (!pages_) return base_.read_at(at, dst, n);
        auto it = std::lower_bound(pages_->begin(), pages_->end(), at,
            [](const SnapshotPage& p, uint64_t x) { return p.offset + p.bytes <= x; });
#if defined(__linux__) && defined(POSIX_FADV_WILLNEED)
        // Unaligned pages can fall back to buffered I/O. Each has its own
        // file, so kernel read-ahead stops at every page boundary. Hint only
        // within this window; the actual reads and checks below still decide.
        for (auto p = it; p != pages_->end() && p->offset < at + n; ++p) {
            if (p->offset < at) continue;
            const size_t pos = size_t(p->offset - at);
            if (uintptr_t(dst + pos) % kAlign == 0) continue;
            RawFile hint;
            uint64_t size = 0;
            if (hint.open_session(dir_ + p->name(), size) && size == p->bytes)
                hint.hint_page(size_t(std::min<uint64_t>(size, n - pos)));
        }
#endif
        while (n) {
            size_t step = n;
            if (it == pages_->end() || at < it->offset) {
                const uint64_t skip = it == pages_->end() ? pages_->back().skipped + pages_->back().bytes : it->skipped;
                if (it != pages_->end()) step = size_t(std::min<uint64_t>(step, it->offset - at));
                if (!base_.read_at(at - skip, dst, step)) return false;
            } else {
                RawFile file;
                uint64_t size = 0;
                step = size_t(std::min<uint64_t>(step, it->offset + it->bytes - at));
                if (!file.open_session(dir_ + it->name(), size)) return page_failure(file);
                if (size != it->bytes) return bad_map();
                if (!file.read_at(at - it->offset, dst, step)) return page_failure(file);
                ++it;
            }
            dst += step;
            at += step;
            n -= step;
        }
        return true;
    }
private:
    bool bad_map() {
        page_error_ = SessionError::invalid;
        page_message_ = "missing or invalid snapshot page";
        return false;
    }
    bool page_failure(const RawFile& file) {
        // Only a proven bad page should retire the snapshot that references it.
        if (file.missing() || file.refused()) return bad_map();
        page_error_ = file.kind();
        page_message_ = file.error();
        return false;
    }
    RawFile base_;
    std::shared_ptr<const SnapshotPages> pages_;
    std::string dir_;
    uint64_t cursor_ = 0, size_ = 0;
    SessionError page_error_ = SessionError::none;
    std::string page_message_;
};
} // namespace

struct SessionReadStream::Data {
    struct Range { uint64_t at; size_t bytes; };
    std::unordered_map<const ConversationBuffer*, Range> ranges;
    std::unique_ptr<SessionInput> file;
    Aligned buffer;
    size_t block = 0, cached = SIZE_MAX;
    uint64_t size = 0, left = 0;
    std::vector<uint64_t> hashes;
    SessionProgress progress;
    const char* fault = nullptr;
    bool corrupt = false;

    bool charge(uint64_t count, size_t unit) {
        if (unit && count > left / unit) return false;
        left -= count * unit;
        return true;
    }
};

SessionReadStream::SessionReadStream() = default;
SessionReadStream::~SessionReadStream() = default;
void SessionReadStream::close() { data_.reset(); }
bool SessionReadStream::failed() const { return data_ && data_->fault; }
bool SessionReadStream::invalid() const { return data_ && data_->corrupt; }
const char* SessionReadStream::error() const { return failed() ? data_->fault : ""; }

size_t SessionReadStream::size(const ConversationBuffer& part) const {
    if (!data_) return part.size();
    const auto it = data_->ranges.find(&part);
    return it == data_->ranges.end() ? SIZE_MAX : it->second.bytes;
}

const uint8_t* SessionReadStream::window(const ConversationBuffer& part, size_t off, size_t& bytes) const {
    if (!data_ || failed()) return nullptr;
    auto& d = *data_;
    const auto it = d.ranges.find(&part);
    if (it == d.ranges.end() || off >= it->second.bytes || bytes > it->second.bytes - off) {
        d.fault = "invalid split K/V range";
        return nullptr;
    }
    if (cancelled && cancelled()) { d.fault = "split restore cancelled"; return nullptr; }
    const uint64_t pos = it->second.at + off;
    const size_t index = size_t(pos / d.block);
    const size_t within = size_t(pos % d.block);
    if (index != d.cached) {
        const uint64_t start = pos - within;
        const size_t n = size_t(std::min<uint64_t>(d.block, d.size - start));
        if (!d.file->read_at(start, d.buffer.get(), n)) {
            d.corrupt = d.file->refused();
            d.fault = "split K/V read failed";
            return nullptr;
        }
        if (index >= d.hashes.size() || session_hash64(d.buffer.get(), n, 0) != d.hashes[index]) {
            d.corrupt = true;
            d.fault = "split K/V block changed after validation";
            return nullptr;
        }
        d.cached = index;
        if (d.progress) d.progress(start + n, d.size);
        if (cancelled && cancelled()) { d.fault = "split restore cancelled"; return nullptr; }
    }
    bytes = std::min(bytes, d.block - within);
    return d.buffer.get() + within;
}

namespace {
class FileSource {
public:
    // Two aligned halves of the existing block, not a second allocation on
    // top of the peak that was admitted. The header is always synchronous.
    FileSource(SessionInput& f, bool pipeline, uint8_t* probe)
        : buf_(probe ? Aligned{} : read_block(pipeline)), f_(f), block_(pipeline ? kBlock / 2 : kBlock),
          data_(probe ? probe : buf_.get()) {}
    ~FileSource() { join(); }
    void join() {
        if (!ahead_) return;
        {
            std::lock_guard<std::mutex> lock(ahead_->mu);
            ahead_->stop = true;
        }
        ahead_->cv.notify_one();
        ahead_->worker.join();
        ahead_.reset();
    }
    uint64_t position() const { return total_ - have_ + at_; }
    size_t block_size() const { return block_; }
    void scan(SessionReadStream::Data& stream, const std::function<bool()>& stop) {
        scan_ = &stream;
        stop_ = &stop;
        stream.hashes.push_back(session_hash64(data_, have_, 0));
    }
    Aligned release() { join(); return std::move(buf_); }
    bool hash_part(SessionHasher& hash, size_t n) {
        while (n) {
            if (at_ == have_ && !fill()) return false;
            const size_t c = std::min(n, have_ - at_);
            hash.update(data_ + at_, c);
            at_ += c;
            n -= c;
        }
        return true;
    }
    void prefetch() {
        if (block_ == kBlock || total_ >= expected || have_ != block_) return;
        try {
            auto& a = ahead_.emplace();
            a.next = buf_.get() + block_;
            a.worker = std::thread([this] { pump(); });
        } catch (const std::system_error&) {
            ahead_.reset();   // no worker: keep reading on the caller
        } catch (const std::bad_alloc&) {
            ahead_.reset();
        }
    }
    // A streaming caller must verify the header before admission, but cannot
    // afford a whole block until then. Keep the aligned probe as the start
    // of block zero so the disk, progress and second-pass hashes agree.
    bool admitted() {
        if (buf_) return true;
        const auto* prefix = data_;
        buf_ = read_block(block_ != kBlock);
        data_ = buf_.get();
        if (!data_) return false;
        std::memcpy(data_, prefix, have_);
        if (have_ < expected) have_ = fetch(data_, have_);
        total_ = have_;
        if (progress && total_) (*progress)(total_, expected);
        return have_ >= at_;
    }
    bool ok() const { return data_ != nullptr; }
    std::string error() const { return data_ ? f_.error() : std::string("out of memory for the read buffer"); }
    SessionError kind() const { return data_ ? f_.kind() : SessionError::memory; }
    bool read(void* p, size_t n) {
        uint8_t* d = static_cast<uint8_t*>(p);
        while (n) {
            if (at_ == have_ && !fill()) return false;
            const size_t c = std::min(n, have_ - at_);
            std::memcpy(d, data_ + at_, c);
            at_ += c; d += c; n -= c;
        }
        return true;
    }
    std::optional<Ticker> progress;
    uint64_t expected = 0;
private:
    size_t fetch(uint8_t* dst, size_t n = 0) {
        const size_t end = buf_ ? block_ : kAlign;
        while (n < end) {
            const long long r = f_.read_some(dst + n, end - n);
            if (r < 0) return 0;
            if (r == 0) break;
            n += (size_t) r;
            if (f_.direct() && n % kAlign) break;
        }
        return n;
    }
    // After startup only the worker touches the file, until it hands over
    // an error or EOF. Parsing, hashing and publishing stay on the reader.
    struct Ahead {
        std::mutex mu;
        std::condition_variable cv;
        std::thread worker;
        std::exception_ptr error;
        uint8_t* next = nullptr;
        size_t size = 0;
        bool ready = false, stop = false;
    };
    void pump() {
        auto& a = *ahead_;
        std::unique_lock<std::mutex> lock(a.mu);
        for (bool first = true; ; first = false) {
            a.cv.wait(lock, [&] { return a.stop || !a.ready; });
            if (a.stop) return;
            lock.unlock();
            try {
                // A reader started after the request sweep inherits the host's CPU.
                if (first) strata::aux_cpus::pin_current_thread();
                a.size = fetch(a.next);
            } catch (...) { a.size = 0; a.error = std::current_exception(); }
            lock.lock();
            a.ready = true;
            a.cv.notify_one();
            if (a.size < block_) return;
        }
    }
    SessionReadStream::Data* scan_ = nullptr;
    const std::function<bool()>* stop_ = nullptr;
    bool fill() {
        if (stop_ && *stop_ && (*stop_)()) { join(); return false; }
        at_ = 0;
        if (ahead_) {
            if (total_ >= expected || have_ < block_) return false;
            auto& a = *ahead_;
            std::unique_lock<std::mutex> lock(a.mu);
            a.cv.wait(lock, [&] { return a.ready; });
            if (a.error) std::rethrow_exception(a.error);
            std::swap(data_, a.next);
            have_ = a.size;
            if (have_ == block_ && expected - total_ > have_) {
                a.ready = false;
                a.cv.notify_one();
            }
        } else {
            have_ = fetch(data_);
        }
        const uint64_t before = total_;
        total_ += have_;
        if (scan_ && have_) scan_->hashes.push_back(session_hash64(data_, have_, 0));
        if (buf_ && progress && total_ > before) (*progress)(total_, expected);
        return have_ > 0;
    }
    Aligned buf_;
    SessionInput& f_;
    const size_t block_;
    uint8_t* data_;
    std::optional<Ahead> ahead_;
    size_t at_ = 0, have_ = 0;
    uint64_t total_ = 0;
};

// ---- serialization: the same walk counts (f == nullptr) and writes
struct Out {
    FileSink* f = nullptr;
    SessionHasher* hash = nullptr;
    uint64_t n = 0;
    bool ok = true, overflow = false;
    SnapshotPages* pages = nullptr;       // sizing pass only
    uint64_t origin = kHeader, part_id = 0;
    void count(uint64_t c) {
        if (c > UINT64_MAX - n) { overflow = true; ok = false; return; }
        n += c;
    }
    void raw(const void* p, size_t c) {
        count(c);
        if (!f || !ok || !c) return;
        if (hash) hash->update(p, c);
        ok = f->write(p, c);
    }
    void u64(uint64_t v) { raw(&v, 8); }
    void i64(int64_t v) { raw(&v, 8); }
    template<class T> void vec(const std::vector<T>& v) { u64(v.size()); raw(v.data(), v.size() * sizeof(T)); }
    // Keep partial groups, wrapped rings and the moving index row inline.
    // A group spans whole native pages; its logical offset can change when
    // checkpoint lengths change, but its part and token boundary do not.
    void plan(size_t bytes, int64_t cells, int64_t page, size_t tokens) {
        const uint64_t part = ++part_id;
        if (!pages || !bytes || cells <= 0 || page <= 0 || cells < int64_t(tokens) ||
            cells % page || bytes % cells) return;
        const uint64_t stride = bytes / cells;
        const uint64_t step = SnapshotPage::max_bytes / stride / page * page;
        if (!step || step > tokens) return;
        const uint64_t group = step * stride;
        for (uint64_t t = step; t <= tokens; t += step)
            pages->push_back({origin + n + (t - step) * stride, group, part, t});
    }
    void buffer(const ConversationBuffer& b, const ConversationKv& k, size_t tokens) {
        u64(b.size());
        plan(b.size(), k.cells, k.page_size, tokens);
        b.visit(0, b.size(), [&](const uint8_t* p, size_t c, size_t) { raw(p, c); return ok; });
    }
    // a K/V part pulled from its owner straight into the file block (sizing pass: counted, never read)
    void source(const SessionKvSource& s, size_t part, size_t tokens) {
        const size_t size = s.sizes[part];
        u64(size);
        plan(size, s.cells, s.page_size, part < 4 ? tokens : 0);
        if (!f) { count(size); return; }
        for (size_t at = 0; at < size && ok;) {
            size_t room = 0;
            uint8_t* d = f->span(room);
            const size_t c = std::min(room, size - at);
            if (!s.read || !s.read(part, at, d, c)) {
                ok = false;
                read_failed = true;
                if (s.error) read_error = s.error();
                return;
            }
            if (hash) hash->update(d, c);
            count(c);
            ok = ok && f->commit(c);
            at += c;
        }
    }
    bool read_failed = false;
    std::string read_error;
};

void put_kv_header(Out& o, int format, int64_t cells, int64_t heads, int64_t head_dim, int64_t page_size,
                   int64_t pooled_rows, int64_t idx_dim) {
    for (int64_t v : {int64_t(format), cells, heads, head_dim, page_size, pooled_rows, idx_dim}) o.i64(v);
}

void put_checkpoint(Out& o, const ConversationCheckpoint& c) {
    o.vec(c.ids);
    o.u64(c.imgs.size());
    for (const auto& k : c.imgs) { o.i64(k.start); o.u64(k.hash); }
    o.vec(ckpt_gdn(c)); o.vec(ckpt_ple(c)); o.vec(ckpt_tails(c)); o.vec(ckpt_dead(c)); o.vec(ckpt_block_pos(c));
    o.u64(c.used);
}

void put_payload(Out& o, const SavedConversation& s, const std::vector<SessionKvSource>* sources = nullptr) {
    for (int64_t g : s.geometry) o.i64(g);
    o.i64(s.layer_lo); o.i64(s.layer_hi); o.u64(s.cvec ? 1 : 0);
    put_checkpoint(o, s.live);
    o.u64(s.checkpoints.size());
    for (const auto& c : s.checkpoints) put_checkpoint(o, c);
#ifdef STRATA_WITH_LOOP
    constexpr uint64_t kLoopKeyMagic = 0x4c4f4f504b455931ull;   // "LOOPKEY1"
#endif
    if (sources) {
        o.u64(sources->size());
        for (const auto& k : *sources) {
            put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
            for (size_t part = 0; part < 5; ++part) o.source(k, part, s.live.ids.size());
        }
#ifdef STRATA_WITH_LOOP
        if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
        return;
    }
    o.u64(s.kv.size());
    for (const auto& k : s.kv) {
        put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
        const auto n = s.live.ids.size();
        o.buffer(k.k, k, n); o.buffer(k.v, k, n);
        o.buffer(k.k_scale, k, n); o.buffer(k.v_scale, k, n); o.buffer(k.pooled, k, 0);
    }
#ifdef STRATA_WITH_LOOP
    if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
}

// ---- parsing: every count is checked against the bytes left and the caller's limits before anything is allocated
struct In {
    FileSource* f;
    SessionHasher hash;
    uint64_t left;
    std::string& error;
    const SessionReadLimits& limits;
    SessionError kind = SessionError::invalid;
    size_t kv_layer = 0;
    bool split_frame = false;
    SessionReadStream::Data* stream = nullptr;
    bool charge(uint64_t n, size_t unit) {
        if (!stream || stream->charge(n, unit)) return true;
        kind = SessionError::memory;
        return fail("not enough RAM for split session metadata");
    }
    bool fail(const std::string& m) { if (error.empty()) error = "session file: " + m; return false; }
    bool raw(void* p, size_t c) {
        if (c > left) return fail("payload ends early");
        if (c && !f->read(p, c)) { kind = f->kind(); return fail("read error: " + f->error()); }
        hash.update(p, c);
        left -= c;
        return true;
    }
    bool u64(uint64_t& v) { return raw(&v, 8); }
    bool i64(int64_t& v) { return raw(&v, 8); }
    // `elem`: the fewest file bytes one element takes; `limit`: the most elements the caller accepts
    bool count(uint64_t& n, size_t elem, uint64_t limit = UINT64_MAX) {
        if (!u64(n)) return false;
        if (elem && n > left / elem) return fail("element count exceeds the payload");
        if (n > limit) return fail("element count " + std::to_string(n) + " exceeds this engine's limit " +
                                   std::to_string(limit));
        if (n > (uint64_t) std::numeric_limits<size_t>::max() / (elem ? elem : 1)) return fail("element count too large");
        return true;
    }
    template<class T> bool vec(std::vector<T>& v, uint64_t limit = UINT64_MAX) {
        uint64_t n = 0;
        if (!count(n, sizeof(T), limit) || !charge(n, sizeof(T))) return false;
        v.resize((size_t) n);
        return raw(v.data(), (size_t) n * sizeof(T));
    }
    bool buffer(ConversationBuffer& b, size_t part) {
        uint64_t n = 0;
        const uint64_t limit = kv_layer < limits.max_kv_bytes.size() ? limits.max_kv_bytes[kv_layer][part] : UINT64_MAX;
        if (!count(n, 1, limit)) return false;
        b = {};
        if (stream) {
            if (!charge(1, sizeof(SessionReadStream::Data::Range) + 64)) return false;
            stream->ranges.emplace(&b, SessionReadStream::Data::Range{f->position(), size_t(n)});
            if (!f->hash_part(hash, size_t(n))) {
                kind = f->kind();
                return fail("split K/V scan interrupted: " + f->error());
            }
            left -= n;
            return true;
        }
        // raw() fills each segment before hashing it. A short read discards
        // the entire temporary image, including any untouched segments.
        if (split_frame) b.resize_for_overwrite((size_t) n);
        else b.resize((size_t) n);
        return b.visit(0, b.size(), [&](uint8_t* p, size_t c, size_t) { return raw(p, c); });
    }
};

bool get_checkpoint(In& in, ConversationCheckpoint& c) {
    if (!in.vec(c.ids, in.limits.max_tokens)) return false;
    uint64_t n = 0;
    if (!in.count(n, 16, in.limits.max_tokens) || !in.charge(n, sizeof(ConversationImageKey))) return false;
    c.imgs.resize((size_t) n);
    for (auto& k : c.imgs) if (!in.i64(k.start) || !in.u64(k.hash)) return false;
    const auto& m = in.limits.max_state_bytes;   // byte arrays: element and byte counts are the same
    c.shared_payload.reset();
    return in.vec(c.gdn, m[0]) && in.vec(c.ple, m[1]) && in.vec(c.tails, m[2]) && in.vec(c.dead, m[3]) &&
           in.vec(c.block_pos, m[4]) && in.u64(c.used);
}

bool get_payload(In& in, SavedConversation& s) {
    for (auto& g : s.geometry) if (!in.i64(g)) return false;
    // checked before any state array is read: a file of another geometry allocates nothing
    if (in.limits.geometry && *in.limits.geometry != s.geometry)
        return in.fail("saved with another model geometry than this runtime's");
    uint64_t cvec = 0;
    if (!in.i64(s.layer_lo) || !in.i64(s.layer_hi) || !in.u64(cvec)) return false;
    if (in.limits.layer_range &&
        (in.limits.layer_range->first != s.layer_lo || in.limits.layer_range->second != s.layer_hi))
        return in.fail("saved with another layer range than this runtime's");
    if (cvec > 1) return in.fail("invalid cvec flag");
    s.cvec = cvec == 1;
    if (!get_checkpoint(in, s.live)) return false;
    uint64_t n = 0;
    // a checkpoint is at least 8 counts + used = 72 bytes; a K/V layer at least 7 + 5 = 96
    if (!in.count(n, 72, in.limits.max_checkpoints) || !in.charge(n, sizeof(ConversationCheckpoint))) return false;
    s.checkpoints.resize((size_t) n);
    for (auto& c : s.checkpoints) if (!get_checkpoint(in, c)) return false;
    if (!in.count(n, 96, in.limits.max_kv_layers) || !in.charge(n, sizeof(ConversationKv))) return false;
    s.kv.resize((size_t) n);
    for (auto& k : s.kv) {
        in.kv_layer = (size_t) (&k - s.kv.data());
        int64_t format = 0;
        if (!in.i64(format) || !in.i64(k.cells) || !in.i64(k.heads) || !in.i64(k.head_dim) ||
            !in.i64(k.page_size) || !in.i64(k.pooled_rows) || !in.i64(k.idx_dim)) return false;
        if (format < INT32_MIN || format > INT32_MAX) return in.fail("invalid K/V format");
        k.format = (int) format;
        if (!in.buffer(k.k, 0) || !in.buffer(k.v, 1) || !in.buffer(k.k_scale, 2) || !in.buffer(k.v_scale, 3) ||
            !in.buffer(k.pooled, 4)) return false;
    }
#ifdef STRATA_WITH_LOOP
    s.loop_key = 0;
    if (in.left == 16) {
        uint64_t magic = 0, lk = 0;
        if (!in.u64(magic) || !in.u64(lk)) return false;
        if (magic != 0x4c4f4f504b455931ull) return in.fail("invalid trailing payload bytes");
        s.loop_key = lk;
    }
#endif
    return true;
}

bool has_stage_parts(const SavedConversation& s) {
    if (!s.live.stage_parts.empty()) return true;
    for (const auto& c : s.checkpoints) if (!c.stage_parts.empty()) return true;
    return false;
}

// header v1, little-endian: magic[8] version:u32 header_size:u32 model:u64 config:u64 payload:u64 reserved:u64[2]
// header_hash:u64 (session_hash64 of bytes 0..55, seed 0)
void header_bytes(uint8_t* h, const SessionFileIdentity& id, uint64_t payload, uint32_t version) {
    std::memset(h, 0, kHeader);
    std::memcpy(h, kMagic, 8);
    const uint32_t size = kHeader;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &size, 4);
    std::memcpy(h + 16, &id.model, 8);
    std::memcpy(h + 24, &id.config, 8);
    std::memcpy(h + 32, &payload, 8);
    const uint64_t hh = session_hash64(h, 56, 0);
    std::memcpy(h + 56, &hh, 8);
}
} // namespace

SessionHasher::SessionHasher(uint64_t seed)
    : lane_{seed + P1 + P2, seed + P2, seed, seed - P1}, pending_{} {}

void SessionHasher::block(const uint8_t* p) {
    for (int i = 0; i < 4; ++i) lane_[i] = round1(lane_[i], load64(p + 8 * i));
}

void SessionHasher::update(const void* data, size_t n) {
    if (n == 0) return;  // An empty buffer may have a null data pointer.
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += n;
    if (npending_) {
        const size_t take = std::min(n, sizeof pending_ - npending_);
        std::memcpy(pending_ + npending_, p, take);
        npending_ += take; p += take; n -= take;
        if (npending_ < sizeof pending_) return;
        block(pending_);
        npending_ = 0;
    }
    for (; n >= 32; p += 32, n -= 32) block(p);
    if (n) std::memcpy(pending_, p, n);
    npending_ = n;
}

uint64_t SessionHasher::digest() const {
    uint64_t h = rotl(lane_[0], 1) + rotl(lane_[1], 7) + rotl(lane_[2], 12) + rotl(lane_[3], 18);
    for (uint64_t l : lane_) { h ^= round1(0, l); h = h * P1 + P4; }
    h += total_;
    size_t i = 0;
    for (; i + 8 <= npending_; i += 8) { h ^= round1(0, load64(pending_ + i)); h = rotl(h, 27) * P1 + P4; }
    for (; i < npending_; ++i) { h ^= pending_[i] * P5; h = rotl(h, 11) * P1; }
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}

uint64_t session_hash64(const void* data, size_t n, uint64_t seed) {
    SessionHasher h(seed);
    h.update(data, n);
    return h.digest();
}

void SessionIdentityBuilder::field(const std::string& tag, uint8_t type, const void* data, uint64_t n) {
    const uint64_t tn = tag.size();
    hash_.update(&tn, 8);
    hash_.update(tag.data(), tag.size());
    hash_.update(&type, 1);
    hash_.update(&n, 8);
    if (n) hash_.update(data, (size_t) n);
}
void SessionIdentityBuilder::str(const std::string& tag, const std::string& v) { field(tag, 's', v.data(), v.size()); }
void SessionIdentityBuilder::i64(const std::string& tag, int64_t v) { field(tag, 'i', &v, 8); }
void SessionIdentityBuilder::u64(const std::string& tag, uint64_t v) { field(tag, 'u', &v, 8); }
void SessionIdentityBuilder::f64(const std::string& tag, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    field(tag, 'f', &bits, 8);
}
void SessionIdentityBuilder::bytes(const std::string& tag, const void* data, size_t n) { field(tag, 'b', data, n); }

uint64_t session_config_fingerprint(const SessionConfig& c) {
    SessionIdentityBuilder b(0x434f4e4649473031ull);   // "CONFIG01"
    b.str("engine", c.engine_version);
    b.str("backend", c.backend);
    b.str("kv", c.kv);
    b.i64("max_context", c.max_context);
    b.i64("kv_resident", c.kv_resident);
    b.i64("mtp_window", c.mtp_window);
    b.i64("kv_rot", c.kv_rot ? 1 : 0);
    b.i64("rope.type", c.rope.type);
    b.f64("rope.freq_base", c.rope.freq_base);
    b.f64("rope.factor", c.rope.factor);
    b.f64("rope.freq_scale", c.rope.freq_scale);
    b.f64("rope.orig_ctx", c.rope.orig_ctx);
    b.f64("rope.ext_factor", c.rope.ext_factor);
    b.f64("rope.attn_factor", c.rope.attn_factor);
    b.f64("rope.beta_fast", c.rope.beta_fast);
    b.f64("rope.beta_slow", c.rope.beta_slow);
    b.u64("cvec", c.cvec);
    b.u64("switches", c.switches.size());
    for (const auto& [name, value] : c.switches) b.i64("switch." + name, value);
    return b.digest();
}

const char* session_error_name(SessionError e) {
    switch (e) {
        case SessionError::none: return "none";
        case SessionError::invalid: return "invalid";
        case SessionError::storage: return "storage";
        case SessionError::memory: return "memory";
        case SessionError::io: return "io";
    }
    return "io";
}

std::string session_free_space_dir(const std::string& path, bool windows_rules) {
    if (!windows_rules) {
        const size_t cut = path.find_last_of('/');
        if (cut == std::string::npos) return ".";
        return path.substr(0, cut == 0 ? 1 : cut);
    }
    std::string p = path;
    for (char& c : p) if (c == '/') c = '\\';
    const size_t cut = p.find_last_of('\\');
    if (cut == std::string::npos) {
        // "C:chat.bin" (drive-relative): the drive root answers for the same volume
        if (p.size() >= 2 && p[1] == ':') return p.substr(0, 2) + "\\";
        return std::string();   // the current folder
    }
    return p.substr(0, cut + 1);   // with its trailing backslash: "\\server\share\dir\", "C:\"
}

std::vector<SessionModelFile> session_model_inputs(const SessionInputs& in) {
    std::vector<SessionModelFile> f;
    for (size_t i = 0; i < in.native_shards.size(); ++i) f.push_back({"native shard " + std::to_string(i), in.native_shards[i]});
    for (size_t i = 0; i < in.native_dense.size(); ++i) f.push_back({"native dense " + std::to_string(i), in.native_dense[i]});
    for (size_t i = 0; i < in.native_head.size(); ++i) f.push_back({"native head " + std::to_string(i), in.native_head[i]});
    if (!in.embedding.empty()) f.push_back({"embedding", in.embedding});
    if (!in.ple.empty()) f.push_back({"ple", in.ple});
    // the drafter's files come from session_mtp_pack_files below, resolved like the loaders resolve them;
    // nothing is listed here (a directory without dense.bin is an rt directory, not a missing pack file)
    if (!in.pack.empty()) f.push_back({"pack native_experts.txt", in.pack + "/native_experts.txt", true});
    for (const auto& [role, path] : in.experts) f.push_back({role, path});
    if (!in.mtp_external_experts.empty()) f.push_back({"mtp external experts", in.mtp_external_experts});
    if (!in.loop_adapter.empty()) {
        // One adapter may contain two different sets of coda weights.
        f.push_back({"loop adapter:" + in.loop_coda, in.loop_adapter});
        constexpr size_t suffix = sizeof(".safetensors") - 1;
        const auto dot = in.loop_adapter.rfind(".safetensors");
        if (dot != std::string::npos && dot + suffix == in.loop_adapter.size())
            f.push_back({"loop metadata", in.loop_adapter.substr(0, dot) + ".json", true});
    }
    return f;
}

std::vector<SessionModelFile> session_mtp_pack_files(const std::string& mtp, const std::string& draft_vocab,
                                                     const std::string& mtp_gguf) {
    std::vector<SessionModelFile> f;
    if (mtp.empty()) return f;   // no drafter loaded (--draft-fallback none clears --mtp): nothing to hash
    std::error_code ec;
    if (!draft_vocab.empty()) f.push_back({"mtp draft_vocab", draft_vocab});   // --mtp-draft-vocab FILE, always the given file
    if (std::filesystem::is_regular_file(mtp, ec)) {   // --mtp names the drafter's GGUF itself: that is the whole drafter.
        f.insert(f.begin(), {"mtp gguf", mtp});
        // its draft-head subset sits in the rt folder beside it (window.cpp reads <gguf dir>/rt/draft_vocab.bin)
        if (draft_vocab.empty()) {
            const std::string beside = (std::filesystem::path(mtp).parent_path() / "rt" / "draft_vocab.bin").string();
            if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
        }
        return f;
    }
    // a directory.  The CUDA/HIP loader (mtp.cpp) reads dense.txt + dense.bin + experts.bin from it; when those are
    // absent it is an rt directory (tools/mtp_rt.py, draft_vocab.bin only) and the Metal engine (window.cpp) opens the
    // GGUF beside it instead - STRATA_METAL_MTP_GGUF, else <parent>/mtp-q2_0.gguf.  Hash what is opened, nothing else.
    const bool pack_dir = std::filesystem::is_regular_file(mtp + "/dense.bin", ec) ||
                          std::filesystem::is_regular_file(mtp + "/experts.bin", ec);
    if (pack_dir) {
        f.push_back({"mtp dense.txt", mtp + "/dense.txt"});
        if (std::filesystem::is_regular_file(mtp + "/dense.bin", ec)) f.push_back({"mtp dense.bin", mtp + "/dense.bin"});
        if (std::filesystem::is_regular_file(mtp + "/experts.bin", ec)) f.push_back({"mtp experts.bin", mtp + "/experts.bin"});
        // the pack folder's own subset, when it has one
        if (draft_vocab.empty() && std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
            f.push_back({"mtp draft_vocab.bin", mtp + "/draft_vocab.bin"});
        return f;
    }
    if (mtp_gguf.empty() && !std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
        return f;   // neither a pack folder nor an rt folder: nothing is opened, and a name that resolves to no
                    // drafter must not kill the fingerprint either
    std::string gguf = mtp_gguf;
    if (gguf.empty()) {   // the same path window.cpp resolves: strip trailing slashes, cut at the last '/'
        std::string d = mtp;
        while (!d.empty() && d.back() == '/') d.pop_back();
        const size_t s = d.rfind('/');
#if defined(_WIN32)
        const size_t w = d.rfind('\\');
        gguf = (w == std::string::npos ? std::string(".") : d.substr(0, w)) + "\\mtp-q2_0.gguf";
        if (s != std::string::npos && (w == std::string::npos || s > w))
            gguf = d.substr(0, s) + "/mtp-q2_0.gguf";
#else
        gguf = (s == std::string::npos ? std::string(".") : d.substr(0, s)) + "/mtp-q2_0.gguf";
#endif
    }
    f.push_back({"mtp gguf", gguf});
    // an rt directory: window.cpp reads the draft head's subset from <gguf dir>/rt/draft_vocab.bin beside the
    // GGUF it opened (its own default when that is absent hashes as nothing); a --mtp-draft-vocab FILE above wins.
    if (draft_vocab.empty()) {
        const std::string beside = (std::filesystem::path(gguf).parent_path() / "rt" / "draft_vocab.bin").string();
        if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
    }
    return f;
}

bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error,
                               const std::function<void()>& beat) {
    SessionIdentityBuilder h(0x5354524154414d44ull);
    std::vector<uint8_t> buf(1u << 20);
    // a file in several roles is read once; its sample enters the fingerprint under every role
    std::unordered_map<std::string, std::pair<bool, uint64_t>> seen;   // path -> (present, sample digest)
    h.u64("files", files.size());
    for (const auto& file : files) {
        auto it = seen.find(file.path);
        if (it == seen.end()) {
            RawFile f;
            uint64_t size = 0;
            std::pair<bool, uint64_t> d{false, 0};
            if (!f.open_model(file.path, size)) {
                if (!(file.optional && f.missing())) {
                    error = "session fingerprint: " + file.role + " " + file.path + ": " + f.error();
                    return false;
                }
            } else {
                SessionIdentityBuilder one(0x46494c4553414d50ull);   // "FILESAMP"
                one.u64("size", size);
                const uint64_t head = std::min<uint64_t>(size, buf.size());
                if (!f.read_at(0, buf.data(), (size_t) head)) {
                    error = "session fingerprint: reading " + file.path + ": " + f.error();
                    return false;
                }
                one.bytes("head", buf.data(), (size_t) head);
                if (size > buf.size()) {
                    const uint64_t tail = std::min<uint64_t>(size - head, buf.size());
                    if (!f.read_at(size - tail, buf.data(), (size_t) tail)) {
                        error = "session fingerprint: reading " + file.path + ": " + f.error();
                        return false;
                    }
                    one.bytes("tail", buf.data(), (size_t) tail);
                }
                d = {true, one.digest()};
            }
            it = seen.emplace(file.path, d).first;
            if (beat) beat();
        }
        if (!it->second.first) {
            if (!file.optional) { error = "session fingerprint: " + file.role + " " + file.path + " is missing"; return false; }
            h.str("absent", file.role);
            continue;
        }
        h.str("role", file.role);
        h.u64("sample", it->second.second);
    }
    fingerprint = h.digest();
    return true;
}

namespace {
uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
uint64_t sat_mul(uint64_t a, uint64_t b) { return a && b > UINT64_MAX / a ? UINT64_MAX : a * b; }
} // namespace

static uint64_t stage_bound(const SessionReadLimits& l) {
    const uint64_t open = UINT64_MAX;
    if (l.max_tokens == open || l.max_checkpoints == open || l.max_kv_layers == open) return l.max_file_bytes;
    for (uint64_t b : l.max_state_bytes) if (b == open) return l.max_file_bytes;
    if (l.max_kv_bytes.size() < l.max_kv_layers) return l.max_file_bytes;
    // one checkpoint: ids (8 + 4 per token), images (8 + 16 per image), five state arrays (8 + bytes), used (8)
    uint64_t cp = sat_add(16, sat_mul(l.max_tokens, 4 + 16));
    for (uint64_t b : l.max_state_bytes) cp = sat_add(cp, sat_add(8, b));
    cp = sat_add(cp, 8);
    uint64_t n = kHeader + kTrailer + 18 * 8 + 3 * 8;             // geometry, layer range, cvec
    n = sat_add(n, cp);                                            // live
    n = sat_add(n, sat_add(8, sat_mul(l.max_checkpoints, cp)));    // checkpoints
    n = sat_add(n, 8);
    for (uint64_t i = 0; i < l.max_kv_layers; ++i) {
        n = sat_add(n, 7 * 8);
        for (uint64_t b : l.max_kv_bytes[(size_t) i]) n = sat_add(n, sat_add(8, b));
    }
#ifdef STRATA_WITH_LOOP
    n = sat_add(n, 16);
#endif
    return std::min(n, l.max_file_bytes);
}

uint64_t session_read_max_file_bytes(const SessionReadLimits& l) {
    if (l.stage_limits.empty()) return stage_bound(l);
    if (l.stage_limits.size() >= kMaxStages) return 0;
    uint64_t n = sat_add(stage_bound(l), 8 + kFrameBytes);
    for (const auto& part : l.stage_limits) {
        const uint64_t b = stage_bound(part);
        if (!part.stage_limits.empty() || b < kHeader + kTrailer) return 0;
        n = sat_add(n, b == UINT64_MAX ? b : b - kHeader - kTrailer + kFrameBytes);
    }
    n = sat_add(n, DraftHistory::bound(l.draft_width));
    return std::min(n, l.max_file_bytes);
}

uint64_t session_read_peak_bytes(uint64_t file_bytes) {
    const uint64_t segments = file_bytes / kBlock + 1;
    // the parsed image (about the payload), the read buffer, a page per buffer segment, the small vectors
    return sat_add(sat_add(sat_add(file_bytes, kBlock), sat_mul(segments, 4096)), uint64_t(1) << 20);
}

namespace {
bool stages_agree(const SavedConversation& root) {
    if (root.stage_images.empty() || root.stage_images.size() >= kMaxStages || root.layer_lo != 0 ||
        root.layer_hi <= 0 || root.pending || root.live_pending) return false;
    const auto same_prefix = [](const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
        return a.ids == b.ids && a.imgs == b.imgs;
    };
    int64_t hi = root.layer_hi;
    for (const auto& p : root.stage_images) {
        if (!p.stage_images.empty() || p.draft_history.width || has_stage_parts(p) || p.pending || p.live_pending ||
            p.geometry != root.geometry || p.layer_lo != hi || p.layer_hi <= hi ||
            p.cvec != root.cvec || !same_prefix(p.live, root.live) ||
            p.checkpoints.size() != root.checkpoints.size()) return false;
#ifdef STRATA_WITH_LOOP
        if (p.loop_key != root.loop_key) return false;
#endif
        for (size_t k = 0; k < p.checkpoints.size(); ++k)
            if (!same_prefix(p.checkpoints[k], root.checkpoints[k])) return false;
        hi = p.layer_hi;
    }
    return hi == root.geometry[1];  // n_layers in geometry_key
}

// No second copy (or second hash pass) over multi-GiB K/V. Frame checksums cover the payloads;
// the normal trailer covers the ordered (index, length, checksum) tuples and stage count.
constexpr uint64_t kDraftHistory = 0x31474f4c324644ull; // "DF2LOG1"
bool valid_arches(const SessionFileIdentity& id, size_t count) {
    return id.stage_arch.size() == count &&
           std::all_of(id.stage_arch.begin(), id.stage_arch.end(), [](const std::string& s) {
               return !s.empty() && s.size() < kArchBytes && s.find('\0') == std::string::npos;
           });
}

bool valid_sources(const SavedConversation& root, const SessionStageSources& sources) {
    if (root.stage_images.empty() || sources.size() != root.stage_images.size() + 1 ||
        !stages_agree(root)) return false;
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto& part = i ? root.stage_images[i - 1] : root;
        if (!part.kv.empty()) return false;
        for (const auto& layer : sources[i])
            if (!layer.read) return false;
    }
    return true;
}

void put_stages(Out& o, const SavedConversation& root, const SessionStageSources* sources,
                const SessionFileIdentity* id = nullptr) {
    o.u64(1 + root.stage_images.size());
    for (size_t i = 0; o.ok && i <= root.stage_images.size(); ++i) {
        const auto& part = i ? root.stage_images[i - 1] : root;
        Out size;
        size.pages = o.pages;
        size.origin = o.origin + o.n + kFrameBytes - sizeof(uint64_t);
        size.part_id = o.part_id;
        const auto* layers = sources ? &(*sources)[i] : nullptr;
        put_payload(size, part, layers);
        o.part_id = size.part_id;
        if (size.overflow) { o.overflow = true; o.ok = false; return; }
        o.u64(i);
        char arch[kArchBytes]{};
        if (id) std::memcpy(arch, id->stage_arch[i].data(), id->stage_arch[i].size());
        o.raw(arch, sizeof arch);
        o.u64(size.n);
        SessionHasher hash(0);
        if (o.f && o.ok) {
            Out frame;
            frame.f = o.f;
            frame.hash = &hash;
            put_payload(frame, part, layers);
            if (!frame.ok || frame.n != size.n) {
                o.read_failed = frame.read_failed;
                o.read_error = std::move(frame.read_error);
                o.ok = false;
                return;
            }
        }
        o.count(size.n);
        o.u64(hash.digest());
    }
    const auto& d = root.draft_history;
    if (d.width) {
        o.u64(kDraftHistory);
        o.u64(d.width);
        o.vec(d.positions);
        o.vec(d.codes);
        o.vec(d.scales);
    }
}

bool get_stages(In& in, SavedConversation& root, const SessionFileIdentity& id) {
    uint64_t count = 0;
    if (!in.count(count, kFrameBytes, kMaxStages) || count < 2 || count != in.limits.stage_limits.size() + 1)
        return in.fail("wrong stage count");
    if (!valid_arches(id, count)) return in.fail("missing device architecture");
    if (!in.charge(count - 1, sizeof(SavedConversation))) return false;
    root.stage_images.resize(count - 1);
    for (size_t i = 0; i < count; ++i) {
        uint64_t ordinal = 0, bytes = 0, checksum = 0;
        const auto& lim = i ? in.limits.stage_limits[i - 1] : in.limits;
        const uint64_t bound = stage_bound(lim);
        if (!lim.layer_range || !lim.geometry || !in.u64(ordinal) || ordinal != i)
            return in.fail("missing stage limits or wrong stage order");
        char arch[kArchBytes], expected[kArchBytes]{};
        std::memcpy(expected, id.stage_arch[i].data(), id.stage_arch[i].size());
        if (!in.raw(arch, sizeof arch) || std::memcmp(arch, expected, sizeof arch))
            return in.fail("stage device architecture mismatch");
        if (!in.u64(bytes) || bytes > in.left || in.left - bytes < 8 + (count - i - 1) * kFrameBytes ||
            bound < kHeader + kTrailer || bytes > bound - kHeader - kTrailer)
            return in.fail("invalid stage size");
        In frame{in.f, SessionHasher(0), bytes, in.error, lim};
        frame.split_frame = true;
        frame.stream = in.stream;
        if (!get_payload(frame, i ? root.stage_images[i - 1] : root)) { in.kind = frame.kind; return false; }
        if (frame.left) return in.fail("unparsed stage bytes");
        in.left -= bytes;
        if (!in.u64(checksum) || checksum != frame.hash.digest()) return in.fail("stage checksum mismatch");
    }
    if (!in.left && in.limits.draft_width) return in.fail("missing draft history");
    if (in.left) {
        auto& d = root.draft_history;
        uint64_t magic = 0;
        if (!in.u64(magic) || magic != kDraftHistory || !in.u64(d.width) || !d.width ||
            d.width != in.limits.draft_width || d.width > DraftHistory::max_width || d.width % 32 ||
            !in.vec(d.positions, DraftHistory::max_rows) ||
            !in.vec(d.codes, d.positions.size() * d.width) ||
            !in.vec(d.scales, d.positions.size() * (d.width / 32)) ||
            !d.valid(root.live.ids.size())) return in.fail("invalid draft history");
    }
    return stages_agree(root) || in.fail("inconsistent stages");
}

bool write_impl(const std::string& path, const SavedConversation& image, const std::vector<SessionKvSource>* sources,
                const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                SessionStatus& st) {
    st = {};
    st.error = SessionError::invalid;   // refusals before any disk access
    if (has_stage_parts(image)) { error = "session file: layer-split state cannot be saved"; return false; }
    const bool split = !image.stage_images.empty();
    if (!image.draft_history.valid(image.live.ids.size()) || (!split && image.draft_history.width)) {
        error = "session file: invalid draft history";
        return false;
    }
    if (opt.split_kv && !valid_sources(image, *opt.split_kv)) {
        error = "session file: invalid split K/V sources";
        return false;
    }
    if (split && (sources || !valid_arches(id, 1 + image.stage_images.size()) || !stages_agree(image))) {
        error = "session file: incomplete or inconsistent stages";
        return false;
    }
    if (sources && !image.kv.empty()) { error = "session file: K/V given both in the image and as sources"; return false; }
    Out sizing;
    if (split) put_stages(sizing, image, opt.split_kv);
    else put_payload(sizing, image, sources);
    if (sizing.overflow || sizing.n > UINT64_MAX - kHeader - kTrailer ||
        sizing.n + kHeader + kTrailer > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: the state is too large for this build";
        return false;
    }
    const uint64_t payload = sizing.n, total = kHeader + payload + kTrailer;
    st.error = SessionError::io;
    uint64_t physical = total, spare = UINT64_MAX;
    if (opt.page_writer) {
        uint64_t end = kHeader;
        for (const auto& page : opt.page_writer->pages) {
            if (page.offset < end || page.offset > total - kTrailer || !page.bytes ||
                page.bytes > SnapshotPage::max_bytes || page.bytes > total - kTrailer - page.offset) {
                error = "session file: invalid write map";
                return false;
            }
            end = page.offset + page.bytes;
            if (page.owner != opt.page_writer->serial) physical -= page.bytes;
        }
    }
    if (opt.min_free_bytes) {
        uint64_t avail = 0;
        if (!(opt.free_space ? opt.free_space(path, avail) : free_space(path, avail))) { error = "session file: cannot read the free disk space for " + path; return false; }
        if (avail < physical || avail - physical < opt.min_free_bytes) {
            st.error = SessionError::storage;
            error = "session file: not enough disk space (" + std::to_string(physical >> 20) + " MiB plus a reserve of " +
                    std::to_string(opt.min_free_bytes >> 20) + " MiB needed, " + std::to_string(avail >> 20) +
                    " MiB free)";
            return false;
        }
        spare = avail - physical - opt.min_free_bytes;
    }
    Publisher pub(st);
    if (!pub.open(path, error)) { st.error = pub.kind(); return false; }
    RawFile raw;
    if (!pub.create_temp(raw, error)) {
        st.error = raw.kind();
        error = "session file: cannot create a temporary file beside " + path + ": " + error;
        return false;
    }
    FileSink f(raw);
    if (opt.page_writer) f.pages(*opt.page_writer, path, opt.durable, spare, physical + opt.min_free_bytes);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    if (opt.progress) f.progress.emplace(opt.progress);
    f.phase = opt.phase;
    f.cancelled = opt.cancelled;
    f.expected = total;
    if (f.progress) (*f.progress)(0, total);   // the temporary file exists: the transfer starts
    const std::function<int(const char*)>* fault = opt.fault ? &opt.fault : nullptr;
    f.write_fault = injected(fault, "write");
    f.flush_fault = injected(fault, "file_flush");
    uint8_t h[kHeader];
    header_bytes(h, id, payload, split ? kSplitVersion : kVersion);
    bool ok = f.write(h, kHeader);
    SessionHasher hash(0);
    Out out;
    out.f = &f;
    out.hash = &hash;
    if (ok && split) put_stages(out, image, opt.split_kv, &id);
    else if (ok) put_payload(out, image, sources);
    ok = ok && out.ok && out.n == payload;
    if (ok) {
        const uint64_t ph = hash.digest();
        ok = f.write(&ph, 8) && f.write(kEnd, 8);
    }
    if (ok && (!opt.cancelled || !opt.cancelled())) ok = f.finish(opt.durable);
    else {
        raw.close();
        if (ok) { error = "session file: write cancelled"; return false; }
    }
    std::string why;
    if (!ok) {
        why = out.read_failed ? "K/V source read" + (out.read_error.empty() ? std::string() : ": " + out.read_error)
                              : f.error();
        st.error = out.read_failed ? SessionError::io : f.kind();
    } else {
        if (opt.phase) opt.phase("publish", total);
        if (opt.cancelled && opt.cancelled()) { error = "session file: write cancelled"; return false; }
        if (pub.publish(why, opt.durable, opt.new_entry, st, fault)) {
            st.error = SessionError::none;
            bytes = (size_t) total;
            return true;
        }
    }
    error = "session file: writing " + path + " failed" + (why.empty() ? std::string() : ": " + why);
    if (st.published) error += " (the new file has already replaced the old one; its folder entry may not survive a power loss)";
    return false;   // Publisher removes this call's temporary file, and only that
}

bool write_guarded(const std::string& path, const SavedConversation& image, const std::vector<SessionKvSource>* sources,
                   const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                   SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = write_impl(path, image, sources, id, bytes, error, opt, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while writing " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = std::move(st);
    return ok;
}
} // namespace

std::vector<ConversationCheckpoint> session_checkpoints_to_save(const std::vector<ConversationCheckpoint>& chain) {
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (!deepest) return {};
    return {*deepest};
}

const ConversationCheckpoint* session_deepest_checkpoint(const std::vector<ConversationCheckpoint>& chain) {
    // A pinned shared prefix (pin=N) is the resume point the next queries want, so with one in the chain the file
    // keeps the deepest PINNED checkpoint, not a deeper periodic one a long private suffix made past it.  No pin:
    // the deepest, as before.
    const ConversationCheckpoint* deepest = nullptr;
    bool any_pinned = false;
    for (const auto& c : chain) any_pinned = any_pinned || c.pinned;
    for (const auto& c : chain)
        if ((!any_pinned || c.pinned) && (!deepest || c.ids.size() > deepest->ids.size())) deepest = &c;
    return deepest;
}

uint64_t session_save_peak_bytes(const ConversationCheckpoint* deepest, const SessionSaveLive& live) {
    uint64_t n = sat_add(kBlock, uint64_t(1) << 20);                          // write buffer, small vectors
    if (deepest) n = sat_add(n, sat_mul(2, deepest->bytes()));                // the list and the image's copy
    n = sat_add(n, live.state_bytes);                                         // the live running state
    n = sat_add(n, sat_mul(live.tokens, sizeof(int32_t)));                    // its token list
    n = sat_add(n, sat_mul(live.images, sizeof(ConversationImageKey)));       // its images
    n = sat_add(n, sat_mul(live.kv_layers, sizeof(SessionKvSource) + 256));   // the K/V source directory
    return n;
}

uint64_t session_split_save_peak_bytes(SessionSaveLive plan, uint64_t tokens, uint64_t images,
                                       const std::vector<ConversationCheckpoint>& checkpoints, uint64_t history) {
    for (const auto& c : checkpoints) {
        tokens = sat_add(tokens, c.ids.size());
        images = sat_add(images, c.imgs.size());
    }
    plan.tokens = sat_mul(2, tokens);
    plan.images = sat_mul(2, images);
    plan.state_bytes = sat_add(plan.state_bytes, history);
    return session_save_peak_bytes(nullptr, plan);
}

bool session_save_checkpoints(const std::vector<ConversationCheckpoint>& chain, const SessionSaveLive& live,
                              const std::function<bool(uint64_t need_bytes, std::string& why)>& admit,
                              std::vector<ConversationCheckpoint>& out, std::string& why) {
    out.clear();
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (admit && !admit(session_save_peak_bytes(deepest, live), why)) return false;
    if (deepest) out.push_back(*deepest);
    return true;
}

int64_t session_phase_limit_s(uint64_t bytes) {
    return std::min<int64_t>(3600, 60 + (int64_t) std::min<uint64_t>(bytes >> 22, 3600));
}

bool session_file_write(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, meta, &kv, id, bytes, error, options, status);
}

bool session_split_identity(SessionFileIdentity& id, SessionConfig config,
                            std::vector<std::string> architectures, const std::vector<int64_t>& layer_ends,
                            const char* frontend, std::string& error) {
    if (!valid_split_frontend(frontend)) {
        error = "missing tokenizer/template fingerprint for split spill";
        return false;
    }
    SessionFileIdentity split;
    split.model = id.model;
    split.stage_arch = std::move(architectures);
    if (layer_ends.size() < 2 || layer_ends.size() > kMaxStages || !valid_arches(split, layer_ends.size())) {
        error = "missing split device architecture";
        return false;
    }
    config.engine_version += std::string("/split-session-v2-arch/") + frontend;
    const auto resident = config.kv_resident;
    config.kv_resident = 0;
    split.layout_family = session_config_fingerprint(config);
    config.kv_resident = resident;
    for (size_t i = 0; i < layer_ends.size(); ++i) {
        if (layer_ends[i] <= (i ? layer_ends[i - 1] : 0)) {
            error = "invalid split layer ranges";
            return false;
        }
        config.switches.emplace_back("layer_end/" + split.stage_arch[i], layer_ends[i]);
    }
    split.config = session_config_fingerprint(config);
    id = std::move(split);
    return true;
}

void SessionKvSource::reuse_prefix(const ConversationKv& retained, int64_t unchanged, int64_t index_block) {
    if (unchanged <= 0 || unchanged > cells || unchanged > retained.cells ||
        retained.pending || page_size <= 0 || index_block <= 0 || !read) return;
    const auto whole = size_t(unchanged / page_size * page_size);
    const auto rows = size_t(unchanged / index_block);
    if (!whole && !rows) return;
    const std::array<const ConversationBuffer*, 5> buffers{
        &retained.k, &retained.v, &retained.k_scale, &retained.v_scale, &retained.pooled};
    std::array<size_t, 5> keep{};
    for (size_t i = 0; i < keep.size(); ++i) {
        const auto count = i == 4 ? pooled_rows : cells;
        const auto take = i == 4 ? rows : whole;
        if (!sizes[i] || count <= 0 || take > size_t(count) || sizes[i] % count) continue;
        const size_t bytes = (sizes[i] / count) * take;
        if (bytes <= buffers[i]->size()) keep[i] = bytes;
    }
    read = [buffers, keep, tail = std::move(read)](size_t part, size_t off, void* dst, size_t n) {
        if (part < keep.size() && off < keep[part]) {
            const size_t cached = std::min(n, keep[part] - off);
            if (!buffers[part]->read(dst, off, cached)) return false;
            if (cached == n) return true;
            return tail(part, off + cached, static_cast<uint8_t*>(dst) + cached, n - cached);
        }
        return tail(part, off, dst, n);
    };
}

uint64_t session_source_file_size(const SavedConversation& meta, const std::vector<SessionKvSource>& kv) {
    if (!meta.stage_images.empty() || !meta.kv.empty()) return UINT64_MAX;
    Out out;
    put_payload(out, meta, &kv);
    return out.overflow ? UINT64_MAX : sat_add(out.n, kHeader + kTrailer);
}

uint64_t session_file_size(const SavedConversation& image, const SessionWriteOptions& options) {
    if (options.split_kv && !valid_sources(image, *options.split_kv)) return UINT64_MAX;
    Out out;
    if (image.stage_images.empty()) put_payload(out, image);
    else put_stages(out, image, options.split_kv);
    return out.overflow ? UINT64_MAX : sat_add(out.n, kHeader + kTrailer);
}

SnapshotPages session_page_layout(const SavedConversation& image, const SessionWriteOptions& options) {
    SnapshotPages pages;
    if (image.stage_images.empty()) return pages;
    Out out;
    out.pages = &pages;
    put_stages(out, image, options.split_kv);
    return pages;
}

bool session_file_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                        size_t& bytes, std::string& error, const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, image, nullptr, id, bytes, error, options, status);
}

namespace {
bool read_impl(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
               size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus& st,
               std::unique_ptr<SessionReadStream::Data>& stream) {
    error.clear();
    if (limits.stream && limits.stream->active()) {
        st.error = SessionError::io;
        error = "session file: split stream already in use";
        return false;
    }
    st = {};
    st.error = SessionError::invalid;   // every refusal below, unless the step says otherwise
    SessionInput local;
    auto owned = limits.stream ? std::make_unique<SessionInput>() : nullptr;
    SessionInput& raw = owned ? *owned : local;
    uint64_t size = 0;
    if (!raw.open(path, size, limits.pages)) {
        st.error = raw.refused() ? SessionError::invalid : raw.kind();
        error = "session file: " + path + ": " + raw.error();
        return false;
    }
    if (size < kHeader + kTrailer) { error = "session file: size " + std::to_string(size) + " is below the minimum"; return false; }
    const uint64_t max_size = session_read_max_file_bytes(limits);
    if (size > max_size || size > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: size " + std::to_string(size) + " exceeds this engine's limit" +
                (max_size == UINT64_MAX ? std::string() : " of " + std::to_string(max_size));
        return false;
    }
    // The worker only fills the other half. The reader reports progress after each handoff.
    alignas(kAlign) uint8_t probe[kAlign];
    static_assert(kHeader <= kAlign);
    FileSource f(raw, !limits.stage_limits.empty() && size > kBlock, limits.stream && limits.admit ? probe : nullptr);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    // installed before the first block (the header's) is read: every block reports, the first one included
    if (limits.progress) f.progress.emplace(limits.progress);
    f.expected = size;
    uint8_t h[kHeader];
    if (!f.read(h, kHeader)) { st.error = f.kind(); error = "session file: header read error: " + f.error(); return false; }
    uint32_t version = 0, hsize = 0;
    uint64_t model = 0, config = 0, payload = 0, r0 = 0, r1 = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&model, h + 16, 8); std::memcpy(&config, h + 24, 8); std::memcpy(&payload, h + 32, 8);
    std::memcpy(&r0, h + 40, 8); std::memcpy(&r1, h + 48, 8); std::memcpy(&hh, h + 56, 8);
    if (std::memcmp(h, kMagic, 8) != 0) { error = "session file: not a Strata session file (magic)"; return false; }
    if (hh != session_hash64(h, 56, 0)) { error = "session file: header checksum mismatch"; return false; }
    if (version != (limits.stage_limits.empty() ? kVersion : kSplitVersion)) {
        error = "session file: unsupported version " + std::to_string(version) + " for this layout";
        return false;
    }
    if (hsize != kHeader || r0 || r1) { error = "session file: invalid header fields"; return false; }
    if (model != id.model) { error = "session file: saved with another model (model fingerprint differs)"; return false; }
    if (config != id.config) { error = "session file: saved with another engine configuration (config fingerprint differs)"; return false; }
    if (payload > size || size - kHeader - kTrailer != payload) {
        error = "session file: size " + std::to_string(size) + " does not match the header (" +
                std::to_string(kHeader + payload + kTrailer) + ")";
        return false;
    }
    if (limits.admit) {
        std::string why;
        if (!limits.admit(session_read_peak_bytes(size), why)) {
            st.error = SessionError::memory;
            if (!limits.stream || !limits.stream->budget) {
                error = "session file: " + why;
                return false;
            }
            stream = std::make_unique<SessionReadStream::Data>();
            stream->size = size;
            stream->left = limits.stream->budget;
            stream->block = f.block_size();
            const uint64_t blocks = (size - 1) / stream->block + 1;
            if (!stream->charge(1, kBlock + (1u << 20)) || !stream->charge(blocks, sizeof(uint64_t))) {
                error = "session file: not enough RAM for split transfer buffer";
                return false;
            }
            stream->hashes.reserve(size_t(blocks));
            stream->progress = limits.progress;
            st.error = SessionError::invalid;
        }
    }
    if (!f.admitted()) { st.error = f.kind(); error = "session file: first block: " + f.error(); return false; }
    if (stream) f.scan(*stream, limits.stream->cancelled);
    f.prefetch();
    SavedConversation parsed;
    In in{&f, SessionHasher(0), payload, error, limits};
    in.stream = stream.get();
    if (!(version == kSplitVersion ? get_stages(in, parsed, id) : get_payload(in, parsed))) {
        st.error = in.kind; return false;
    }
    if (in.left) { error = "session file: payload has " + std::to_string(in.left) + " unparsed bytes"; return false; }
    uint8_t t[kTrailer];
    if (!f.read(t, kTrailer)) { st.error = f.kind(); error = "session file: trailer read error: " + f.error(); return false; }
    uint64_t ph = 0;
    std::memcpy(&ph, t, 8);
    if (ph != in.hash.digest()) { error = "session file: payload checksum mismatch"; return false; }
    if (std::memcmp(t + 8, kEnd, 8) != 0) { error = "session file: bad end marker"; return false; }
    if (stream) {
        stream->buffer = f.release();
        stream->file = std::move(owned);
    }
    image = std::move(parsed);
    bytes = (size_t) size;
    st.error = SessionError::none;
    return true;
}
} // namespace

bool session_file_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
                       size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        std::unique_ptr<SessionReadStream::Data> stream;
        ok = read_impl(path, id, image, bytes, error, limits, st, stream);
        if (ok && stream) limits.stream->data_ = std::move(stream);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while reading " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

} // namespace strata::core
