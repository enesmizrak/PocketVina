#include "amd_memory.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <experimental/filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>

#ifdef __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace amd_opencl {
namespace {
namespace fs = std::experimental::filesystem;

std::ifstream input(const fs::path& path) {
    std::ifstream file(path.string());
    if (!file) throw std::runtime_error("Cannot read AMD memory limits from " + path.string());
    return file;
}

uint64_t number(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Invalid memory counter: " + value);
    return std::stoull(value);
}

std::string counter(const fs::path& path) {
    auto file = input(path);
    std::string value, extra;
    if (!(file >> value) || file >> extra)
        throw std::runtime_error("Invalid memory counter in " + path.string());
    return value;
}

uint64_t mem_available(const fs::path& proc) {
    auto file = input(proc / "meminfo");
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream row(line);
        std::string key, value, unit, extra;
        if (row >> key && key == "MemAvailable:") {
            if (!(row >> value >> unit) || unit != "kB" || row >> extra ||
                number(value) > std::numeric_limits<uint64_t>::max() / 1024)
                throw std::runtime_error("Invalid MemAvailable in meminfo");
            return number(value) * 1024;
        }
    }
    throw std::runtime_error("Cannot determine MemAvailable from meminfo");
}

bool has_memory(const std::string& list) {
    return ("," + list + ",").find(",memory,") != std::string::npos;
}

// mountinfo encodes whitespace and backslashes as octal sequences.
std::string mount_path(const std::string& value) {
    std::string path;
    for (size_t i = 0; i < value.size(); ++i) {
        if (value[i] != '\\') {
            path += value[i];
            continue;
        }
        const auto octal = value.substr(i + 1, 3);
        if (octal.size() != 3 || octal.find_first_not_of("01234567") != std::string::npos)
            throw std::runtime_error("Invalid cgroup mount path");
        path += static_cast<char>(std::stoi(octal, nullptr, 8));
        i += 3;
    }
    return path;
}

struct Hierarchy {
    fs::path mount, current;
    bool v1, root;
};

Hierarchy hierarchy(const fs::path& proc) {
    auto groups = input(proc / "self/cgroup");
    std::string line, unified, memory;
    while (std::getline(groups, line)) {
        std::istringstream fields(line);
        std::string id, controllers, path;
        if (!std::getline(fields, id, ':') || !std::getline(fields, controllers, ':') || !std::getline(fields, path))
            throw std::runtime_error("Invalid cgroup membership");
        if (id == "0" && controllers.empty()) unified = path;
        if (has_memory(controllers)) memory = path;
    }
    const bool v1 = !memory.empty();
    const auto& member = v1 ? memory : unified;
    if (member.empty() || member[0] != '/' || member.find("//") != std::string::npos ||
        (member + "/").find("/../") != std::string::npos || (member + "/").find("/./") != std::string::npos)
        throw std::runtime_error("Cannot resolve memory cgroup membership");

    // Prefer the broadest visible mount, including ancestors above any bind mount.
    auto mounts = input(proc / "self/mountinfo");
    std::string base, point;
    while (std::getline(mounts, line)) {
        const size_t split = line.find(" - ");
        if (split == std::string::npos) continue;
        std::istringstream type(line.substr(split + 3));
        std::string kind, source, options;
        if (!(type >> kind >> source >> options) || kind != (v1 ? "cgroup" : "cgroup2") ||
            (v1 && !has_memory(options))) continue;
        std::istringstream fields(line.substr(0, split));
        std::string ignored, root, target;
        if (!(fields >> ignored >> ignored >> ignored >> root >> target)) continue;
        root = mount_path(root);
        if (root != "/" && member != root && member.find(root + "/") != 0) continue;
        if (base.empty() || root.size() < base.size()) {
            base = root;
            point = mount_path(target);
        }
    }
    if (base.empty() || point.empty() || point[0] != '/')
        throw std::runtime_error("No visible mount for the memory cgroup");
    fs::path current(point);
    if (member != base) current /= member.substr(base == "/" ? 1 : base.size() + 1);
    return {point, current, v1, base == "/"};
}
}  // namespace

uint64_t available_memory(const std::string& proc) {
    uint64_t available = mem_available(proc);
    auto h = hierarchy(proc);
    for (;;) {
        const bool at_mount = h.current == h.mount;
        const auto limit = h.current / (h.v1 ? "memory.limit_in_bytes" : "memory.max");
        // The v2 root has no memory.max. A namespace root can still have one.
        if (!h.v1 && at_mount && h.root && !fs::exists(limit)) {
            auto controllers = input(h.current / "cgroup.controllers");
            std::string name;
            while (controllers >> name)
                if (name == "memory") return available;
            throw std::runtime_error("Memory cgroup controller is unavailable");
        }
        const auto maximum = counter(limit);
        if (h.v1 || maximum != "max") {
            const auto bytes = number(maximum);
            const auto used = number(counter(h.current / (h.v1 ? "memory.usage_in_bytes" : "memory.current")));
            available = std::min(available, used >= bytes ? uint64_t{0} : bytes - used);
        }
        if (at_mount) return available;
        h.current = h.current.parent_path();
    }
}

void require_memory(uint64_t available, uint64_t pending) {
    if (available < host_reserve || pending > available - host_reserve)
        throw std::runtime_error("Insufficient AMD host/cgroup memory (" + std::to_string(available) +
                                 " bytes available, " + std::to_string(pending) + " pending, 2 GiB reserve)");
}

void check_reserve() {
    require_memory(available_memory(), 0);
}

#ifdef __linux__
Reservation::Reservation() {
    const char* cache = std::getenv("XDG_CACHE_HOME");
    const char* home = std::getenv("HOME");
    fs::path root;
    if (cache && *cache == '/') root = cache;
    else if (home && *home == '/') root = fs::path(home) / ".cache";
    else throw std::runtime_error("Cannot locate the user cache for the AMD engine lock");
    const auto dir = root / "pocketvina";
    fs::create_directories(dir);
    fd = open((dir / "amd-engine.lock").c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "Cannot open AMD engine lock");
    struct stat info{};
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_uid != getuid() || info.st_nlink != 1) {
        close(fd);
        throw std::runtime_error("Invalid AMD engine lock file");
    }
    if (flock(fd, LOCK_EX | LOCK_NB)) {
        const int error = errno;
        close(fd);
        if (error == EWOULDBLOCK) throw std::runtime_error("Another AMD engine is already running");
        throw std::system_error(error, std::generic_category(), "Cannot acquire AMD engine lock");
    }
}

Reservation::~Reservation() { close(fd); }
#else
Reservation::Reservation() { throw std::runtime_error("Experimental AMD execution requires Linux"); }
Reservation::~Reservation() = default;
#endif
}  // namespace amd_opencl
