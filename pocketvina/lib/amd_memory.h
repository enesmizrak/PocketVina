#pragma once

#include <cstdint>
#include <string>

namespace amd_opencl {

constexpr uint64_t host_reserve = 2ULL << 30;

// Linux host and visible ancestor cgroup limits. The alternate proc directory
// lets tests exercise the same file parsing without changing system limits.
uint64_t available_memory(const std::string& proc = "/proc");
void require_memory(uint64_t available, uint64_t pending);
void check_reserve();

// One AMD invocation per user cache directory, including kernel compilation.
class Reservation {
    int fd;
public:
    Reservation();
    ~Reservation();
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
};

}  // namespace amd_opencl
