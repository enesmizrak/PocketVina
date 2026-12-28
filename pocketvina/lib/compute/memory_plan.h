#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace compute {

using Bytes = std::uint64_t;

inline Bytes sum(std::initializer_list<Bytes> sizes) {
    Bytes total = 0;
    for (auto size : sizes) {
        if (size > UINT64_MAX - total) throw std::overflow_error("Buffer size overflow");
        total += size;
    }
    return total;
}

struct DeviceLimits {
    Bytes allocation, global;
    unsigned address_bits;
    bool shared_memory;

    void check(Bytes bytes) const {
        if (address_bits != 32 && address_bits != 64) throw std::runtime_error("Unsupported device address width");
        if (bytes > allocation || bytes > SIZE_MAX || (address_bits == 32 && bytes > UINT32_MAX))
            throw std::runtime_error("Device allocation limit exceeded for " + std::to_string(bytes) + " bytes");
    }
};

struct MemoryPlan {
    Bytes grid_device, search_device, host_peak, per_ligand;
};

// Size each live phase independently. The grid payload is generated on the device.
// Metadata and settings remain on the host until the last input has completed.
inline MemoryPlan memory_plan(DeviceLimits limits, Bytes payload, Bytes metadata, Bytes settings,
                              Bytes lookup, std::initializer_list<Bytes> generation,
                              std::initializer_list<Bytes> per_input) {
    for (auto bytes : {payload, metadata, settings, lookup}) limits.check(bytes);
    for (auto bytes : generation) limits.check(bytes);
    for (auto bytes : per_input) limits.check(bytes);
    const auto shared = sum({payload, metadata, settings, lookup});
    const auto grid = sum({shared, sum(generation)});
    const auto input = sum(per_input);
    const auto search = sum({shared, input});
    if (std::max(grid, search) > limits.global)
        throw std::runtime_error("Live device buffers exceed total memory");
    const auto grid_host = sum({grid - payload, limits.shared_memory ? grid : 0});
    const auto search_host = sum({metadata, settings, input, limits.shared_memory ? search : 0});
    return {grid, search, std::max(grid_host, search_host), sum({input, limits.shared_memory ? input : 0})};
}

}  // namespace compute
