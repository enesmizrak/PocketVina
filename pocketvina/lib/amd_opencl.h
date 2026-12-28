#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

#include "commonMacros.h"

namespace amd_opencl {

// Each command targets one second of host-observed execution time. Retain the
// existing 64-lane ceiling. A single lane can still exceed a driver timeout.
constexpr size_t max_batch = 64;
inline size_t next_batch(size_t count, double seconds) {
    if (seconds <= 0) return count;
    const double scaled = count / seconds;
    return scaled >= max_batch ? max_batch : std::max<size_t>(1, static_cast<size_t>(scaled));
}

inline cl_int dispatch(cl_command_queue queue, cl_kernel kernel, size_t lanes, cl_event* last,
                       void (*check)() = nullptr,
                       const std::function<void(cl_event, size_t, size_t)>& observe = {}) {
    if (!lanes) return CL_INVALID_GLOBAL_WORK_SIZE;
    using clock = std::chrono::steady_clock;
    size_t batch = max_batch;
    auto next_check = clock::now();
    for (size_t offset = 0; offset < lanes; ) {
        if (check && clock::now() >= next_check) {
            check();
            next_check = clock::now() + std::chrono::milliseconds(250);
        }
        // OpenCL includes this offset in get_global_id, preserving absolute lane identity.
        const size_t count = std::min(batch, lanes - offset);
        cl_event event = nullptr;
        const auto start = clock::now();
        cl_int status = clEnqueueNDRangeKernel(queue, kernel, 1, &offset, &count, nullptr, 0, nullptr, &event);
        if (status != CL_SUCCESS) return status;
        status = clWaitForEvents(1, &event);
        // Profiling output must not count towards the next command's adaptive time budget.
        const auto end = observe ? clock::now() : clock::time_point{};
        if (observe) {
            try {
                observe(event, offset, count);
            } catch (...) {
                clReleaseEvent(event);
                throw;
            }
        }
        if (status != CL_SUCCESS) {
            clReleaseEvent(event);
            return status;
        }
        offset += count;
        if (offset == lanes) {
            *last = event;
            return CL_SUCCESS;
        }
        if ((status = clReleaseEvent(event)) != CL_SUCCESS) return status;
        batch = next_batch(count, std::chrono::duration<double>((observe ? end : clock::now()) - start).count());
    }
    return CL_SUCCESS;
}

}  // namespace amd_opencl
