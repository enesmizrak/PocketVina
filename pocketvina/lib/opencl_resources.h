#pragma once

#include "wrapcl.h"
#include "opencl_grid.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace opencl_host {

// Check every field consumed by cl_to_vina, including the zero-padded coordinate tail.
inline void validate_output(const output_type_cl& result, const ligand_atom_coords_cl& coords, int torsions, int lane) {
    auto check = [lane](float value) {
        if (!std::isfinite(value))
            throw Error("Missing or non-finite OpenCL output at lane " + std::to_string(lane));
    };
    check(result.e);
    for (float value : result.position) check(value);
    for (float value : result.orientation) check(value);
    for (int j = 0; j < torsions; ++j) check(result.lig_torsion[j]);
    for (const auto& xyz : coords.coords)
        for (float value : xyz) check(value);
}

class Event {
    cl_event event_ = nullptr;
public:
    Event() = default;
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cl_event* out() { return &event_; }
    cl_event get() const { return event_; }
    void close() {
        if (event_) checkErr(clReleaseEvent(std::exchange(event_, nullptr)), "clReleaseEvent");
    }
    ~Event() {
        if (event_) clReleaseEvent(event_);
    }
};

// A queue is borrowed from the engine. Nonblocking transfers must finish before
// any of their host pointers are freed, including when a later enqueue fails.
class Buffers {
    using Host = std::unique_ptr<void, decltype(&std::free)>;
    cl_command_queue queue_;
    bool pending_ = false;
    std::vector<Host> host_;
    std::vector<cl_mem> device_;

public:
    explicit Buffers(cl_command_queue queue) : queue_(queue) {}
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;

    void* allocate(size_t bytes) {
        Host p(std::malloc(bytes), std::free);
        if (!p) throw std::bad_alloc();
        host_.push_back(std::move(p));
        return host_.back().get();
    }

    cl_mem buffer(cl_context context, cl_mem_flags flags, size_t bytes) {
        // Reserve storage before asking the driver for a handle.
        device_.push_back(nullptr);
        CreateDeviceBuffer(&device_.back(), flags, bytes, context);
        return device_.back();
    }

    // Initialize in the in-order queue. Unwritten outputs remain quiet NaNs
    // without copying uninitialized host memory to the device.
    cl_mem output_buffer(cl_context context, size_t bytes, cl_event* event = nullptr) {
        static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == sizeof(cl_uint));
        const cl_uint pattern = 0xffffffffu;
        cl_mem mem = buffer(context, CL_MEM_WRITE_ONLY, bytes);
        checkErr(clEnqueueFillBuffer(queue_, mem, &pattern, sizeof(pattern), 0, bytes, 0, nullptr, event),
                 "clEnqueueFillBuffer");
        pending_ = true;
        return mem;
    }

    void write(cl_mem buffer, size_t bytes, const void* src, cl_event* event = nullptr) {
        checkErr(clEnqueueWriteBuffer(queue_, buffer, CL_FALSE, 0, bytes, src, 0, nullptr, event),
                 "clEnqueueWriteBuffer");
        pending_ = true;
    }

    void clear_grid(cl_mem payload, size_t bytes, cl_event* event = nullptr) {
        const cl_uint zero = 0;
        checkErr(clEnqueueFillBuffer(queue_, payload, &zero, sizeof(zero), 0, bytes,
                                     0, nullptr, event), "clEnqueueFillBuffer(grid)");
        pending_ = true;
    }

    void read(cl_mem buffer, size_t bytes, void* dst, cl_event* event = nullptr) {
        checkErr(clEnqueueReadBuffer(queue_, buffer, CL_FALSE, 0, bytes, dst, 0, nullptr, event),
                 "clEnqueueReadBuffer");
        pending_ = true;
    }

    void finish() {
        if (pending_) checkErr(clFinish(queue_), "clFinish");
        pending_ = false;
    }

    void close() {
        finish();
        while (!device_.empty()) {
            auto mem = device_.back();
            device_.pop_back();
            if (mem) checkErr(clReleaseMemObject(mem), "clReleaseMemObject");
        }
        host_.clear();
    }

    ~Buffers() noexcept {
        const auto status = pending_ ? clFinish(queue_) : CL_SUCCESS;
        if (status != CL_SUCCESS) {
            // An unconfirmed transfer may still access staging. Even unwinding
            // the enclosing scope would invalidate borrowed host pointers.
            std::fprintf(stderr, "Fatal OpenCL error: cannot drain pending host transfers Err%d:%s\n",
                         status, getErrorString(status));
            std::fflush(stderr);
            std::_Exit(EXIT_FAILURE);
        }
        for (auto mem : device_) if (mem) clReleaseMemObject(mem);
    }
};

}  // namespace opencl_host
