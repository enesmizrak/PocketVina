#pragma once

#include "../main/opencl_devices.h"
#include "wrapcl.h"

namespace opencl_host {

// Keep exactly one context per invocation. Queues, programs, kernel arguments and
// all data buffers belong to the individual job and are destroyed between jobs.
class Session {
    OpenCLTarget selected_{};
    cl_context context_{};
public:
    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() {
        if (context_) clReleaseContext(context_);
    }

    cl_context get(OpenCLTarget target) {
        if (!context_) {
            SetupContext(&target.platform, &target.device, &context_, 1, 0);
            selected_ = target;
        } else if (target.platform != selected_.platform || target.device != selected_.device) {
            throw Error("OpenCL device changed between batch jobs");
        }
        return context_;
    }
};

}  // namespace opencl_host
