#include "../pocketvina/lib/opencl_session.h"

#include <cassert>

namespace {
int created, released;
const auto handle = reinterpret_cast<cl_context>(1);
}

void SetupContext(cl_platform_id*, cl_device_id*, cl_context* context, cl_uint count, cl_int index) {
    assert(count == 1 && index == 0);
    ++created;
    *context = handle;
}

extern "C" cl_int clReleaseContext(cl_context context) {
    assert(context == handle);
    ++released;
    return CL_SUCCESS;
}

int main() {
    OpenCLTarget target{reinterpret_cast<cl_platform_id>(1), reinterpret_cast<cl_device_id>(2)};
    {
        opencl_host::Session session;
        assert(!created);
        assert(session.get(target) == handle);
        assert(session.get(target) == handle);
        assert(created == 1 && !released);
        try {
            session.get({target.platform, reinterpret_cast<cl_device_id>(3)});
            assert(false);
        } catch (const opencl_host::Error&) {}
        assert(created == 1 && !released);
    }
    assert(released == 1);
}
