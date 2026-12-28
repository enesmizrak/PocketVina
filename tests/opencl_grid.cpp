// Verify the device layout and partial submission cleanup without allocating a full grid.
#include "../pocketvina/lib/opencl_resources.h"

#include <cassert>
#include <cstring>
#include <limits>

namespace {
constexpr size_t payload = 17 * 8 * 2 * 3 * 4 * sizeof(float);
const auto queue = reinterpret_cast<cl_command_queue>(1);
const auto buffer = reinterpret_cast<cl_mem>(2);
grids_cl headers{};
cl_event events[3]{};
int step, fail_at, drains;
bool profiling;

cl_int submit(int command, cl_event* out) {
    assert(++step == command);
    assert(out == (profiling ? &events[command - 1] : nullptr));
    return step == fail_at ? CL_OUT_OF_RESOURCES : CL_SUCCESS;
}
}  // namespace

extern "C" {
cl_int clEnqueueFillBuffer(cl_command_queue q, cl_mem mem, const void* pattern, size_t width, size_t offset,
                           size_t bytes, cl_uint count, const cl_event* wait, cl_event* out) {
    assert(q == queue && mem == buffer && !offset && !count && !wait);
    assert(bytes == payload && width == sizeof(cl_uint) && *static_cast<const cl_uint*>(pattern) == 0);
    return submit(1, out);
}

cl_int clEnqueueWriteBuffer(cl_command_queue q, cl_mem mem, cl_bool blocking, size_t offset, size_t bytes,
                            const void* src, cl_uint count, const cl_event* wait, cl_event* out) {
    assert(q == queue && mem == buffer && !blocking && !offset && !count && !wait);
    assert(src == &headers && bytes == sizeof(grids_cl));
    return submit(2, out);
}

cl_int clFinish(cl_command_queue q) {
    assert(q == queue && step > 0);
    ++drains;
    return CL_SUCCESS;
}
}  // extern "C"

template<class F>
void rejects(F fn) {
    try {
        fn();
        assert(false);
    } catch (const std::invalid_argument&) {
    } catch (const std::runtime_error&) {}
}

void check_launch() {
    using opencl_host::GridLaunch;
    using Shape = GridLaunch::Shape;
    constexpr size_t limit = 200;
    assert((GridLaunch({128, 198, 199}).global == Shape{132, 200, 200}));
    assert((GridLaunch::local == Shape{4, 4, 4}));
    assert((GridLaunch({1, 54, 127}).global == Shape{4, 56, 128}));
    size_t axes[] = {4, 4, 4};
    GridLaunch::check_limits(64, 64, axes);
    rejects([&] { GridLaunch::check_limits(63, 64, axes); });
    rejects([&] { GridLaunch::check_limits(64, 63, axes); });
    for (size_t axis = 0; axis < 3; ++axis) {
        axes[axis] = 3;
        rejects([&] { GridLaunch::check_limits(64, 64, axes); });
        axes[axis] = 4;
        assert(!GridLaunch::valid_intervals(std::numeric_limits<double>::quiet_NaN()));
        assert(!GridLaunch::valid_intervals(std::numeric_limits<double>::infinity()));
        Shape intervals = {4, 7, 9};
        for (auto bad : {size_t(0), limit, std::numeric_limits<size_t>::max()}) {
            intervals[axis] = bad;
            rejects([&] { GridLaunch launch(intervals); });
        }
        for (size_t n = 2; n <= limit; ++n) {
            intervals[axis] = n - 1;
            const GridLaunch launch(intervals);
            Shape points = {5, 8, 10};
            points[axis] = n;
            launch.check_shape(points);
            ++points[axis];
            rejects([&] { launch.check_shape(points); });
            // Every endpoint must be covered, with less than one group of padding.
            assert(launch.points[axis] == n && launch.global[axis] % 4 == 0);
            assert(launch.global[axis] >= n && launch.global[axis] - n < 4);
        }
    }
}

int main() {
    check_launch();
    assert(opencl_host::GridLaunch({1, 2, 3}).bytes() == payload);
    assert(opencl_host::GridLaunch({54, 54, 54}).bytes() == 90508000);
    assert(opencl_host::GridLaunch({199, 199, 199}).bytes() == 4352000000ULL);
    using namespace opencl_host;
    for (bool enabled : {false, true}) {
        profiling = enabled;
        for (fail_at = 0; fail_at <= 2; ++fail_at) {
            step = drains = 0;
            try {
                Buffers owner(queue);
                owner.clear_grid(buffer, payload, enabled ? &events[0] : nullptr);
                owner.write(buffer, sizeof(headers), &headers, enabled ? &events[1] : nullptr);
                owner.finish();
                assert(!fail_at && step == 2);
            } catch (const Error& e) {
                assert(fail_at && step == fail_at && std::strstr(e.what(), "CL_OUT_OF_RESOURCES"));
            }
            // A successful first enqueue requires a drain even when a later enqueue fails.
            assert(drains == (fail_at != 1));
        }
    }
}
