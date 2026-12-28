// Simulate an in-order queue and driver limits without loading an ICD.
#include "../pocketvina/lib/amd_opencl.h"
#include "../pocketvina/lib/opencl_memory.h"
#include "../pocketvina/lib/opencl_resources.h"

#include <cassert>
#include <cstring>

struct _cl_event {};
namespace {
_cl_event event;
bool pending = false;
bool fail_wait = false;
size_t next_lane = 0;
int releases = 0;
constexpr size_t relations = 1024;
constexpr size_t payload = 1800000000;
cl_ulong allocation = payload;
cl_uint bits = 64;
cl_ulong capacity = 16ULL << 30;
cl_bool unified = CL_TRUE;
bool unknown = false;

template<class Test>
void rejects(Test test) {
    try {
        test();
        assert(false);
    } catch (const std::runtime_error&) {}
}
}  // namespace

cl_int clGetDeviceInfo(cl_device_id, cl_device_info field, size_t bytes, void* value, size_t*) {
    if (field == CL_DEVICE_HOST_UNIFIED_MEMORY) {
        if (unknown) return CL_INVALID_VALUE;
        assert(bytes == sizeof(cl_bool));
        *static_cast<cl_bool*>(value) = unified;
        return CL_SUCCESS;
    }
    if (field == CL_DEVICE_ADDRESS_BITS) {
        assert(bytes == sizeof(bits));
        *static_cast<cl_uint*>(value) = bits;
        return CL_SUCCESS;
    }
    assert(bytes == sizeof(cl_ulong));
    switch (field) {
        case CL_DEVICE_MAX_MEM_ALLOC_SIZE: *static_cast<cl_ulong*>(value) = allocation; break;
        case CL_DEVICE_GLOBAL_MEM_SIZE: *static_cast<cl_ulong*>(value) = capacity; break;
        default: return CL_INVALID_VALUE;
    }
    return CL_SUCCESS;
}

cl_int clEnqueueNDRangeKernel(cl_command_queue, cl_kernel, cl_uint dim, const size_t* offset,
                              const size_t* count, const size_t* local, cl_uint n, const cl_event*, cl_event* out) {
    assert(!pending && dim == 1 && *offset == next_lane && *count && *count <= 64 && !local && !n);
    next_lane += *count;
    pending = true;
    *out = &event;
    return CL_SUCCESS;
}

cl_int clWaitForEvents(cl_uint n, const cl_event* events) {
    assert(pending && n == 1 && *events == &event);
    pending = false;
    return fail_wait ? CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST : CL_SUCCESS;
}

cl_int clReleaseEvent(cl_event e) {
    assert(!pending && e == &event);
    ++releases;
    return CL_SUCCESS;
}

int main() {
    using namespace amd_opencl;
    assert(next_batch(64, 2.0) == 32);
    assert(next_batch(32, 0.125) == 64);
    assert(next_batch(1, 5.0) == 1);
    assert(next_batch(16, 0) == 16);
    cl_event last = nullptr;
    rejects([&] {
        dispatch(nullptr, nullptr, 1000, &last, [] { throw std::runtime_error("low memory"); });
    });
    assert(next_lane == 0 && !pending);
    assert(dispatch(nullptr, nullptr, 0, &last) == CL_INVALID_GLOBAL_WORK_SIZE);
    for (size_t lanes : {1, 63, 64, 65, 1000, 8000, 16385}) {
        next_lane = 0;
        last = nullptr;
        assert(dispatch(nullptr, nullptr, lanes, &last) == CL_SUCCESS);
        assert(next_lane == lanes && last == &event && !pending);
        clReleaseEvent(last);
    }
    next_lane = 0;
    size_t observed = 0;
    auto observe = [&](cl_event e, size_t offset, size_t count) {
        assert(!pending && e == &event && observed == offset && count);
        observed += count;
    };
    assert(dispatch(nullptr, nullptr, 131, &last, nullptr, observe) == CL_SUCCESS);
    assert(observed == 131);
    clReleaseEvent(last);
    next_lane = 0;
    const int before = releases;
    rejects([&] {
        dispatch(nullptr, nullptr, 65, &last, nullptr,
                 [](cl_event, size_t, size_t) { throw std::runtime_error("diagnostic failed"); });
    });
    assert(releases == before + 1);
    next_lane = 0;
    fail_wait = true;
    assert(dispatch(nullptr, nullptr, 1000, &last) == CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
    assert(next_lane == 64);

    using opencl_host::check_limits;
    const auto plan = check_limits(nullptr, 8000, payload, relations);
    const cl_ulong transfers = sizeof(m_cl) + sizeof(random_maps) +
        8000 * (2 * sizeof(output_type_cl) + sizeof(ligand_atom_coords_cl));
    assert(plan.per_ligand == 2 * transfers);
    assert(plan.search_device == payload + sizeof(pre_cl) + sizeof(grids_cl) + sizeof(mis_cl) + transfers);
    const cl_ulong staging = sizeof(pre_cl) + sizeof(mis_cl) + sizeof(pa_cl) + sizeof(gb_cl) +
        relations + GRIDS_SIZE * sizeof(float) + sizeof(grids_cl);
    const cl_ulong search_host = sizeof(grids_cl) + sizeof(mis_cl) + transfers;
    assert(plan.host_peak == std::max(staging + plan.grid_device, search_host + plan.search_device));
    unified = CL_FALSE;
    const auto dedicated = check_limits(nullptr, 8000, payload, relations);
    assert(dedicated.per_ligand == transfers && dedicated.host_peak == std::max(staging, search_host));
    unknown = true;
    assert(check_limits(nullptr, 8000, payload, relations).host_peak == plan.host_peak);
    capacity = std::max(plan.grid_device, plan.search_device);
    check_limits(nullptr, 8000, payload, relations);
    --capacity;
    rejects([] { check_limits(nullptr, 8000, payload, relations); });
    capacity = plan.grid_device - 1;
    rejects([] { check_limits(nullptr, 1, payload, relations); });
    capacity = 16ULL << 30;
    rejects([] { check_limits(nullptr, std::numeric_limits<size_t>::max(), payload, relations); });
    rejects([] { check_limits(nullptr, allocation / sizeof(ligand_atom_coords_cl) + 1, payload, relations); });
    --allocation;
    rejects([] { check_limits(nullptr, 1, payload, relations); });
    ++allocation;
    bits = 16;
    rejects([] { check_limits(nullptr, 1, payload, relations); });

    output_type_cl result{};
    ligand_atom_coords_cl coords{};
    auto inspect = [&] { opencl_host::validate_output(result, coords, 2, 17); };
    inspect();
    for (float* word : {&result.e, &result.position[2], &result.orientation[0],
                        &result.lig_torsion[1], &coords.coords[MAX_NUM_OF_ATOMS - 1][2]}) {
        std::memset(word, 0xff, sizeof(float));
        rejects(inspect);
        *word = std::numeric_limits<float>::infinity();
        rejects(inspect);
        *word = 0;
    }
    result.lig_torsion[2] = std::numeric_limits<float>::quiet_NaN();
    inspect();
}
