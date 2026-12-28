#pragma once

#include "commonMacros.h"
#include "compute/memory_plan.h"

namespace opencl_host {

inline compute::MemoryPlan check_limits(cl_device_id device, size_t lanes, size_t payload, size_t relations) {
    cl_ulong allocation = 0, global = 0;
    cl_uint bits = 0;
    if (clGetDeviceInfo(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(allocation), &allocation, nullptr) ||
        clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global), &global, nullptr) ||
        clGetDeviceInfo(device, CL_DEVICE_ADDRESS_BITS, sizeof(bits), &bits, nullptr))
        throw std::runtime_error("Cannot query OpenCL memory limits");
    cl_bool unified = CL_TRUE;
    const bool shared = clGetDeviceInfo(device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified),
                                        &unified, nullptr) != CL_SUCCESS || unified != CL_FALSE;
    if (lanes > INT32_MAX) throw std::runtime_error("Too many OpenCL lanes");
    const auto states = compute::Bytes(lanes) * sizeof(output_type_cl);
    const auto coordinates = compute::Bytes(lanes) * sizeof(ligand_atom_coords_cl);
    return compute::memory_plan({allocation, global, bits, shared},
                                payload, sizeof(grids_cl), sizeof(mis_cl), sizeof(pre_cl),
                                {sizeof(pa_cl), sizeof(gb_cl), relations, GRIDS_SIZE * sizeof(float)},
                                {sizeof(random_maps), sizeof(m_cl), states, states, coordinates});
}

}  // namespace opencl_host
