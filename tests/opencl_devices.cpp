// Link directly to the inventory code. No GPU, OpenCL library or context is needed.
#include <CL/opencl.h>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <string>

#include "../pocketvina/lib/json.hpp"
#include "../pocketvina/main/opencl_devices.h"

struct _cl_platform_id { const char* name; };
struct _cl_device_id { cl_uint vendor; };

namespace {
_cl_platform_id platforms[] = {{"CPU only"}, {"rusticl"}, {"NVIDIA CUDA"}};
_cl_device_id gpus[] = {{0x1002}, {0x8086}, {0x10de}};
cl_int platform_status = CL_SUCCESS;
bool fail_last = false;
bool compiler = true;
bool language = true;

cl_int copy(const void* data, size_t bytes, size_t capacity, void* dst, size_t* length) {
    if (length) *length = bytes;
    if (dst) {
        if (capacity < bytes) return CL_INVALID_VALUE;
        std::memcpy(dst, data, bytes);
    }
    return CL_SUCCESS;
}
}  // namespace

cl_int clGetPlatformIDs(cl_uint n, cl_platform_id* out, cl_uint* count) {
    if (platform_status != CL_SUCCESS) return platform_status;
    if (count) *count = 3;
    if (out) {
        assert(n == 3);
        for (int i = 0; i < 3; ++i) out[i] = &platforms[i];
    }
    return CL_SUCCESS;
}

cl_int clGetPlatformInfo(cl_platform_id p, cl_platform_info field, size_t size, void* out, size_t* length) {
    const char* value = field == CL_PLATFORM_NAME ? p->name : "test";
    return copy(value, std::strlen(value) + 1, size, out, length);
}

cl_int clGetDeviceIDs(cl_platform_id p, cl_device_type type, cl_uint n, cl_device_id* out, cl_uint* count) {
    assert(type == CL_DEVICE_TYPE_GPU);
    if (p == &platforms[0]) return CL_DEVICE_NOT_FOUND;
    if (fail_last && p == &platforms[2]) return CL_OUT_OF_RESOURCES;
    const bool mesa = p == &platforms[1];
    if (count) *count = mesa ? 2 : 1;
    if (out) {
        assert(n == (mesa ? 2u : 1u));
        out[0] = mesa ? &gpus[0] : &gpus[2];
        if (mesa) out[1] = &gpus[1];
    }
    return CL_SUCCESS;
}

cl_int clGetDeviceInfo(cl_device_id d, cl_device_info field, size_t size, void* out, size_t* length) {
    const bool amd = d == &gpus[0];
    const cl_bool available = d != &gpus[1];
    const cl_ulong memory = 1ULL << 34;
    const size_t group = 256;
    const char* value = "test";
    switch (field) {
        case CL_DEVICE_VENDOR_ID: return copy(&d->vendor, sizeof(d->vendor), size, out, length);
        case CL_DEVICE_COMPILER_AVAILABLE: {
            const cl_bool enabled = compiler;
            return copy(&enabled, sizeof(enabled), size, out, length);
        }
        case CL_DEVICE_AVAILABLE: return copy(&available, sizeof(available), size, out, length);
        case CL_DEVICE_GLOBAL_MEM_SIZE:
        case CL_DEVICE_MAX_MEM_ALLOC_SIZE: return copy(&memory, sizeof(memory), size, out, length);
        case CL_DEVICE_MAX_WORK_GROUP_SIZE: return copy(&group, sizeof(group), size, out, length);
        case CL_DEVICE_NAME: value = "card \"a\"\n"; break;
        case CL_DEVICE_OPENCL_C_VERSION: value = "OpenCL C 1.2"; break;
        case CL_DEVICE_OPENCL_C_ALL_VERSIONS: {
            if (!amd || !language) return CL_INVALID_VALUE;
            const cl_name_version versions[] = {{CL_MAKE_VERSION(1, 2, 0), "OpenCL C"},
                                                {CL_MAKE_VERSION(3, 0, 0), "OpenCL C"}};
            return copy(versions, sizeof(versions), size, out, length);
        }
        case CL_DEVICE_EXTENSIONS: value = "cl_khr_device_uuid cl_khr_pci_bus_info"; break;
        case CL_DEVICE_UUID_KHR: {
            unsigned char uuid[16] = {};
            if (amd) uuid[15] = 0xab;
            return copy(uuid, sizeof(uuid), size, out, length);
        }
        case CL_DEVICE_PCI_BUS_INFO_KHR: {
            if (!amd) return CL_INVALID_VALUE;
            const cl_device_pci_bus_info_khr pci = {1, 0x63, 2, 1};
            return copy(&pci, sizeof(pci), size, out, length);
        }
    }
    return copy(value, std::strlen(value) + 1, size, out, length);
}

void reject(const std::string& selector, const std::string& expected) {
    try {
        select_amd_gpu(selector);
        assert(false);
    } catch (const std::runtime_error& error) {
        assert(std::string(error.what()).find(expected) != std::string::npos);
    }
}

int main() {
    using nlohmann::json;
    platform_status = CL_PLATFORM_NOT_FOUND_KHR;
    assert(json::parse(opencl_device_inventory()).at("devices") == json::array());
    reject("amd", "No matching");
    platform_status = CL_SUCCESS;
    const auto inventory = json::parse(opencl_device_inventory());
    assert(inventory.at("schema_version") == 1);
    const auto& devices = inventory.at("devices");
    assert(devices.size() == 3);
    const auto& amd = devices[0];
    assert(amd.at("platform") == "rusticl" && amd.at("vendor_family") == "amd");
    assert(amd.at("device") == "card \"a\"\n");
    assert(amd.at("pci") == "0001:63:02.1" && amd.at("uuid") == "00000000-0000-0000-0000-0000000000ab");
    assert(amd.at("global_memory_bytes") == (1ULL << 34));
    assert(amd.at("opencl_c_versions") == json::array({"1.2", "3.0"}));
    assert(devices[1].at("vendor_family") == "other" && devices[1].at("available") == false);
    assert(devices[1].at("platform_index") == 1 && devices[1].at("device_index") == 1);
    assert(devices[2].at("vendor_family") == "nvidia" && devices[2].at("compiler_available") == true);
    assert(devices[2].at("pci").is_null() && devices[2].at("uuid").is_null());
    assert(devices[2].at("opencl_c_versions").empty());
    assert(select_amd_gpu("amd").platform == &platforms[1]);
    assert(select_amd_gpu("pci:0001:63:02.1").device == &gpus[0]);
    assert(select_amd_gpu("uuid:00000000-0000-0000-0000-0000000000ab").device == &gpus[0]);
    reject("pci:0001:63:02.0", "No matching");
    reject("nvidia", "No matching");
    compiler = false;
    reject("amd", "compiler");
    compiler = true;
    language = false;
    reject("amd", "OpenCL C 3.0");
    language = true;
    gpus[2].vendor = 0x1002;
    reject("amd", "Ambiguous");
    assert(select_amd_gpu("pci:0001:63:02.1").device == &gpus[0]);
    gpus[2].vendor = 0x10de;
    gpus[0].vendor = 0x10de;
    gpus[1].vendor = 0x1002;
    reject("amd", "unavailable");
    gpus[0].vendor = 0x1002;
    gpus[1].vendor = 0x8086;
    fail_last = true;
    reject("amd", "clGetDeviceIDs");
    try {
        opencl_device_inventory();
    } catch (const std::runtime_error& error) {
        return std::string(error.what()).find("clGetDeviceIDs") == std::string::npos;
    }
    return 1;
}
