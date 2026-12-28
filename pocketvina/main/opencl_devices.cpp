#include "opencl_devices.h"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "../lib/json.hpp"

namespace {
using nlohmann::json;

void check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with OpenCL error " + std::to_string(status));
}

template<class Id, class Query>
std::string text(Query query, Id id, cl_uint field) {
    size_t size = 0;
    check(query(id, field, 0, nullptr, &size), "OpenCL string size query");
    if (!size) return {};
    std::vector<char> bytes(size);
    check(query(id, field, size, bytes.data(), nullptr), "OpenCL string query");
    return std::string(bytes.begin(), std::find(bytes.begin(), bytes.end(), '\0'));
}

template<class T>
T property(cl_device_id device, cl_device_info field) {
    T value{};
    check(clGetDeviceInfo(device, field, sizeof(value), &value, nullptr), "clGetDeviceInfo");
    return value;
}

json languages(cl_device_id device) {
    json versions = json::array();
#ifdef CL_DEVICE_OPENCL_C_ALL_VERSIONS
    // OpenCL 3.0 can report 1.2 as the default language even when 3.0 is supported.
    size_t bytes = 0;
    const auto field = CL_DEVICE_OPENCL_C_ALL_VERSIONS;
    const cl_int status = clGetDeviceInfo(device, field, 0, nullptr, &bytes);
    if (status == CL_INVALID_VALUE) return versions;  // older runtime
    check(status, "CL_DEVICE_OPENCL_C_ALL_VERSIONS");
    if (bytes % sizeof(cl_name_version)) throw std::runtime_error("Invalid OpenCL C version list size");
    std::vector<cl_name_version> list(bytes / sizeof(cl_name_version));
    if (bytes) check(clGetDeviceInfo(device, field, bytes, list.data(), nullptr), "OpenCL C version list");
    for (const auto& entry : list) {
        versions.push_back(std::to_string(CL_VERSION_MAJOR(entry.version)) + "." +
                           std::to_string(CL_VERSION_MINOR(entry.version)));
    }
#endif
    return versions;
}

void identities(json& row, cl_device_id device) {
    row["uuid"] = nullptr;
    row["pci"] = nullptr;
    std::istringstream extensions(text(clGetDeviceInfo, device, CL_DEVICE_EXTENSIONS));
    std::string extension;
    while (extensions >> extension) {
#ifdef CL_DEVICE_UUID_KHR
        if (extension == "cl_khr_device_uuid") {
            unsigned char bytes[CL_UUID_SIZE_KHR] = {};
            if (clGetDeviceInfo(device, CL_DEVICE_UUID_KHR, sizeof(bytes), bytes, nullptr) != CL_SUCCESS ||
                std::all_of(bytes, bytes + sizeof(bytes), [](unsigned char b) { return b == 0; })) continue;
            std::ostringstream uuid;
            uuid << std::hex << std::setfill('0');
            for (size_t i = 0; i < sizeof(bytes); ++i) {
                if (i == 4 || i == 6 || i == 8 || i == 10) uuid << '-';
                uuid << std::setw(2) << static_cast<unsigned>(bytes[i]);
            }
            row["uuid"] = uuid.str();
        }
#endif
#ifdef CL_DEVICE_PCI_BUS_INFO_KHR
        if (extension == "cl_khr_pci_bus_info") {
            cl_device_pci_bus_info_khr info{};
            if (clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(info), &info, nullptr) != CL_SUCCESS ||
                info.pci_domain > 0xffff || info.pci_bus > 0xff || info.pci_device > 31 || info.pci_function > 7)
                continue;
            std::ostringstream pci;
            pci << std::hex << std::setfill('0') << std::setw(4) << info.pci_domain << ':'
                << std::setw(2) << info.pci_bus << ':' << std::setw(2) << info.pci_device << '.' << info.pci_function;
            row["pci"] = pci.str();
        }
#endif
    }
}

json describe(cl_platform_id platform, cl_device_id device, cl_uint p, cl_uint d) {
    const auto vendor = property<cl_uint>(device, CL_DEVICE_VENDOR_ID);
    json row = {
        {"platform_index", p}, {"device_index", d},
        {"platform", text(clGetPlatformInfo, platform, CL_PLATFORM_NAME)},
        {"platform_vendor", text(clGetPlatformInfo, platform, CL_PLATFORM_VENDOR)},
        {"platform_version", text(clGetPlatformInfo, platform, CL_PLATFORM_VERSION)},
        {"device", text(clGetDeviceInfo, device, CL_DEVICE_NAME)},
        {"vendor", text(clGetDeviceInfo, device, CL_DEVICE_VENDOR)},
        {"vendor_id", vendor},
        {"vendor_family", vendor == 0x1002 ? "amd" : vendor == 0x10de ? "nvidia" : "other"},
        {"driver", text(clGetDeviceInfo, device, CL_DRIVER_VERSION)},
        {"device_version", text(clGetDeviceInfo, device, CL_DEVICE_VERSION)},
        {"available", property<cl_bool>(device, CL_DEVICE_AVAILABLE) == CL_TRUE},
        {"compiler_available", property<cl_bool>(device, CL_DEVICE_COMPILER_AVAILABLE) == CL_TRUE},
        {"opencl_c", text(clGetDeviceInfo, device, CL_DEVICE_OPENCL_C_VERSION)},
        {"opencl_c_versions", languages(device)},
        {"global_memory_bytes", property<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_SIZE)},
        {"max_allocation_bytes", property<cl_ulong>(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE)},
        {"max_work_group_size", property<size_t>(device, CL_DEVICE_MAX_WORK_GROUP_SIZE)}
    };
    identities(row, device);
    return row;
}

template<class Visit>
void visit_gpus(Visit visit) {
    cl_uint count = 0;
    const cl_int status = clGetPlatformIDs(0, nullptr, &count);
    if (status == CL_PLATFORM_NOT_FOUND_KHR) return;
    check(status, "clGetPlatformIDs");
    if (!count) return;
    std::vector<cl_platform_id> platforms(count);
    check(clGetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");
    for (cl_uint p = 0; p < count; ++p) {
        cl_uint n = 0;
        const cl_int result = clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, 0, nullptr, &n);
        if (result == CL_DEVICE_NOT_FOUND) continue;
        check(result, "clGetDeviceIDs");
        if (!n) continue;
        std::vector<cl_device_id> devices(n);
        check(clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, n, devices.data(), nullptr), "clGetDeviceIDs");
        for (cl_uint d = 0; d < n; ++d)
            visit(platforms[p], devices[d], p, d);
    }
}
}  // namespace

std::string opencl_device_inventory() {
    json inventory = {{"schema_version", 1}, {"devices", json::array()}};
    visit_gpus([&](cl_platform_id platform, cl_device_id device, cl_uint p, cl_uint d) {
        inventory["devices"].push_back(describe(platform, device, p, d));
    });
    return inventory.dump(-1, ' ', false, json::error_handler_t::replace);
}

OpenCLTarget select_amd_gpu(const std::string& selector) {
    OpenCLTarget target{};
    visit_gpus([&](cl_platform_id platform, cl_device_id device, cl_uint, cl_uint) {
        if (property<cl_uint>(device, CL_DEVICE_VENDOR_ID) != 0x1002) return;
        if (selector != "amd") {
            json ids;
            identities(ids, device);
            if (!(ids["pci"].is_string() && selector == "pci:" + ids["pci"].get<std::string>()) &&
                !(ids["uuid"].is_string() && selector == "uuid:" + ids["uuid"].get<std::string>())) return;
        }
        if (target.device)
            throw std::runtime_error("Ambiguous AMD GPU selection. Use a unique PCI address or UUID, or restrict visible ICDs");
        target = {platform, device};
    });
    if (!target.device)
        throw std::runtime_error("No matching AMD GPU. Check --list-devices and use amd, pci:ADDRESS or uuid:UUID");
    if (!property<cl_bool>(target.device, CL_DEVICE_AVAILABLE) ||
        !property<cl_bool>(target.device, CL_DEVICE_COMPILER_AVAILABLE))
        throw std::runtime_error("Selected AMD GPU or its OpenCL compiler is unavailable");
    const auto versions = languages(target.device);
    if (std::find(versions.begin(), versions.end(), "3.0") == versions.end() &&
        text(clGetDeviceInfo, target.device, CL_DEVICE_OPENCL_C_VERSION).find("OpenCL C 3.0") != 0)
        throw std::runtime_error("Selected AMD GPU requires OpenCL C 3.0");
    return target;
}
