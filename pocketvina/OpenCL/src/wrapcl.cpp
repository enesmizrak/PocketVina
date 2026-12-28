#include <algorithm>
// Modified by the PocketVina authors.
#include <wrapcl.h>
#include <iostream>
#include <memory>
#include <vector>

//https://stackoverflow.com/questions/24326432/convenient-way-to-show-opencl-error-codes
const char* getErrorString(cl_int error)
{
    switch (error) {
        // run-time and JIT compiler errors
    case 0: return "CL_SUCCESS";
    case -1: return "CL_DEVICE_NOT_FOUND";
    case -2: return "CL_DEVICE_NOT_AVAILABLE";
    case -3: return "CL_COMPILER_NOT_AVAILABLE";
    case -4: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
    case -5: return "CL_OUT_OF_RESOURCES";
    case -6: return "CL_OUT_OF_HOST_MEMORY";
    case -7: return "CL_PROFILING_INFO_NOT_AVAILABLE";
    case -8: return "CL_MEM_COPY_OVERLAP";
    case -9: return "CL_IMAGE_FORMAT_MISMATCH";
    case -10: return "CL_IMAGE_FORMAT_NOT_SUPPORTED";
    case -11: return "CL_BUILD_PROGRAM_FAILURE";
    case -12: return "CL_MAP_FAILURE";
    case -13: return "CL_MISALIGNED_SUB_BUFFER_OFFSET";
    case -14: return "CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST";
    case -15: return "CL_COMPILE_PROGRAM_FAILURE";
    case -16: return "CL_LINKER_NOT_AVAILABLE";
    case -17: return "CL_LINK_PROGRAM_FAILURE";
    case -18: return "CL_DEVICE_PARTITION_FAILED";
    case -19: return "CL_KERNEL_ARG_INFO_NOT_AVAILABLE";

        // compile-time errors
    case -30: return "CL_INVALID_VALUE";
    case -31: return "CL_INVALID_DEVICE_TYPE";
    case -32: return "CL_INVALID_PLATFORM";
    case -33: return "CL_INVALID_DEVICE";
    case -34: return "CL_INVALID_CONTEXT";
    case -35: return "CL_INVALID_QUEUE_PROPERTIES";
    case -36: return "CL_INVALID_COMMAND_QUEUE";
    case -37: return "CL_INVALID_HOST_PTR";
    case -38: return "CL_INVALID_MEM_OBJECT";
    case -39: return "CL_INVALID_IMAGE_FORMAT_DESCRIPTOR";
    case -40: return "CL_INVALID_IMAGE_SIZE";
    case -41: return "CL_INVALID_SAMPLER";
    case -42: return "CL_INVALID_BINARY";
    case -43: return "CL_INVALID_BUILD_OPTIONS";
    case -44: return "CL_INVALID_PROGRAM";
    case -45: return "CL_INVALID_PROGRAM_EXECUTABLE";
    case -46: return "CL_INVALID_KERNEL_NAME";
    case -47: return "CL_INVALID_KERNEL_DEFINITION";
    case -48: return "CL_INVALID_KERNEL";
    case -49: return "CL_INVALID_ARG_INDEX";
    case -50: return "CL_INVALID_ARG_VALUE";
    case -51: return "CL_INVALID_ARG_SIZE";
    case -52: return "CL_INVALID_KERNEL_ARGS";
    case -53: return "CL_INVALID_WORK_DIMENSION";
    case -54: return "CL_INVALID_WORK_GROUP_SIZE";
    case -55: return "CL_INVALID_WORK_ITEM_SIZE";
    case -56: return "CL_INVALID_GLOBAL_OFFSET";
    case -57: return "CL_INVALID_EVENT_WAIT_LIST";
    case -58: return "CL_INVALID_EVENT";
    case -59: return "CL_INVALID_OPERATION";
    case -60: return "CL_INVALID_GL_OBJECT";
    case -61: return "CL_INVALID_BUFFER_SIZE";
    case -62: return "CL_INVALID_MIP_LEVEL";
    case -63: return "CL_INVALID_GLOBAL_WORK_SIZE";
    case -64: return "CL_INVALID_PROPERTY";
    case -65: return "CL_INVALID_IMAGE_DESCRIPTOR";
    case -66: return "CL_INVALID_COMPILER_OPTIONS";
    case -67: return "CL_INVALID_LINKER_OPTIONS";
    case -68: return "CL_INVALID_DEVICE_PARTITION_COUNT";

        // extension errors
    case -1000: return "CL_INVALID_GL_SHAREGROUP_REFERENCE_KHR";
    case -1001: return "CL_PLATFORM_NOT_FOUND_KHR";
    case -1002: return "CL_INVALID_D3D10_DEVICE_KHR";
    case -1003: return "CL_INVALID_D3D10_RESOURCE_KHR";
    case -1004: return "CL_D3D10_RESOURCE_ALREADY_ACQUIRED_KHR";
    case -1005: return "CL_D3D10_RESOURCE_NOT_ACQUIRED_KHR";
    default: return "Unknown OpenCL error";
    }
}

void checkErr(cl_int err, const char* operation) {
    if (err != CL_SUCCESS)
        throw opencl_host::Error(std::string(operation) + " Err" + std::to_string(err) + ":" + getErrorString(err));
}

void SetupPlatform(cl_platform_id** platforms, cl_int* gpu_platform) {
    cl_uint count = 0;
    checkErr(clGetPlatformIDs(0, nullptr, &count), "clGetPlatformIDs");
    if (!count) throw opencl_host::Error("Cannot find any platform");
    std::unique_ptr<cl_platform_id, decltype(&std::free)> ids(
        static_cast<cl_platform_id*>(std::malloc(sizeof(cl_platform_id) * count)), std::free);
    if (!ids) throw std::bad_alloc();
    checkErr(clGetPlatformIDs(count, ids.get(), nullptr), "clGetPlatformIDs");
    for (cl_uint i = 0; i < count; ++i) {
        size_t size = 0;
        auto id = ids.get()[i];
        checkErr(clGetPlatformInfo(id, CL_PLATFORM_NAME, 0, nullptr, &size), "clGetPlatformInfo");
        std::vector<char> text(size + 1);
        checkErr(clGetPlatformInfo(id, CL_PLATFORM_NAME, size, text.data(), nullptr), "clGetPlatformInfo");
        const std::string name(text.data());
#ifdef NVIDIA_PLATFORM
        if (name.find("NVIDIA") == std::string::npos) continue;
#elif defined(AMD_PLATFORM)
        if (name.find("AMD") == std::string::npos) continue;
#elif defined(INTEL_CPU_PLATFORM)
        if (name.find("Intel(R) OpenCL") == std::string::npos ||
            name.find("Intel(R) OpenCL HD Graphics") != std::string::npos) continue;
#elif defined(INTEL_GPU_PLATFORM)
        if (name.find("Intel(R) OpenCL HD Graphics") == std::string::npos) continue;
#else
        if (name.find("NVIDIA") == std::string::npos && name.find("AMD") == std::string::npos &&
            name.find("Intel(R) OpenCL") == std::string::npos) continue;
#endif
        std::printf("GPU Platform: %s", name.c_str());
#ifdef DISPLAY_ADDITION_INFO
        checkErr(clGetPlatformInfo(id, CL_PLATFORM_VERSION, 0, nullptr, &size), "clGetPlatformInfo");
        text.resize(size + 1);
        checkErr(clGetPlatformInfo(id, CL_PLATFORM_VERSION, size, text.data(), nullptr), "clGetPlatformInfo");
        std::printf("GPU Platform %u version: %s\n", i, text.data());
#endif
        *gpu_platform = static_cast<cl_int>(i);
        *platforms = ids.release();
        return;
    }
#ifdef NVIDIA_PLATFORM
    throw opencl_host::Error("Cannot find any NVIDIA platform");
#else
    throw opencl_host::Error("Cannot find a matching OpenCL platform");
#endif
}

void SetupDevice(cl_platform_id* platforms, cl_device_id** devices, cl_int gpu_platform) {
#ifdef INTEL_CPU_PLATFORM
    const auto type = CL_DEVICE_TYPE_CPU;
#else
    const auto type = CL_DEVICE_TYPE_GPU;
#endif
    cl_uint count = 0;
    auto platform = platforms[gpu_platform];
    checkErr(clGetDeviceIDs(platform, type, 0, nullptr, &count), "clGetDeviceIDs");
    if (!count) throw opencl_host::Error("CL_DEVICE_NOT_FOUND");
    std::unique_ptr<cl_device_id, decltype(&std::free)> ids(
        static_cast<cl_device_id*>(std::malloc(sizeof(cl_device_id) * count)), std::free);
    if (!ids) throw std::bad_alloc();
    checkErr(clGetDeviceIDs(platform, type, count, ids.get(), nullptr), "clGetDeviceIDs");
    for (cl_uint i = 0; i < count; ++i) {
        size_t size = 0;
        auto id = ids.get()[i];
        checkErr(clGetDeviceInfo(id, CL_DEVICE_NAME, 0, nullptr, &size), "clGetDeviceInfo");
        std::vector<char> name(size + 1);
        checkErr(clGetDeviceInfo(id, CL_DEVICE_NAME, size, name.data(), nullptr), "clGetDeviceInfo");
        std::printf("\nGPU Device: %s", name.data());
#ifdef DISPLAY_ADDITION_INFO
        cl_ulong bytes = 0;
        checkErr(clGetDeviceInfo(id, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(bytes), &bytes, nullptr));
        std::printf("\nPlatform %d global memory size:%f GB\n", gpu_platform, double(bytes) / 1000000000);
        checkErr(clGetDeviceInfo(id, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(bytes), &bytes, nullptr));
        std::printf("Platform %d local memory size:%f KB\n", gpu_platform, double(bytes) / 1000);
#endif
    }
    *devices = ids.release();
}

void SetupContext(cl_platform_id* platforms, cl_device_id* devices, cl_context* context, cl_uint num_device, cl_int gpu_platform_id) {
    cl_int err;
    cl_context_properties properties[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)platforms[gpu_platform_id], 0};
    *context = clCreateContext(properties, num_device, devices, nullptr, nullptr, &err);
    checkErr(err, "Fail to create context! clCreateContext");
}

void SetupQueue(cl_command_queue* queue, cl_context context, cl_device_id* devices, bool profile) {
    cl_int err;
    const cl_queue_properties properties[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    *queue = clCreateCommandQueueWithProperties(context, devices[0], profile ? properties : nullptr, &err);
    checkErr(err, "clCreateCommandQueueWithProperties");
}

std::string OpenCLBuildOptions(bool amd) {
    std::string option = "-Werror -cl-single-precision-constant -cl-unsafe-math-optimizations -cl-mad-enable -cl-std=";
#ifdef OPENCL_1_2
    option += std::string("CL1.2");
#elif OPENCL_2_0
    option += std::string("CL2.0");
#elif OPENCL_3_0
    option += std::string("CL3.0");
#endif
    if (amd) {
        // Preserve NaNs used to signal invalid or unwritten results.
        option = " -Werror -cl-single-precision-constant -cl-std=CL3.0 -DPV_AMD";
    }
    return option;
}

void SetupBuildProgramWithSource(cl_program program_cl, cl_device_id* devices, bool amd) {
    const auto option = OpenCLBuildOptions(amd);
    const cl_int err = clBuildProgram(program_cl, 1, devices, option.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t size = 0;
        if (clGetProgramBuildInfo(program_cl, *devices, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size) == CL_SUCCESS && size) {
            std::vector<char> log(size + 1);
            if (clGetProgramBuildInfo(program_cl, *devices, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr) == CL_SUCCESS)
                std::fprintf(stderr, "\nOpenCL compiler log:\n%s\n", log.data());
        }
        checkErr(err, "clBuildProgram");
    }
}

cl_program SetupBuildProgramWithBinary(cl_context context, cl_device_id* devices, const char* path, const std::string& prefix) {
    using opencl_host::Error;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw Error("cannot open file");
    const auto length = file.tellg();
    if (length < 0) throw Error("cannot determine file size");
    if (!length) throw Error("empty file");
    std::vector<unsigned char> data(static_cast<size_t>(length));
    if (!file.seekg(0) || !file.read(reinterpret_cast<char*>(data.data()), length))
        throw Error("incomplete read");
    if (data.size() <= prefix.size() || !std::equal(prefix.begin(), prefix.end(), reinterpret_cast<const char*>(data.data())))
        throw Error("cached kernel source or build options changed");
    const unsigned char* binary = data.data() + prefix.size();
    size_t size = data.size() - prefix.size();
    cl_int binary_status = CL_SUCCESS, err;
    auto program = clCreateProgramWithBinary(context, 1, devices, &size, &binary, &binary_status, &err);
    try {
        checkErr(err, "clCreateProgramWithBinary");
        checkErr(binary_status, "clCreateProgramWithBinary device status");
        if (!program) throw Error("clCreateProgramWithBinary returned a null program");
        checkErr(clBuildProgram(program, 1, devices, nullptr, nullptr, nullptr), "clBuildProgram");
        return program;
    } catch (...) {
        if (program) clReleaseProgram(program);
        throw;
    }
}

void SetupKernel(cl_kernel* kernels, cl_program* programs, size_t num_kernel, const char kernel_name[][50]) {
    cl_int err;
    for (int i = 0; i < num_kernel; i++) {
        kernels[i] = clCreateKernel(programs[i], kernel_name[i], &err); checkErr(err, "clCreateKernel");
    }
}

void CreateDeviceBuffer(cl_mem* mem, cl_mem_flags flag, size_t size, cl_context context) {
    cl_int err;
    *mem = clCreateBuffer(context, flag, size, NULL, &err); checkErr(err, "clCreateBuffer");
}

void SetKernelArg(cl_kernel kernel, cl_uint num, size_t size, const void *ptr) {
    cl_int err;
    err = clSetKernelArg(kernel, num, size, ptr); checkErr(err, "clSetKernelArg");
}
