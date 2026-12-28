#pragma once
#include "commonMacros.h"
#include <stdexcept>

namespace opencl_host {
class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
}

const char* getErrorString(cl_int error);
void checkErr(cl_int err, const char* operation = "OpenCL");
void SetupPlatform(cl_platform_id** platforms, cl_int* gpu_platform_id);
void SetupDevice(cl_platform_id* platforms, cl_device_id** devices, cl_int gpu_platform_id);
void SetupContext(cl_platform_id* platforms, cl_device_id* devices, cl_context* context, cl_uint num_device, cl_int gpu_platform_id);
void SetupQueue(cl_command_queue* queue, cl_context context, cl_device_id* devices, bool profile = false);
std::string OpenCLBuildOptions(bool amd);
void SetupBuildProgramWithSource(cl_program program_cl, cl_device_id* devices, bool amd = false);
cl_program SetupBuildProgramWithBinary(cl_context context, cl_device_id* devices, const char* binary_file_name, const std::string& prefix = {});
void SetupKernel(cl_kernel* kernels, cl_program* programs, size_t num_kernel, const char kernel_name[][50]);
void CreateDeviceBuffer(cl_mem* mem, cl_mem_flags flag, size_t size, cl_context context);
void SetKernelArg(cl_kernel kernel, cl_uint num, size_t size, const void* ptr);
