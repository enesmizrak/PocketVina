#pragma once

#include <string>

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/opencl.h>
#endif

// Return the visible GPU inventory as JSON without creating any OpenCL contexts.
std::string opencl_device_inventory();

struct OpenCLTarget {
    cl_platform_id platform;
    cl_device_id device;
};

// Select exactly one AMD GPU by vendor, PCI address or UUID.
OpenCLTarget select_amd_gpu(const std::string& selector);
