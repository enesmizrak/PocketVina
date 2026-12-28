#pragma once

#include "commonMacros.h"
#include "compute/grid_layout.h"

namespace opencl_host {

struct GridLaunch : compute::GridLayout {
    static constexpr Shape local{4, 4, 4};
    Shape global;

    explicit GridLaunch(Shape intervals) : GridLayout(intervals), global(padded(local)) {}
    size_t bytes() const { return GridLayout::bytes(GRIDS_SIZE); }

    static void check_limits(size_t device_group, size_t kernel_group, const size_t (&axes)[3]) {
        constexpr size_t group = local[0] * local[1] * local[2];
        if (device_group < group || kernel_group < group ||
            axes[0] < local[0] || axes[1] < local[1] || axes[2] < local[2])
            throw std::runtime_error("OpenCL device cannot run the required 4x4x4 grid work group");
    }
};

static_assert(sizeof(grid_cl) == 76 && sizeof(grids_cl) == 1300);

}  // namespace opencl_host
