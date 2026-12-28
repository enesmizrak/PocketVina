#pragma once

#include <cstddef>
#include "opencl_input.h"
#include "kernel2.h"

namespace opencl_host {

// mutate_conf_cl uses 0 for translation, 1 for rotation and 2+i for torsion i.
// random_int includes both endpoints.
inline int last_mutation_index(std::size_t torsions) {
    if (torsions >= MAX_NUM_OF_LIG_TORSION) throw UnsupportedInput("Too many torsions");
    return static_cast<int>(torsions) + 1;
}

}  // namespace opencl_host
