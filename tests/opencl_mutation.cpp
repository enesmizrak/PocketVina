// Exercise every host-selectable index against the device implementation without a driver.
#include <cassert>
#include <cmath>
#include <cstdio>
#include "../pocketvina/lib/opencl_mutation.h"

namespace {
float pown(float x, int n) { return std::pow(x, n); }
#define PV_PRINTF std::printf
#define __global
#include "../pocketvina/OpenCL/src/kernels/mutate_conf.cl"
#undef __global
#undef PV_PRINTF

void check(int torsions) {
    atom_cl atom{};
    atom.types[0] = EL_TYPE_H + 1;
    m_coords_cl coords{};
    coords.coords[0][0] = 1;
    float origin[3]{};
    float direction[][3] = {{1, 0, 0}};
    float angle = 0.5f;
    const int last = opencl_host::last_mutation_index(torsions);
    assert(last + 1 == 2 + torsions);
    for (int index = 0; index <= last; ++index) {
        output_type_cl result{};
        result.orientation[0] = 1;
        int choice = index;
        mutate_conf_cl(0, &result, &choice, direction, &angle, 0, 1, &atom, &coords, origin,
                       1e-6f, 1, torsions);
        assert(result.position[0] == (index == 0 ? 1 : 0));
        assert(result.position[1] == 0 && result.position[2] == 0);
        if (index == 1) {
            assert(result.orientation[0] < 1 && result.orientation[1] > 0);
        } else {
            assert(result.orientation[0] == 1 && result.orientation[1] == 0);
        }
        assert(result.orientation[2] == 0 && result.orientation[3] == 0);
        for (int i = 0; i < MAX_NUM_OF_LIG_TORSION; ++i)
            assert(result.lig_torsion[i] == (index == 2 + i ? angle : 0));
        for (float value : result.flex_torsion) assert(value == 0);
    }
}
}  // namespace

int main() {
    for (int n = 0; n < MAX_NUM_OF_LIG_TORSION; ++n) check(n);
    try {
        opencl_host::last_mutation_index(MAX_NUM_OF_LIG_TORSION);
        assert(false);
    } catch (const std::runtime_error&) {}
}
