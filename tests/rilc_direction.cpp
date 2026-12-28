// Compare the actual kernel helper to an independently expanded dense inverse BFGS matrix.
#include "../pocketvina/OpenCL/inc/kernel2.h"
#include <cassert>
#include <vector>

#define PV_PRINTF(...) assert(false)
#include "../pocketvina/OpenCL/src/kernels/rilc_direction.cl"
#undef PV_PRINTF

int main() {
    for (int torsions : {0, 8, MAX_NUM_OF_LIG_TORSION - 1}) {
        const int n = 6 + torsions;
        std::vector<float> s(n), y(n);
        s[0] = 2;
        s[n - 1] = -1;
        y[0] = y[1] = y[2] = y[3] = 1;
        // Exact binary fractions allow equality checks in both precisions.
        constexpr double ys = 2, yy = 4;
        for (int col = -1; col < n; ++col) {
            change_cl direction{};
            std::vector<double> gradient(n);
            for (int i = 0; i < n; ++i) {
                gradient[i] = col < 0 ? y[i] : (i == col);
                find_change_index_write(&direction, i, -gradient[i], torsions);
            }
            rilc_direction(&direction, s.data(), y.data(), ys, yy, torsions);
            for (int i = 0; i < n; ++i) {
                double expected = 0;
                for (int j = 0; j < n; ++j) {
                    double h = s[i] * s[j] / ys;
                    for (int k = 0; k < n; ++k)
                        h += (ys / yy) * ((i == k) - s[i] * y[k] / ys) * ((j == k) - s[j] * y[k] / ys);
                    expected -= h * gradient[j];
                }
                if (col < 0) assert(expected == -s[i]); // H y = s
                assert(find_change_index_read(&direction, i, torsions) == expected);
            }
        }
    }
}
