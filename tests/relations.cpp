#include "../pocketvina/lib/compute/relations.h"
#include <cassert>

int main() {
    using namespace compute;
    const AtomRows rows = {{}, {3, 0, 3}, {1}, {}};
    Relations r(rows, {2, 1, 2}, 4, 4);
    std::vector<std::int32_t> data(10, -1);
    assert(r.bytes() == 9 * sizeof(std::int32_t));
    r.pack(data.data());
    assert((data == std::vector<std::int32_t>{5, 5, 8, 9, 9, 3, 0, 3, 1, -1}));
    auto reject = [](const AtomRows& input, size_t x, size_t n) {
        try {
            Relations bad(input, {x, 1, 1}, n, 4);
            assert(false);
        } catch (const std::invalid_argument&) {}
    };
    reject({}, 0, 1);
    reject(rows, 5, 4);
    reject(rows, SIZE_MAX, 4);
    reject(rows, 4, 3);
    reject({{0, 0, 0, 0, 0}}, 1, 1);
    reject({{0}}, 1, 0);
    const AtomRows empty(20000);
    assert(Relations(empty, {20, 20, 50}, 1, 20000).bytes() == 80004);
}
