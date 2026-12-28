// These calculations must compile without any accelerator SDK.
#include "../pocketvina/lib/compute/grid_layout.h"
#include "../pocketvina/lib/compute/memory_plan.h"
#include <cassert>
#include <limits>

template<class F> void reject(F fn) {
    try { fn(); assert(false); } catch (const std::exception&) {}
}

int main() {
    using namespace compute;
    const GridLayout grid({128, 54, 199});
    assert((grid.padded({4, 4, 4}) == GridLayout::Shape{132, 56, 200}));
    assert((grid.padded({16, 8, 1}) == GridLayout::Shape{144, 56, 200}));
    assert(grid.bytes(17) == 129ULL * 55 * 200 * 8 * 17 * sizeof(float));
    reject([&] { grid.padded({4, 0, 4}); });
    reject([&] { grid.bytes(SIZE_MAX); });
    reject([&] { grid.bytes(0); });
    reject([] { sum({UINT64_MAX, 1}); });
    DeviceLimits d{UINT64_MAX, UINT64_MAX, 32, false};
    reject([&] { d.check(1ULL << 32); });
    d.address_bits = 64;
    d.check(1ULL << 32);
    d.allocation = 100;
    d.global = 200;
    auto plan = [&] { return memory_plan(d, 100, 8, 2, 20, {20, 50}, {10, 5}); };
    assert(plan().grid_device == 200 && plan().search_device == 145);
    assert(plan().host_peak == 100 && plan().per_ligand == 15);
    d.shared_memory = true;
    assert(plan().host_peak == 300 && plan().per_ligand == 30);
    --d.global;
    reject(plan);
    ++d.global;
    --d.allocation;
    reject(plan);
}
