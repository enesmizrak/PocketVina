// Simulated Linux procfs, memory controller mounts and a local engine lock.
#include "../pocketvina/lib/amd_memory.h"

#include <cassert>
#include <cstdlib>
#include <experimental/filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace fs = std::experimental::filesystem;

template<class Test>
void rejects(Test test) {
    try {
        test();
        assert(false);
    } catch (const std::runtime_error&) {}
}

void write(const fs::path& path, const std::string& value) {
    fs::create_directories(path.parent_path());
    std::ofstream file(path.string());
    file << value << '\n';
    assert(file.good());
}

int main() {
    using namespace amd_opencl;
    require_memory(host_reserve + 100, 100);
    rejects([] { require_memory(host_reserve + 99, 100); });
    rejects([] { require_memory(host_reserve - 1, 0); });
    rejects([] { require_memory(host_reserve, std::numeric_limits<uint64_t>::max()); });

    std::string pattern = (fs::temp_directory_path() / "amd-test-XXXXXX").string();
    assert(mkdtemp(pattern.data()));
    const fs::path root(pattern);
    const auto proc = root / "proc";
    const auto group = root / "memory groups";
    const auto mount = proc / "self/mountinfo";
    const auto membership = proc / "self/cgroup";
    const auto available = [&] { return available_memory(proc.string()); };
    write(proc / "meminfo", "MemAvailable: 8192 kB");
    write(membership, "0::/parent/job");
    write(mount, "1 0 0:1 /parent " + pattern + "/narrow rw - cgroup2 none rw\n"
                 "2 0 0:1 / " + pattern + "/memory\\040groups rw - cgroup2 none rw");
    write(group / "cgroup.controllers", "cpu memory io");
    write(group / "parent/job/memory.max", "max");
    write(group / "parent/memory.max", "10000");
    write(group / "parent/memory.current", "1000");
    assert(available() == 9000);
    write(group / "parent/job/memory.max", "5000");
    write(group / "parent/job/memory.current", "5001");
    assert(available() == 0);
    write(group / "parent/job/memory.current", "1");
    assert(available() == 4999);
    write(group / "parent/job/memory.current", "-1");
    rejects(available);
    write(group / "parent/job/memory.max", "max");
    write(group / "parent/memory.max", "max");
    assert(available() == 8192 * 1024);
    write(group / "memory.max", "750");
    write(group / "memory.current", "200");
    assert(available() == 550);
    write(membership, "0::/../job");
    rejects(available);
    write(membership, "0::/\n3:cpu,memory:/tenant/work");
    rejects(available);
    write(mount, "3 0 0:2 /tenant " + pattern + "/legacy rw - cgroup none rw,memory");
    const auto legacy = root / "legacy";
    write(legacy / "memory.limit_in_bytes", "20000");
    write(legacy / "memory.usage_in_bytes", "1000");
    write(legacy / "work/memory.limit_in_bytes", "30000");
    rejects(available);
    write(legacy / "work/memory.usage_in_bytes", "200");
    assert(available() == 19000);
    write(proc / "meminfo", "MemAvailable: 10 MB");
    rejects(available);

    assert(setenv("XDG_CACHE_HOME", pattern.c_str(), 1) == 0);
    {
        Reservation first;
        rejects([] { Reservation busy; });
    }
    { Reservation again; }
    fs::remove_all(root);
}
