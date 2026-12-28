#include "../pocketvina/lib/opencl_input.h"
#include <cassert>
#include <sstream>

int main() {
    using namespace opencl_host;
    std::ostringstream log;
    auto run = [&](auto work, bool strict = false) {
        return process_input(7, "L0000003.pdbqt", strict, log, work);
    };
    auto unsupported = [] { throw UnsupportedInput("Too many atoms"); };
    assert(!run(unsupported));
    assert(log.str().find("ligand[7] L0000003.pdbqt: Too many atoms") != std::string::npos);
    assert(run([] {}));
    try { run(unsupported, true); assert(false); } catch (const UnsupportedInput&) {}
    try { run([] { throw std::runtime_error("driver failure"); }); assert(false); }
    catch (const std::runtime_error& e) { assert(std::string(e.what()) == "driver failure"); }
    assert(log.str().find("Fatal error for ligand[7] L0000003.pdbqt: driver failure") != std::string::npos);
    try { run([] { throw std::bad_alloc(); }); assert(false); } catch (const std::bad_alloc&) {}
    try { run([] { throw 17; }); assert(false); } catch (int code) { assert(code == 17); }
}
