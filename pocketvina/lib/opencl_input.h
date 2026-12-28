#pragma once

#include <cstddef>
#include <ostream>
#include <stdexcept>
#include <string>

namespace opencl_host {

// Only an explicit input rejection can be isolated from the rest of a batch.
struct UnsupportedInput : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template<class Work>
bool process_input(std::size_t index, const std::string& path, bool strict, std::ostream& log, Work work) {
    try {
        work();
        return true;
    } catch (const UnsupportedInput& e) {
        log << "\nUnsupported ligand[" << index << "] " << path << ": " << e.what() << std::endl;
        if (strict) throw;
        return false;
    } catch (const std::exception& e) {
        log << "\nFatal error for ligand[" << index << "] " << path << ": " << e.what() << std::endl;
        throw;
    } catch (...) {
        log << "\nFatal error for ligand[" << index << "] " << path << std::endl;
        throw;
    }
}

}  // namespace opencl_host
