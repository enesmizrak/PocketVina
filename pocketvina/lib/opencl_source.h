#pragma once

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace opencl_host {

// The order of files is important!
inline const std::vector<std::string> kernel1_sources = { "code_head.cl", "kernel1.cl" };
inline const std::vector<std::string> kernel2_sources = { "code_head.cl", "mutate_conf.cl", "matrix.cl",
                                                  "rilc_direction.cl", "quasi_newton.cl", "kernel2.cl" };

inline std::string read_source(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream data;
    if (input) data << input.rdbuf();
    if (!input || !data || data.tellp() == 0)
        throw std::runtime_error("cannot read the OpenCL kernel source \"" + path +
                                 "\". Set POCKETVINA_KERNEL_SRC to the directory containing OpenCL");
    return data.str();
}

// Expand only the shared prologue. A commented include in a kernel is ordinary source text.
inline std::string source_body(const std::string& text, const std::string& first, const std::string& file) {
    const auto end = text.find('\n');
    const auto length = end && end != std::string::npos && text[end - 1] == '\r' ? end - 1 : end;
    if (end == std::string::npos || text.compare(0, length, first) != 0 || end + 1 == text.size())
        throw std::runtime_error("Unexpected OpenCL prologue in " + file + ", expected " + first);
    return text.substr(end + 1);
}

inline std::string assemble_source(const std::string& root, const std::vector<std::string>& files) {
    if (files.empty() || files.front() != "code_head.cl")
        throw std::invalid_argument("OpenCL program must start with code_head.cl");
    const auto header = root + "/OpenCL/inc/kernel2.h";
    const auto kernels = root + "/OpenCL/src/kernels/";
    auto source = source_body(read_source(header), "#pragma once", header);
    for (size_t i = 0; i < files.size(); ++i) {
        const auto path = kernels + files[i];
        const auto text = read_source(path);
        source += '\n';
        source += i ? text : source_body(text, "#include \"kernel2.h\"", path);
    }
    return source;
}

}  // namespace opencl_host
