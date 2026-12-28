#include "../pocketvina/lib/opencl_source.h"
#include <cassert>

int main(int argc, char** argv) {
    using namespace opencl_host;
    assert(source_body("#pragma once\r\nvalue", "#pragma once", "test") == "value");
    for (auto bad : {"", "#pragma once", "#pragma once\n", "#pragma twice\nvalue"}) {
        try {
            source_body(bad, "#pragma once", "test");
            assert(false);
        } catch (const std::runtime_error&) {}
    }
    try {
        assemble_source("missing", {"code_head.cl"});
        assert(false);
    } catch (const std::runtime_error& e) {
        assert(std::string(e.what()).find("kernel2.h") != std::string::npos);
    }
    for (const auto* files : {&kernel1_sources, &kernel2_sources}) {
        const auto source = assemble_source("pocketvina", *files);
        if (argc == 2) {
            std::ofstream out(std::string(argv[1]) + "/" + files->back());
            out << source;
            out.close();
            assert(out);
        }
        assert(source.find("#pragma once") == std::string::npos);
        assert(source.find("#include") == std::string::npos);
        assert(source.find("#define GRIDS_SIZE ") != std::string::npos);
        assert(source.find("#define PV_PRINTF") != std::string::npos);
        assert(source.find("__kernel") != std::string::npos);
    }
}
