// Simulate partial submissions and driver failures without requiring a GPU.
#include "../pocketvina/lib/opencl_resources.h"

#include <cassert>
#include <cstring>
#include <cstdint>
#include <set>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace {
int created, drains, released, event_releases;
size_t writes, fills, fill_bytes;
bool pending_fill, fail_fill;
cl_mem last_output;
size_t last_size;
cl_int binary_status, create_status, build_status;
int program_releases;
auto program = reinterpret_cast<cl_program>(3);
bool fail_buffer, fail_read, fail_release, fail_event;
int failed_finishes;
std::set<cl_mem> live;
unsigned char* pending;
auto queue = reinterpret_cast<cl_command_queue>(1);
auto event = reinterpret_cast<cl_event>(2);

template<class Operation>
void expect_error(Operation op, const char* text) {
    try {
        op();
    } catch (const opencl_host::Error& e) {
        assert(std::strstr(e.what(), text));
        return;
    }
    assert(false);
}
}  // namespace

extern "C" {
cl_program clCreateProgramWithBinary(cl_context, cl_uint count, const cl_device_id*, const size_t* lengths,
                                    const unsigned char** data, cl_int* status, cl_int* err) {
    assert(count == 1 && *lengths == 3 && !std::memcmp(data[0], "abc", 3));
    *status = binary_status;
    *err = create_status;
    return create_status == CL_SUCCESS ? program : nullptr;
}
cl_int clBuildProgram(cl_program p, cl_uint, const cl_device_id*, const char*, void (*)(cl_program, void*), void*) {
    assert(p == program);
    return build_status;
}
cl_int clReleaseProgram(cl_program p) {
    assert(p == program);
    ++program_releases;
    return CL_SUCCESS;
}
cl_mem clCreateBuffer(cl_context, cl_mem_flags flags, size_t size, void*, cl_int* err) {
    if (fail_buffer) {
        *err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
        return nullptr;
    }
    *err = CL_SUCCESS;
    auto mem = reinterpret_cast<cl_mem>(static_cast<uintptr_t>(++created));
    assert(live.insert(mem).second);
    if (flags == CL_MEM_WRITE_ONLY) {
        last_output = mem;
        last_size = size;
    }
    return mem;
}
cl_int clEnqueueFillBuffer(cl_command_queue q, cl_mem mem, const void* pattern, size_t width, size_t offset,
                           size_t bytes, cl_uint count, const cl_event* wait, cl_event* done) {
    assert(q == queue && live.count(mem) && mem == last_output);
    assert(width == sizeof(cl_uint) && *static_cast<const cl_uint*>(pattern) == 0xffffffffu);
    assert(offset == 0 && bytes == last_size && bytes % width == 0);
    assert(!count && !wait && !done);
    if (fail_fill) return CL_OUT_OF_RESOURCES;
    pending_fill = true;
    ++fills;
    fill_bytes += bytes;
    return CL_SUCCESS;
}
cl_int clEnqueueWriteBuffer(cl_command_queue q, cl_mem mem, cl_bool blocking, size_t, size_t,
                            const void* src, cl_uint, const cl_event*, cl_event*) {
    assert(q == queue && !blocking && live.count(mem));
    ++writes;
    pending = static_cast<unsigned char*>(const_cast<void*>(src));
    return CL_SUCCESS;
}
cl_int clEnqueueReadBuffer(cl_command_queue q, cl_mem mem, cl_bool blocking, size_t, size_t,
                           void* dst, cl_uint, const cl_event*, cl_event*) {
    assert(q == queue && !blocking && live.count(mem));
    if (fail_read) return CL_OUT_OF_RESOURCES;
    pending = static_cast<unsigned char*>(dst);
    return CL_SUCCESS;
}
cl_int clFinish(cl_command_queue q) {
    assert(q == queue && (pending || pending_fill));
    if (pending) assert(*pending == 42);
    ++drains;
    if (failed_finishes > 0) {
        --failed_finishes;
        return CL_OUT_OF_HOST_MEMORY;
    }
    pending_fill = false;
    pending = nullptr;
    return CL_SUCCESS;
}
cl_int clReleaseMemObject(cl_mem mem) {
    assert(!pending && !pending_fill && live.erase(mem) == 1);
    ++released;
    return fail_release ? CL_INVALID_MEM_OBJECT : CL_SUCCESS;
}
cl_int clReleaseEvent(cl_event e) {
    assert(e == event);
    ++event_releases;
    return fail_event ? CL_INVALID_EVENT : CL_SUCCESS;
}
}  // extern "C"

int main() {
    using namespace opencl_host;
    char path[] = "opencl-cache-test-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    auto load = [&] { return SetupBuildProgramWithBinary(nullptr, nullptr, path); };
    expect_error(load, "empty file");
    assert(write(fd, "abc", 3) == 3);
    assert(close(fd) == 0);
    create_status = CL_INVALID_BINARY;
    expect_error(load, "clCreateProgramWithBinary Err-42:CL_INVALID_BINARY");
    assert(program_releases == 0);
    create_status = CL_SUCCESS;
    binary_status = CL_INVALID_BINARY;
    expect_error(load, "device status Err-42:CL_INVALID_BINARY");
    assert(program_releases == 1);
    binary_status = CL_SUCCESS;
    build_status = CL_BUILD_PROGRAM_FAILURE;
    expect_error(load, "clBuildProgram Err-11:CL_BUILD_PROGRAM_FAILURE");
    assert(program_releases == 2);
    build_status = CL_SUCCESS;
    assert(load() == program && program_releases == 2);
    clReleaseProgram(program);
    assert(unlink(path) == 0);
    expect_error(load, "cannot open file");

    auto submit = [](Buffers& b) {
        auto ptr = static_cast<unsigned char*>(b.allocate(8));
        *ptr = 42;
        auto mem = b.buffer(nullptr, CL_MEM_READ_WRITE, 8);
        b.write(mem, 8, ptr);
        return mem;
    };
    {
        Buffers b(queue);
        submit(b);
        b.finish();
        b.close();
        b.close();
    }
    assert(drains == 1 && live.empty());

    fail_buffer = true;
    expect_error([&] { Buffers b(queue); submit(b); }, "Err-4:CL_MEM_OBJECT_ALLOCATION_FAILURE");
    fail_buffer = false;
    assert(drains == 1 && live.empty());

    expect_error([&] {
        Buffers b(queue);
        submit(b);
        fail_buffer = true;
        b.buffer(nullptr, CL_MEM_READ_ONLY, 1);
    }, "clCreateBuffer");
    fail_buffer = false;
    assert(drains == 2 && live.empty());

    expect_error([&] {
        Buffers b(queue);
        auto mem = submit(b);
        b.finish();
        auto ptr = static_cast<unsigned char*>(b.allocate(8));
        *ptr = 42;
        b.read(mem, 8, ptr);
        fail_read = true;
        b.read(mem, 8, ptr);
    }, "clEnqueueReadBuffer Err-5:CL_OUT_OF_RESOURCES");
    fail_read = false;
    assert(drains == 4 && live.empty());

    failed_finishes = 1;
    expect_error([&] { Buffers b(queue); submit(b); b.finish(); }, "clFinish");
    assert(drains == 6 && live.empty());

    fail_release = true;
    expect_error([&] {
        Buffers b(queue);
        submit(b);
        b.buffer(nullptr, CL_MEM_READ_ONLY, 1);
        b.close();
    }, "clReleaseMemObject");
    fail_release = false;
    assert(live.empty() && created == released);

    const int before = drains;
    const auto uploads = writes;
    {
        Buffers b(queue);
        b.output_buffer(nullptr, 8000 * sizeof(ligand_atom_coords_cl));
        b.output_buffer(nullptr, 8000 * sizeof(output_type_cl));
        assert(fills == 2 && writes == uploads);
        assert(fill_bytes == 8000 * (sizeof(ligand_atom_coords_cl) + sizeof(output_type_cl)));
        b.finish();
        b.close();
    }
    assert(drains == before + 1 && live.empty());

    expect_error([] {
        Buffers b(queue);
        b.output_buffer(nullptr, sizeof(output_type_cl));
        fail_fill = true;
        b.output_buffer(nullptr, sizeof(ligand_atom_coords_cl));
    }, "clEnqueueFillBuffer Err-5:CL_OUT_OF_RESOURCES");
    fail_fill = false;
    assert(drains == before + 2 && !pending_fill && live.empty() && created == released);

    output_type_cl result{};
    ligand_atom_coords_cl coords{};
    std::memset(&result, 0xff, sizeof(result));
    expect_error([&] { validate_output(result, coords, 0, 16384); }, "at lane 16384");
    result = {};
    std::memset(&coords, 0xff, sizeof(coords));
    expect_error([&] { validate_output(result, coords, 0, 17); }, "at lane 17");

    fail_event = true;
    expect_error([] { Event e; *e.out() = event; e.close(); }, "clReleaseEvent");
    fail_event = false;
    assert(event_releases == 1);
    try {
        Event e;
        *e.out() = event;
        throw std::bad_alloc();
    } catch (const std::bad_alloc&) {}
    assert(event_releases == 2);

    // Repeated drain failure must stop the process before any transfer storage is released.
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        failed_finishes = 2;
        expect_error([&] { Buffers b(queue); submit(b); b.finish(); }, "clFinish");
        std::_Exit(99);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
}
