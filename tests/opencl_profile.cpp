// Simulate driver timestamps, including unavailable counters and failing commands.
#include "../pocketvina/lib/opencl_profile.h"
#include <cassert>
#include <sstream>

namespace {
int queries, releases;
bool enabled;
cl_int execution = CL_COMPLETE;
cl_int info_status = CL_SUCCESS;
cl_profiling_info unavailable = 0;
std::array<cl_ulong, 4> times{10, 11, 12, 19};
const auto event = reinterpret_cast<cl_event>(1);
}

extern "C" {
cl_command_queue clCreateCommandQueueWithProperties(cl_context, cl_device_id, const cl_queue_properties* props,
                                                    cl_int* status) {
    if (enabled)
        assert(props && props[0] == CL_QUEUE_PROPERTIES && props[1] == CL_QUEUE_PROFILING_ENABLE && props[2] == 0);
    else
        assert(!props);
    *status = CL_SUCCESS;
    return reinterpret_cast<cl_command_queue>(1);
}

cl_int clGetEventInfo(cl_event e, cl_event_info key, size_t size, void* value, size_t*) {
    assert(e == event && key == CL_EVENT_COMMAND_EXECUTION_STATUS && size == sizeof(cl_int));
    ++queries;
    *static_cast<cl_int*>(value) = execution;
    return info_status;
}

cl_int clGetEventProfilingInfo(cl_event e, cl_profiling_info key, size_t size, void* value, size_t*) {
    assert(e == event && size == sizeof(cl_ulong));
    ++queries;
    if (unavailable == key) return CL_PROFILING_INFO_NOT_AVAILABLE;
    *static_cast<cl_ulong*>(value) = times.at(key - CL_PROFILING_COMMAND_QUEUED);
    return CL_SUCCESS;
}

cl_int clReleaseEvent(cl_event e) {
    assert(e == event);
    ++releases;
    return CL_SUCCESS;
}
}

int main() {
    using namespace opencl_host;
    std::ostringstream stream;
    cl_command_queue queue{};
    cl_device_id id{};
    SetupQueue(&queue, nullptr, &id);
    Profile off(false, stream);
    off.begin("test", 42, 8, 1);
    off.host("parse", off.now());
    off.device("grid", event);
    TransferEvents disabled(off);
    for (int i = 0; i < 10; ++i) assert(!disabled.next("write"));
    disabled.report();
    off.complete(1);
    assert(stream.str().empty() && queries == 0 && releases == 0);

    enabled = true;
    SetupQueue(&queue, nullptr, &id, true);
    Profile profile(true, stream);
    profile.begin("test", 42, 8, 1);
    profile.host("parse", profile.now());
    profile.device("search", event, 0, 0, 8);
    assert(queries == 5);
    unavailable = CL_PROFILING_COMMAND_END;
    profile.device("grid", event);
    unavailable = 0;
    times[2] = 9;
    profile.device("grid", event);
    times[2] = 12;
    execution = CL_RUNNING;
    profile.device("grid", event);
    execution = -14;
    profile.device("grid", event);
    execution = CL_COMPLETE;
    info_status = CL_INVALID_EVENT;
    profile.device("grid", event);
    info_status = CL_SUCCESS;
    assert(queries == 18);
    profile.complete(1);
    try {
        profile.complete(1);
        assert(false);
    } catch (const Error&) {}

    std::istringstream input(stream.str());
    const std::string prefix = "PocketVina profile JSON: ";
    size_t i = 0;
    const char* statuses[] = {"ok", "unavailable", "invalid", "unavailable", "command_failed", "unavailable"};
    for (std::string line; std::getline(input, line);) {
        if (line.empty()) continue;
        assert(line.find(prefix) == 0);
        const auto row = nlohmann::json::parse(line.substr(prefix.size()));
        assert(row.at("sequence") == i && row.at("schema_version") == 1);
        if (i == 0) assert(row.at("type") == "header");
        else if (i == 1) assert(row.at("clock") == "host_steady" && row.at("duration") >= 0);
        else if (i == 8) assert(row.at("type") == "completion" && row.at("row_count") == i);
        else {
            assert(row.at("status") == statuses[i - 2]);
            if (i == 2) assert(row.at("duration") == 7 && row.at("lanes") == 8);
            else assert(row.at("duration").is_null());
        }
        ++i;
    }
    assert(i == 9);

    std::ostringstream partial;
    Profile live(true, partial);
    live.begin("test", 1, 1000, 1);
    {
        TransferEvents group(live);
        for (int j = 0; j < 9; ++j) *group.next("write") = event;
        try {
            group.next("overflow");
            assert(false);
        } catch (const Error&) {}
        group.report();
        assert(releases == 9);
        *group.next("read") = event;
        *group.next("read") = event;
        // An exception before report() leaves both event references for the destructor.
    }
    assert(releases == 11 && partial.str().find("completion") == std::string::npos);
}
