#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include "json.hpp"
#include "opencl_resources.h"

namespace opencl_host {

// Each native invocation writes its own diagnostics. Keep no history of completed commands.
class Profile {
    using Clock = std::chrono::steady_clock;
    using Json = nlohmann::json;
    bool enabled_;
    std::ostream& out_;
    std::uint64_t rows_ = 0;
    bool complete_ = false;
    Clock::time_point started_;

    void emit(Json row) {
        if (complete_) throw Error("Profile already completed");
        row["schema_version"] = 1;
        row["sequence"] = rows_++;
        // Keep records separate even when stdout and stderr share a log without a trailing newline.
        out_ << "\nPocketVina profile JSON: " << row.dump(-1, ' ', false, Json::error_handler_t::replace) << '\n';
        if (!out_) throw Error("Cannot write OpenCL profile");
    }

public:
    explicit Profile(bool enabled, std::ostream& out = std::cerr) : enabled_(enabled), out_(out) {}
    bool enabled() const { return enabled_; }
    Clock::time_point now() const { return enabled_ ? Clock::now() : Clock::time_point{}; }

    void begin(const std::string& engine, int seed, int lanes, size_t inputs) {
        if (!enabled_) return;
        emit({{"type", "header"}, {"engine", engine}, {"seed", seed}, {"lanes", lanes}, {"inputs", inputs}});
        started_ = Clock::now();
    }

    void device_info(cl_device_id id, bool cached) {
        if (!enabled_) return;
        auto text = [id](cl_device_info field) -> Json {
            size_t n = 0;
            if (clGetDeviceInfo(id, field, 0, nullptr, &n) != CL_SUCCESS || !n) return nullptr;
            std::string value(n, '\0');
            if (clGetDeviceInfo(id, field, n, value.data(), nullptr) != CL_SUCCESS) return nullptr;
            if (value.back() == '\0') value.pop_back();
            return value;
        };
        emit({{"type", "device"}, {"name", text(CL_DEVICE_NAME)}, {"vendor", text(CL_DEVICE_VENDOR)},
              {"driver", text(CL_DRIVER_VERSION)}, {"programs", cached ? "binary" : "source"}});
    }

    void host(const char* phase, Clock::time_point start, int ligand = -1) {
        if (!enabled_) return;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        emit({{"type", "phase"}, {"phase", phase}, {"ligand", ligand}, {"clock", "host_steady"},
              {"status", "ok"}, {"units", "ns"}, {"duration", ns}});
    }

    void device(const char* phase, cl_event event, int ligand = -1, size_t offset = 0, size_t lanes = 0) {
        if (!enabled_) return;
        Json row = {{"type", "phase"}, {"phase", phase}, {"ligand", ligand}, {"clock", "opencl_device"},
                    {"units", "ns"}, {"status", "unavailable"}, {"duration", nullptr}, {"timestamps", nullptr}};
        if (lanes) {
            row["offset"] = offset;
            row["lanes"] = lanes;
        }
        cl_int execution = 0;
        cl_int err = event ? clGetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(execution),
                                            &execution, nullptr) : CL_INVALID_EVENT;
        if (err == CL_SUCCESS && execution < 0) {
            row["status"] = "command_failed";
            err = execution;
        } else if (err == CL_SUCCESS && execution == CL_COMPLETE) {
            const cl_profiling_info keys[] = {CL_PROFILING_COMMAND_QUEUED, CL_PROFILING_COMMAND_SUBMIT,
                                              CL_PROFILING_COMMAND_START, CL_PROFILING_COMMAND_END};
            std::array<cl_ulong, 4> times{};
            for (size_t i = 0; i < times.size(); ++i) {
                err = clGetEventProfilingInfo(event, keys[i], sizeof(times[i]), &times[i], nullptr);
                if (err != CL_SUCCESS) break;
            }
            if (err == CL_SUCCESS) {
                row["timestamps"] = times;
                if (std::is_sorted(times.begin(), times.end())) {
                    row["status"] = "ok";
                    row["duration"] = times[3] - times[2];
                } else {
                    row["status"] = "invalid";
                }
            }
        }
        row["opencl_error"] = err;
        emit(std::move(row));
    }

    // Only the normal return path can mark a stream complete.
    void complete(size_t parsed) {
        if (!enabled_) return;
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started_).count();
        emit({{"type", "completion"}, {"status", "complete"}, {"row_count", rows_},
              {"parsed", parsed}, {"elapsed_ns", elapsed}});
        complete_ = true;
    }
};

// The largest group between existing queue synchronizations is the grid fill and eight writes.
// Event owns each reference, including on an enqueue, wait or logging failure.
class TransferEvents {
    Profile& profile_;
    int ligand_;
    std::array<Event, 9> events_;
    std::array<const char*, 9> names_;
    size_t count_ = 0;
public:
    explicit TransferEvents(Profile& profile, int ligand = -1) : profile_(profile), ligand_(ligand) {}

    cl_event* next(const char* name) {
        if (!profile_.enabled()) return nullptr;
        if (count_ == events_.size()) throw Error("Too many transfers between waits");
        names_[count_] = name;
        return events_[count_++].out();
    }

    void report() {
        for (size_t i = 0; i < count_; ++i) {
            profile_.device(names_[i], events_[i].get(), ligand_);
            events_[i].close();
        }
        count_ = 0;
    }
};

}  // namespace opencl_host
