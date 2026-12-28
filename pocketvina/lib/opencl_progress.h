#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>

namespace opencl_host {

// Each invocation owns its console worker. Redirected output gets only the final line.
class Progress {
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopped_ = false;
    bool enabled_;
    std::thread worker_;

    void animate() {
        std::unique_lock<std::mutex> lock(mutex_);
        int offset = 0;
        while (!changed_.wait_for(lock, std::chrono::seconds(1), [this] { return stopped_; })) {
            lock.unlock();
            std::printf("\rPerform docking|%*s=======%*s|", offset, "", 30 - offset, "");
            std::fflush(stdout);
            offset = (offset + 1) % 30;
            lock.lock();
        }
    }

    void stop(bool success) noexcept {
        if (!enabled_) return;
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stopped_ = true;
            }
            changed_.notify_one();
            worker_.join();
        }
        std::fputs(success ? "\rPerform docking|================done=================|\n"
                           : "\rPerform docking|================error================|\n", stdout);
        std::fflush(stdout);
        enabled_ = false;
    }

public:
    Progress(bool enabled, bool terminal) : enabled_(enabled) {
        if (enabled && terminal) worker_ = std::thread(&Progress::animate, this);
        if (enabled) std::fputc('\n', stdout);
    }
    Progress(const Progress&) = delete;
    Progress& operator=(const Progress&) = delete;
    void finish() noexcept { stop(true); }
    ~Progress() noexcept { stop(false); }
};

}  // namespace opencl_host
