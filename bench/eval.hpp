#ifndef GL_BENCH_EVAL_HPP
#define GL_BENCH_EVAL_HPP

#include "gl/api/gl_api.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using GLClock = std::chrono::steady_clock;

inline double gl_ms_since(GLClock::time_point start) {
    return std::chrono::duration<double, std::milli>(GLClock::now() - start).count();
}

// Stage timing: lap() synchronizes and returns the ms and the GPU peak (GB, sampled every 5 ms) since the last
// resume(); the time from a lap to the next resume() (the accuracy checks) is left out of total_ms().
class GLStageMeter {
    std::mutex mutex;
    bool active = true;
    double high = 0;
    GLClock::time_point start = GLClock::now(), last = start, paused = start;
    static double used_gb() {
        size_t free = 0, total = 0;
        return cudaMemGetInfo(&free, &total) == cudaSuccess ? static_cast<double>(total - free) / 1e9 : NAN;
    }

public:
    double peak = 0, checks_ms = 0;

    explicit GLStageMeter(GLContext& ctx) {
        gl_synchronize(ctx);
        resume();
        start = last, checks_ms = 0;
    }
    std::pair<double, double> lap(GLContext& ctx) {
        gl_synchronize(ctx);
        const double ms = gl_ms_since(last);
        std::lock_guard lock(mutex);
        high = std::max(used_gb(), high);
        active = false;
        peak = std::max(peak, high);
        paused = GLClock::now();
        return {ms, high};
    }
    void resume() {
        {
            std::lock_guard lock(mutex);
            high = used_gb();
            active = true;
        }
        checks_ms += gl_ms_since(paused);
        last = GLClock::now();
    }
    double total_ms() const { return gl_ms_since(start) - checks_ms; }

private:
    std::jthread worker{[this](std::stop_token stop) {
        while (!stop.stop_requested()) {
            {
                std::lock_guard lock(mutex);
                if (active) high = std::max(used_gb(), high);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }};
};

inline void gl_report(const std::string& stage, const std::vector<double>& got, const std::vector<double>& expected,
                      double ms, double memory) {
    double worst = 0.0, sum = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = std::abs(got[i] - expected[i]);
        worst = std::isfinite(e) ? std::max(worst, e) : INFINITY;
        sum += e;
    }
    std::printf("%-22s %12.1f %10.2f %10.2f %14.2f\n", stage.c_str(), ms, -std::log2(worst),
                -std::log2(sum / static_cast<double>(got.size())), memory);
    std::fflush(stdout);
}

#endif  // GL_BENCH_EVAL_HPP
