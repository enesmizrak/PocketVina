#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace compute {

struct GridLayout {
    using Shape = std::array<std::size_t, 3>;
    static constexpr std::size_t max_points = 200;
    static constexpr std::size_t max_relations = 20000;
    Shape points{};

    static bool valid_intervals(double n) { return n >= 1 && n < max_points; }

    explicit GridLayout(Shape intervals) {
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (!valid_intervals(intervals[i])) throw std::invalid_argument("Invalid grid dimensions");
            points[i] = intervals[i] + 1;
        }
    }

    void check_shape(Shape actual) const {
        if (actual != points) throw std::invalid_argument("Inconsistent grid dimensions");
    }

    // Eight corners per point. Offsets count float elements, independently of the device byte width.
    std::size_t stride() const { return 8 * points[0] * points[1] * points[2]; }
    std::size_t bytes(std::size_t types) const {
        if (!types || types > UINT32_MAX / stride() || types > SIZE_MAX / sizeof(float) / stride())
            throw std::overflow_error("Grid payload exceeds the addressable range");
        return stride() * types * sizeof(float);
    }

    Shape padded(Shape group) const {
        Shape result{};
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (!group[i]) throw std::invalid_argument("Invalid work group dimension");
            result[i] = (1 + (points[i] - 1) / group[i]) * group[i];
        }
        return result;
    }
};

}  // namespace compute
