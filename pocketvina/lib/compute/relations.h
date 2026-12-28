#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace compute {

using AtomRows = std::vector<std::vector<std::size_t>>;

// A single index buffer starts with R+1 absolute offsets into the remaining words.
class Relations {
    const AtomRows& rows_;
    std::size_t words_;

public:
    Relations(const AtomRows& rows, std::array<std::size_t, 3> shape, std::size_t atoms,
              std::size_t limit) : rows_(rows), words_(rows.size() + 1) {
        if (!atoms || atoms > INT32_MAX || rows.empty() || rows.size() > limit || rows.size() >= INT32_MAX)
            throw std::invalid_argument("Invalid atom or relation count");
        std::size_t count = 1;
        for (auto extent : shape) {
            if (!extent || extent > rows.size() / count)
                throw std::invalid_argument("Invalid relation dimensions");
            count *= extent;
        }
        if (count != rows.size()) throw std::invalid_argument("Relation row count differs from dimensions");
        for (const auto& row : rows) {
            if (row.size() > limit || row.size() > INT32_MAX - words_)
                throw std::invalid_argument("Too many relation indices");
            words_ += row.size();
            for (auto atom : row)
                if (atom >= atoms) throw std::invalid_argument("Invalid atom index in relation table");
        }
        if (words_ > SIZE_MAX / sizeof(std::int32_t)) throw std::overflow_error("Relation table too large");
    }

    std::size_t bytes() const { return words_ * sizeof(std::int32_t); }

    // The source is borrowed and stays immutable until the upload has been prepared.
    void pack(std::int32_t* dst) const {
        std::size_t next = rows_.size() + 1;
        dst[0] = static_cast<std::int32_t>(next);
        for (std::size_t i = 0; i < rows_.size(); ++i) {
            for (auto atom : rows_[i]) dst[next++] = static_cast<std::int32_t>(atom);
            dst[i + 1] = static_cast<std::int32_t>(next);
        }
    }
};

}  // namespace compute
