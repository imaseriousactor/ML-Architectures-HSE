#pragma once

#include "../tensor/types.hpp"

#include <cstddef>

class dispatch_key_t {
public:
    dispatch_key_t(device_t device, backend_t backend) {
        static_assert(num_runtime_items < (sizeof(size_t) * 8),
                      "too many device/backend combinations");

        index_ =
            (static_cast<size_t>(device) - 1) * num_backends + static_cast<size_t>(backend) - 1;
        if (index_ >= num_runtime_items)
            throw std::runtime_error("invalid key");
    }

    size_t index() const { return index_; }

private:
    size_t index_{0};
};
