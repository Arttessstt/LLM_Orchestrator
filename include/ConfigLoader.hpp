#pragma once
#include "Types.hpp"
#include <filesystem>

namespace llm_core {
struct ConfigLoadResult {
    ClientConfig config;
    std::optional<Error> error;
    [[nodiscard]] bool ok() const noexcept { return !error.has_value(); }
};
ConfigLoadResult load_config_file(const std::filesystem::path& path);
} // namespace llm_core
