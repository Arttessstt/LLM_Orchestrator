#pragma once
#include "Types.hpp"
#include <filesystem>
#include <istream>

namespace llm_console {
struct AppConfig {
    llm_core::ClientConfig client;
    llm_core::GenerationConfig generation;
};
struct ConfigLoadResult {
    AppConfig config;
    std::optional<llm_core::Error> error;
    [[nodiscard]] bool ok() const noexcept { return !error.has_value(); }
};
ConfigLoadResult load_config(std::istream& input);
ConfigLoadResult load_config_file(const std::filesystem::path& path);
} // namespace llm_console
