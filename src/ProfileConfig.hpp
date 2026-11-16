#pragma once

#include "ProviderRouter.hpp"
#include <filesystem>
#include <functional>
#include <istream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llm_console {

struct ProfileDescriptor {
    std::string id;
    std::string base_url;
    std::string model_name;
    std::optional<std::string> api_key_env;
    std::vector<std::string> fallback;
};

struct ProfileCatalog {
    std::string primary;
    std::vector<ProfileDescriptor> profiles;
};

struct ProfileCatalogResult {
    ProfileCatalog catalog;
    std::optional<llm_core::Error> error;
    [[nodiscard]] bool ok() const noexcept { return !error.has_value(); }
};

struct ProfileChainResult {
    std::vector<llm_orchestrator::NamedProvider> chain;
    std::optional<llm_core::Error> error;
    [[nodiscard]] bool ok() const noexcept { return !error.has_value(); }
};

using EnvLookup = std::function<std::optional<std::string>(std::string_view)>;

ProfileCatalogResult load_profile_catalog(std::istream& input);
ProfileCatalogResult load_profile_catalog_file(const std::filesystem::path& path);
ProfileChainResult prepare_profile_chain(const ProfileCatalog& catalog,
                                         std::string_view selected_id,
                                         EnvLookup env_lookup = {});

} // namespace llm_console
