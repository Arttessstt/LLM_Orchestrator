#include "ProfileConfig.hpp"

#include "CloudProvider.hpp"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <utility>

namespace llm_console {
namespace {
using json = nlohmann::json;

llm_core::Error invalid(std::string message) {
    return {llm_core::ErrorCode::InvalidConfiguration, std::move(message), std::nullopt};
}

ProfileCatalogResult failure(std::string message) {
    ProfileCatalogResult result;
    result.error = invalid(std::move(message));
    return result;
}

ProfileChainResult chain_failure(std::string message) {
    ProfileChainResult result;
    result.error = invalid(std::move(message));
    return result;
}

bool valid_id(std::string_view id) {
    return !id.empty() && std::all_of(id.begin(), id.end(), [](unsigned char ch) {
        return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
               (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
    });
}

bool has_control(std::string_view value) {
    return std::any_of(value.begin(), value.end(), [](unsigned char ch) {
        return ch < 0x20;
    });
}

bool is_loopback_ipv4(std::string_view host) {
    unsigned parts[4]{};
    std::size_t start = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const auto dot = host.find('.', start);
        if ((i < 3 && dot == std::string_view::npos) || (i == 3 && dot != std::string_view::npos)) return false;
        const auto end = dot == std::string_view::npos ? host.size() : dot;
        const auto part = host.substr(start, end - start);
        if (part.empty() || (part.size() > 1 && part.front() == '0')) return false;
        unsigned value = 0;
        for (const unsigned char ch : part) {
            if (ch < '0' || ch > '9') return false;
            value = value * 10 + static_cast<unsigned>(ch - '0');
            if (value > 255) return false;
        }
        parts[i] = value;
        start = end + 1;
    }
    return parts[0] == 127;
}

bool allows_http(const std::string& url) {
    const auto scheme_end = url.find("://");
    if (scheme_end == std::string::npos || url.substr(0, scheme_end) != "http") return true;
    const auto authority_start = scheme_end + 3;
    const auto authority_end = url.find_first_of("/", authority_start);
    std::string_view authority(url.data() + authority_start,
                               (authority_end == std::string::npos ? url.size() : authority_end) - authority_start);
    std::string_view host;
    if (!authority.empty() && authority.front() == '[') {
        const auto close = authority.find(']');
        if (close == std::string_view::npos) return false;
        if (authority.substr(0, close + 1) == "[::1]") return true;
        return false;
    }
    const auto colon = authority.find(':');
    host = authority.substr(0, colon);
    std::string folded(host);
    std::transform(folded.begin(), folded.end(), folded.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return folded == "localhost" || is_loopback_ipv4(host);
}

const ProfileDescriptor* find_profile(const ProfileCatalog& catalog, std::string_view id) {
    const auto it = std::find_if(catalog.profiles.begin(), catalog.profiles.end(), [id](const auto& profile) {
        return profile.id == id;
    });
    return it == catalog.profiles.end() ? nullptr : &*it;
}

std::optional<std::string> validate_catalog(const ProfileCatalog& catalog) {
    if (catalog.profiles.empty()) return "Профили должны быть непустым массивом.";
    if (!valid_id(catalog.primary)) return "Некорректное поле primary.";
    std::set<std::string> ids;
    for (const auto& profile : catalog.profiles) {
        if (!valid_id(profile.id) || !ids.insert(profile.id).second) return "Некорректные или повторяющиеся ID профилей.";
        if (has_control(profile.base_url)) return "Некорректное поле base_url.";
        if (has_control(profile.model_name)) return "Некорректное поле model_name.";
        if (profile.api_key_env && (profile.api_key_env->empty() || has_control(*profile.api_key_env)))
            return "Некорректное поле api_key_env.";
        const llm_core::ClientConfig client{"", profile.base_url, profile.model_name};
        if (llm_providers::validate_client_config(client)) return "Некорректная конфигурация подключения профиля.";
        if (!allows_http(profile.base_url)) return "HTTP разрешён только для loopback-профилей.";
        std::set<std::string> fallback_ids;
        for (const auto& fallback : profile.fallback) {
            if (!valid_id(fallback) || fallback == profile.id || !fallback_ids.insert(fallback).second)
                return "Некорректный список fallback.";
        }
    }
    if (!ids.contains(catalog.primary)) return "Поле primary ссылается на неизвестный профиль.";
    for (const auto& profile : catalog.profiles) {
        for (const auto& fallback : profile.fallback) {
            if (!ids.contains(fallback)) return "Список fallback ссылается на неизвестный профиль.";
        }
    }
    return std::nullopt;
}

std::optional<std::string> process_environment(std::string_view name) {
    const std::string key(name);
    const char* value = std::getenv(key.c_str());
    if (!value) return std::nullopt;
    return std::string(value);
}
} // namespace

ProfileCatalogResult load_profile_catalog(std::istream& input) {
    json root;
    try {
        root = json::parse(input);
    } catch (const json::exception&) {
        return failure("Некорректный JSON каталога профилей.");
    }
    if (input.bad() || !root.is_object()) return failure("Некорректный JSON каталога профилей.");
    for (auto it = root.begin(); it != root.end(); ++it) {
        if (it.key() != "primary" && it.key() != "profiles") return failure("В каталоге есть неизвестное поле.");
    }
    if (!root.contains("primary") || !root["primary"].is_string() ||
        !root.contains("profiles") || !root["profiles"].is_array()) {
        return failure("Каталог должен содержать primary и массив profiles.");
    }

    ProfileCatalogResult result;
    result.catalog.primary = root["primary"].get<std::string>();
    for (const auto& item : root["profiles"]) {
        if (!item.is_object()) return failure("Каждый профиль должен быть объектом.");
        for (auto it = item.begin(); it != item.end(); ++it) {
            if (it.key() != "id" && it.key() != "base_url" && it.key() != "model_name" &&
                it.key() != "api_key_env" && it.key() != "fallback") {
                return failure("В профиле есть неизвестное поле.");
            }
        }
        if (!item.contains("id") || !item["id"].is_string() ||
            !item.contains("base_url") || !item["base_url"].is_string() ||
            !item.contains("model_name") || !item["model_name"].is_string()) {
            return failure("Профиль должен содержать строковые id, base_url и model_name.");
        }
        ProfileDescriptor profile;
        profile.id = item["id"].get<std::string>();
        profile.base_url = item["base_url"].get<std::string>();
        profile.model_name = item["model_name"].get<std::string>();
        if (item.contains("api_key_env")) {
            if (!item["api_key_env"].is_string()) return failure("Поле api_key_env должно быть строкой.");
            profile.api_key_env = item["api_key_env"].get<std::string>();
        }
        if (item.contains("fallback")) {
            if (!item["fallback"].is_array()) return failure("Поле fallback должно быть массивом.");
            for (const auto& fallback : item["fallback"]) {
                if (!fallback.is_string()) return failure("Элементы fallback должны быть строками.");
                profile.fallback.push_back(fallback.get<std::string>());
            }
        }
        result.catalog.profiles.push_back(std::move(profile));
    }
    if (const auto error = validate_catalog(result.catalog)) result.error = invalid(*error);
    return result;
}

ProfileCatalogResult load_profile_catalog_file(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) return failure("Не удалось открыть каталог профилей.");
    return load_profile_catalog(input);
}

ProfileChainResult prepare_profile_chain(const ProfileCatalog& catalog,
                                         std::string_view selected_id,
                                         EnvLookup env_lookup) {
    if (const auto error = validate_catalog(catalog)) return chain_failure(*error);
    if (!valid_id(selected_id)) return chain_failure("Некорректный ID выбранного профиля.");
    const auto* primary = find_profile(catalog, selected_id);
    if (!primary) return chain_failure("Выбранный профиль не найден.");

    std::vector<const ProfileDescriptor*> selected{primary};
    for (const auto& id : primary->fallback) selected.push_back(find_profile(catalog, id));
    auto lookup = env_lookup ? std::move(env_lookup) : EnvLookup{process_environment};

    std::vector<llm_core::ClientConfig> configs;
    configs.reserve(selected.size());
    for (const auto* profile : selected) {
        std::string key;
        if (profile->api_key_env) {
            const auto value = lookup(*profile->api_key_env);
            if (!value || value->empty()) return chain_failure("Не удалось получить ключ для выбранной цепочки профилей.");
            key = *value;
        }
        configs.push_back({std::move(key), profile->base_url, profile->model_name});
    }

    ProfileChainResult result;
    result.chain.reserve(selected.size());
    for (std::size_t i = 0; i < selected.size(); ++i) {
        result.chain.push_back({selected[i]->id,
            std::make_shared<llm_providers::CloudProvider>(std::move(configs[i]))});
    }
    return result;
}

} // namespace llm_console
