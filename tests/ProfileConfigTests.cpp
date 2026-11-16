#include "ProfileConfig.hpp"

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace llm_core;
using namespace llm_console;

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

std::string profile(std::string id, std::string url = "https://api.example/v1",
                    std::string extra = {}) {
    return "{\"id\":\"" + id + "\",\"base_url\":\"" + url +
           "\",\"model_name\":\"model\"" + extra + "}";
}

std::string catalog(std::string primary, std::vector<std::string> profiles) {
    std::string result = "{\"primary\":\"" + primary + "\",\"profiles\":[";
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (i) result += ',';
        result += profiles[i];
    }
    return result + "]}";
}

ProfileCatalogResult load(const std::string& text) {
    std::istringstream input(text);
    return load_profile_catalog(input);
}

void safe_error(const ProfileCatalogResult& result, const std::string& raw) {
    require(!result.ok() && result.error->code == ErrorCode::InvalidConfiguration, "expected safe config error");
    require(result.error->message.find("SYNTHETIC_SECRET") == std::string::npos &&
            result.error->message.find(raw) == std::string::npos &&
            result.error->message.find("secret-value") == std::string::npos,
            "error exposed input or synthetic secret");
}

void schema_and_references() {
    const auto valid = load(catalog("main", {profile("main", "http://127.0.0.1:8000/v1",
        ",\"fallback\":[\"backup\"]"), profile("backup")}));
    require(valid.ok() && valid.catalog.profiles.size() == 2, "valid catalog rejected");

    for (const auto& raw : {
        std::string("{"),
        std::string("{\"primary\":\"x\",\"profiles\":[") + profile("x") + "]} trailing",
        std::string("{\"primary\":\"x\",\"profiles\":[") + profile("x") + "]} {\"extra\":true}",
        std::string("null"), std::string("[]"), std::string("{\"primary\":4,\"profiles\":[]}"),
        std::string("{\"primary\":\"x\",\"profiles\":{}}"),
        catalog("x", {}),
        std::string("{\"primary\":\"x\",\"profiles\":[") + profile("x", "https://x", ",\"SYNTHETIC_SECRET_FIELD\":\"secret-value\"") + "]}",
        std::string("{\"primary\":\"x\",\"profiles\":[") + profile("x", "https://x", ",\"api_key\":\"secret-value\"") + "]}",
        catalog("missing", {profile("x")}),
        catalog("x", {profile("x"), profile("x")}),
        catalog("x", {profile("dot.id")}),
        catalog("x", {profile("кирилл")}),
        catalog("x", {profile("bad id")}),
        catalog("x", {profile("")}),
        catalog("x", {profile("x", "https://x", ",\"api_key_env\":7")}),
        catalog("x", {profile("x", "https://x", ",\"api_key_env\":\"\"")}),
        std::string("{\"primary\":\"x\",\"profiles\":[{\"id\":\"x\",\"base_url\":\"https://x\",\"model_name\":\"bad\\u0001model\"}]}")
    }) safe_error(load(raw), raw);

    const auto cross_cycle = load(catalog("a", {
        profile("a", "https://a.example", ",\"fallback\":[\"b\"]"),
        profile("b", "https://b.example", ",\"fallback\":[\"a\"]")}));
    require(cross_cycle.ok(), "cross-profile fallback references were treated as recursion");

    for (const auto& extra : {std::string(",\"fallback\":[1]"),
                               std::string(",\"fallback\":\"backup\""),
                               std::string(",\"fallback\":[\"x\"]"),
                               std::string(",\"fallback\":[\"missing\"]"),
                               std::string(",\"fallback\":[\"backup\",\"backup\"]")}) {
        const auto raw = catalog("x", {profile("x", "https://x", extra), profile("backup")});
        safe_error(load(raw), raw);
    }
}

void endpoint_policy() {
    for (const auto& url : {"https://api.example/v1", "http://localhost:8080/v1",
                            "http://LOCALHOST/v1", "http://127.0.0.1/v1",
                            "http://127.0.0.2:8080/v1", "http://[::1]:8080/v1"}) {
        require(load(catalog("x", {profile("x", url)})).ok(), "allowed endpoint rejected");
    }
    for (const auto& url : {"http://10.0.0.1/v1", "http://127.0.0.1.evil.test/v1",
                            "http://localhost.evil.test/v1", "http://127.1/v1",
                            "http://2130706433/v1", "https://user:pass@api.example/v1",
                            "https://api.example/v1?token=secret-value",
                            "https://api.example/v1#secret-value"}) {
        const auto raw = catalog("x", {profile("x", url)});
        safe_error(load(raw), raw);
    }
    const auto invalid_unused = load(catalog("main", {
        profile("main"), profile("unused", "http://192.168.0.1/v1")}));
    require(!invalid_unused.ok(), "invalid unused profile URL was ignored");
}

void activation_resolution() {
    auto parsed = load(catalog("primary", {
        profile("primary", "http://localhost/v1", ",\"api_key_env\":\"PRIMARY_KEY\",\"fallback\":[\"backup\"]"),
        profile("backup", "https://backup.example/v1", ",\"api_key_env\":\"BACKUP_KEY\",\"fallback\":[\"third\"]"),
        profile("third", "https://third.example/v1", ",\"api_key_env\":\"UNUSED_KEY\"")}));
    require(parsed.ok(), "activation catalog invalid");
    std::vector<std::string> requested;
    auto active = prepare_profile_chain(parsed.catalog, "primary", [&](std::string_view name) -> std::optional<std::string> {
        requested.emplace_back(name);
        if (name == "PRIMARY_KEY") return "key-one";
        if (name == "BACKUP_KEY") return "key-two";
        return std::nullopt;
    });
    require(active.ok() && active.chain.size() == 2, "primary+flat fallback preparation failed");
    require(active.chain[0].id == "primary" && active.chain[1].id == "backup" &&
            active.chain[0].provider && active.chain[1].provider, "prepared chain order/provider wrong");
    require(requested == std::vector<std::string>{"PRIMARY_KEY", "BACKUP_KEY"},
            "resolver checked unused or recursive fallback key");

    auto keyless = load(catalog("local", {profile("local", "http://127.0.0.1/v1")}));
    require(keyless.ok(), "keyless local profile rejected");
    int resolver_calls = 0;
    auto local_chain = prepare_profile_chain(keyless.catalog, "local", [&](std::string_view) -> std::optional<std::string> {
        ++resolver_calls;
        return std::nullopt;
    });
    require(local_chain.ok() && local_chain.chain.size() == 1 && resolver_calls == 0,
            "keyless profile unexpectedly required environment lookup");

    for (const auto& value : {std::optional<std::string>{}, std::optional<std::string>{""}}) {
        auto missing = prepare_profile_chain(parsed.catalog, "primary", [&](std::string_view) { return value; });
        require(!missing.ok() && missing.chain.empty() && missing.error->code == ErrorCode::InvalidConfiguration,
                "missing/empty active key returned a chain");
    }

    auto unused_missing = load(catalog("primary", {profile("primary"),
        profile("unused", "https://unused.example/v1", ",\"api_key_env\":\"NOT_SET\"")}));
    require(unused_missing.ok(), "unused missing key rejected during load");
    auto unused_activation = prepare_profile_chain(unused_missing.catalog, "primary",
        [](std::string_view) -> std::optional<std::string> { return std::nullopt; });
    require(unused_activation.ok() && unused_activation.chain.size() == 1, "unused missing key blocked activation");
}
} // namespace

int main() {
    try {
        schema_and_references();
        endpoint_policy();
        activation_resolution();
        std::cout << "ProfileConfig tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ProfileConfig test failure: " << error.what() << '\n';
        return 1;
    }
}
