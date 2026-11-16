#include "CloudProvider.hpp"

#include <charconv>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {
using llm_core::ErrorCode;
using llm_core::Message;
using llm_core::Role;
using llm_core::Response;

struct Options {
    std::string base_url;
    std::string model;
    int closed_port = 0;
};

bool loopback_url(std::string_view url) {
    constexpr std::string_view prefix = "http://127.0.0.1:";
    if (!url.starts_with(prefix)) return false;
    const auto slash = url.find('/', prefix.size());
    if (slash == std::string_view::npos || url.substr(slash) != "/v1") return false;
    const auto port = url.substr(prefix.size(), slash - prefix.size());
    int value = 0;
    const auto parsed = std::from_chars(port.data(), port.data() + port.size(), value);
    return !port.empty() && parsed.ec == std::errc{} && parsed.ptr == port.data() + port.size() &&
           value > 0 && value <= 65535;
}

std::optional<Options> parse_options(int argc, char* argv[]) {
    if (argc != 4) return std::nullopt;
    Options options{argv[1], argv[2]};
    if (!loopback_url(options.base_url) || options.model.empty()) return std::nullopt;
    const std::string_view port_text(argv[3]);
    const auto parsed = std::from_chars(port_text.data(), port_text.data() + port_text.size(), options.closed_port);
    if (port_text.empty() || parsed.ec != std::errc{} || parsed.ptr != port_text.data() + port_text.size() ||
        options.closed_port <= 0 || options.closed_port > 65535) return std::nullopt;
    return options;
}

void print_failure(const std::string& name, const Response& response) {
    std::cout << "FAIL " << name << " [";
    if (response.error) {
        std::cout << llm_core::error_code_name(response.error->code);
        if (response.error->http_status) std::cout << " HTTP " << *response.error->http_status;
    } else {
        std::cout << "unexpected_success";
    }
    std::cout << "]\n";
}

int run_case(const char* name, const std::function<bool()>& test) {
    try {
        if (test()) {
            std::cout << "PASS " << name << '\n';
            return 0;
        }
        return 1;
    } catch (...) {
        std::cout << "FAIL " << name << " [unexpected_exception]\n";
    }
    return 1;
}
} // namespace

int main(int argc, char* argv[]) {
    const auto options = parse_options(argc, argv);
    if (!options) {
        std::cerr << "Usage: local_model_smoke http://127.0.0.1:<port>/v1 <model> <closed-loopback-port>\n"
                     "This program sends requests only to the given loopback URL.\n";
        return 2;
    }

    const llm_core::ClientConfig config{"", options->base_url, options->model};
    llm_providers::CloudProvider provider(config);
    llm_core::GenerationConfig generation;
    generation.temperature = 0.0f;
    generation.max_tokens = 256;
    const std::vector<Message> first_prompt{{Role::User, "Ответь одним коротким предложением по-русски: что делает библиотечный smoke-тест?"}};
    const auto first = provider.generate(first_prompt, generation);

    int failures = 0;
    failures += run_case("generate", [&] {
        if (!first.ok() || first.text.empty() || !first.assistant_message) {
            print_failure("generate", first);
            return false;
        }
        return true;
    });

    failures += run_case("stream", [&] {
        std::string collected;
        const auto response = provider.stream(first_prompt, generation, [&](const std::string& fragment) {
            collected += fragment;
            return true;
        });
        if (!response.ok() || !response.assistant_message || collected.empty() || collected != response.text) {
            print_failure("stream", response);
            return false;
        }
        return true;
    });

    failures += run_case("two_turn_history", [&] {
        if (!first.ok() || first.text.empty() || !first.assistant_message) {
            print_failure("two_turn_history", first);
            return false;
        }
        auto second_prompt = first_prompt;
        second_prompt.push_back(*first.assistant_message);
        second_prompt.push_back({Role::User, "Коротко поясни предыдущий ответ другими словами."});
        const auto response = provider.generate(second_prompt, generation);
        if (!response.ok() || response.text.empty() || !response.assistant_message) {
            print_failure("two_turn_history", response);
            return false;
        }
        return true;
    });

    failures += run_case("cancel_before_request", [&] {
        const auto response = provider.stream(first_prompt, generation, [](const std::string&) { return true; },
                                              [] { return true; });
        if (!response.error || response.error->code != ErrorCode::Cancelled || !response.text.empty()) {
            print_failure("cancel_before_request", response);
            return false;
        }
        return true;
    });

    failures += run_case("cancel_after_first_fragment", [&] {
        std::string collected;
        bool received = false;
        const auto response = provider.stream(first_prompt, generation, [&](const std::string& fragment) {
            if (!fragment.empty()) {
                received = true;
                collected += fragment;
                return false;
            }
            return true;
        });
        if (!received || !response.error || response.error->code != ErrorCode::Cancelled ||
            collected.empty() || response.text != collected) {
            print_failure("cancel_after_first_fragment", response);
            return false;
        }
        return true;
    });

    failures += run_case("network_error", [&] {
        const auto missing = std::string("http://127.0.0.1:") + std::to_string(options->closed_port) + "/v1";
        llm_providers::CloudProvider unavailable({"", missing, options->model});
        const auto response = unavailable.generate(first_prompt, generation);
        if (!response.error || response.error->code != ErrorCode::Network) {
            print_failure("network_error", response);
            return false;
        }
        return true;
    });

    failures += run_case("http_error", [&] {
        llm_providers::CloudProvider bad_route({"", options->base_url + "/t09-missing-route", options->model});
        const auto response = bad_route.generate(first_prompt, generation);
        if (!response.error || response.error->code != ErrorCode::Http ||
            response.error->http_status != std::optional<int>{404}) {
            print_failure("http_error", response);
            return false;
        }
        return true;
    });

    std::cout << "SUMMARY failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
