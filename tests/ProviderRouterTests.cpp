#include "ProviderRouter.hpp"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <utility>

using namespace llm_core;
using namespace llm_orchestrator;

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

bool same_prompt(const std::vector<Message>& left, const std::vector<Message>& right) {
    if (left.size() != right.size()) return false;
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (left[i].role != right[i].role || left[i].content != right[i].content ||
            left[i].tool_call_id != right[i].tool_call_id || left[i].tool_calls.size() != right[i].tool_calls.size()) return false;
        for (std::size_t j = 0; j < left[i].tool_calls.size(); ++j) {
            const auto& a = left[i].tool_calls[j];
            const auto& b = right[i].tool_calls[j];
            if (a.id != b.id || a.name != b.name || a.arguments_json != b.arguments_json) return false;
        }
    }
    return true;
}

Response failure(ErrorCode code, std::optional<int> status = std::nullopt) {
    Response response;
    response.error = Error{code, "failure", status};
    return response;
}

class FakeProvider final : public IProvider {
public:
    Response generated;
    Response streamed;
    std::vector<std::string> chunks;
    int generate_calls = 0;
    int stream_calls = 0;
    std::vector<Message> seen_prompt;
    GenerationConfig seen_config;
    std::vector<std::vector<Message>> prompts;
    std::vector<GenerationConfig> configs;
    std::function<void()> on_generate;

    Response generate(const std::vector<Message>& prompt, const GenerationConfig& config) override {
        ++generate_calls;
        if (on_generate) on_generate();
        prompts.push_back(prompt);
        configs.push_back(config);
        return generated;
    }
    Response stream(const std::vector<Message>& prompt, const GenerationConfig& config,
                    StreamCallback callback, StopCallback should_stop = {}) override {
        ++stream_calls;
        prompts.push_back(prompt);
        configs.push_back(config);
        for (const auto& chunk : chunks) {
            if (should_stop && should_stop()) break;
            if (!callback(chunk)) break;
        }
        return streamed;
    }
    std::string get_provider_name() const override { return "fake"; }
};

std::shared_ptr<FakeProvider> fake(Response response = {}) {
    auto value = std::make_shared<FakeProvider>();
    value->generated = response;
    value->streamed = std::move(response);
    return value;
}

void retry_policy() {
    for (const int status : {408, 429, 500, 599}) {
        ProviderRouter router;
        auto first = fake(failure(ErrorCode::Http, status));
        auto second = fake();
        require(!router.configure_chain({{"one", first}, {"two", second}}), "configure failed");
        require(router.generate({}, {}).ok() && first->generate_calls == 1 && second->generate_calls == 1,
                "retryable HTTP status did not fall back");
    }
    for (const int status : {400, 401, 403, 404}) {
        ProviderRouter router;
        auto first = fake(failure(ErrorCode::Http, status));
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        require(!router.generate({}, {}).ok() && second->generate_calls == 0,
                "non-retryable HTTP status fell back");
    }
    for (const auto code : {ErrorCode::InvalidConfiguration, ErrorCode::InvalidResponse,
                            ErrorCode::Cancelled, ErrorCode::ToolRoundLimit}) {
        ProviderRouter router;
        auto first = fake(failure(code));
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        router.generate({}, {});
        require(second->generate_calls == 0, "non-network error fell back");
    }
    ProviderRouter router;
    auto first = fake(failure(ErrorCode::Network));
    auto second = fake();
    router.configure_chain({{"one", first}, {"two", second}});
    require(router.generate({}, {}).ok() && second->generate_calls == 1, "network error did not fall back");
    ProviderRouter partial_router;
    auto partial = fake(failure(ErrorCode::Network));
    partial->generated.text = "partial";
    auto partial_backup = fake();
    partial_router.configure_chain({{"one", partial}, {"two", partial_backup}});
    partial_router.generate({}, {});
    require(partial_backup->generate_calls == 0, "partial generate response allowed fallback");
}

void three_profile_order_and_retry() {
    ProviderRouter router;
    std::vector<std::string> order;
    auto first = fake(failure(ErrorCode::Network));
    auto second = fake(failure(ErrorCode::Http, 503));
    auto third = fake();
    first->on_generate = [&] { order.push_back("one"); };
    second->on_generate = [&] { order.push_back("two"); };
    third->on_generate = [&] { order.push_back("three"); };
    require(!router.configure_chain({{"one", first}, {"two", second}, {"three", third}}), "configure failed");
    require(router.generate({}, {}).ok() && first->generate_calls == 1 && second->generate_calls == 1 &&
            third->generate_calls == 1 && router.successful_profile_id() == "three" &&
            order == std::vector<std::string>{"one", "two", "three"}, "three-profile order was wrong");
    first->generated = Response{};
    second->generated = Response{};
    third->generated = Response{};
    order.clear();
    require(router.generate({}, {}).ok() && first->generate_calls == 2 && second->generate_calls == 1 &&
            third->generate_calls == 1 && router.last_attempted_profile_id() == "one" &&
            router.successful_profile_id() == "one" && order == std::vector<std::string>{"one"},
            "new request did not start from primary");

    first->generated = failure(ErrorCode::Network);
    second->generated = failure(ErrorCode::Http, 503);
    third->generated = failure(ErrorCode::Http, 400);
    order.clear();
    const auto exhausted = router.generate({}, {});
    require(!exhausted.ok() && first->generate_calls == 3 && second->generate_calls == 2 &&
            third->generate_calls == 2 && router.last_attempted_profile_id() == "three" &&
            !router.successful_profile_id() && order == std::vector<std::string>{"one", "two", "three"} &&
            exhausted.error && exhausted.error->code == ErrorCode::Http && exhausted.error->http_status == 400,
            "exhausted chain order, attempt count, or final error was incorrect");
}

void stream_retry_and_tool_guard() {
    for (const int status : {408, 429, 500, 599}) {
        ProviderRouter router;
        auto first = fake(failure(ErrorCode::Http, status));
        auto second = fake();
        require(!router.configure_chain({{"one", first}, {"two", second}}), "configure failed");
        require(router.stream({}, {}, [](const std::string&) { return true; }).ok() &&
                first->stream_calls == 1 && second->stream_calls == 1 &&
                router.successful_profile_id() == "two", "stream retryable status did not fall back");
    }
    for (const int status : {400, 401, 403, 404, 499, 600}) {
        ProviderRouter router;
        auto first = fake(failure(ErrorCode::Http, status));
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        const auto response = router.stream({}, {}, [](const std::string&) { return true; });
        require(!response.ok() && first->stream_calls == 1 && second->stream_calls == 0,
                "stream non-retryable status fell back");
    }
    for (const auto code : {ErrorCode::InvalidConfiguration, ErrorCode::InvalidResponse,
                            ErrorCode::Cancelled, ErrorCode::ToolRoundLimit}) {
        ProviderRouter router;
        auto first = fake(failure(code));
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        const auto response = router.stream({}, {}, [](const std::string&) { return true; });
        require(!response.ok() && response.error && response.error->code == code &&
                first->stream_calls == 1 && second->stream_calls == 0,
                "non-HTTP stream error fell back");
    }

    const std::vector<Message> prompt = {{Role::User, "question"}};
    {
        ProviderRouter plain_router;
        auto primary = fake(failure(ErrorCode::Network));
        auto backup = fake();
        GenerationConfig config;
        config.temperature = 0.25f;
        config.max_tokens = 71;
        plain_router.configure_chain({{"primary", primary}, {"backup", backup}});
        const auto response = plain_router.stream(prompt, config, [](const std::string&) { return true; });
        require(response.ok() && primary->stream_calls == 1 && backup->stream_calls == 1 &&
                same_prompt(primary->prompts[0], prompt) && same_prompt(backup->prompts[0], prompt) &&
                primary->configs[0].temperature == config.temperature && backup->configs[0].temperature == config.temperature &&
                primary->configs[0].max_tokens == config.max_tokens && backup->configs[0].max_tokens == config.max_tokens,
                "stream fallback changed plain prompt or generation config");
    }
    for (const auto& history : {
             std::vector<Message>{{Role::Assistant, std::nullopt, {{"call", "f", "{}"}}, std::nullopt}},
             std::vector<Message>{{Role::Tool, "result", {}, std::string("call")}}}) {
        ProviderRouter router;
        auto first = fake(failure(ErrorCode::Network));
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        const auto response = router.stream(history, {}, [](const std::string&) { return true; });
        require(!response.ok() && second->stream_calls == 0 && same_prompt(first->prompts[0], history),
                "assistant tool history did not force primary-only stream");
    }
    ProviderRouter router;
    auto first = fake(failure(ErrorCode::Network));
    auto second = fake();
    router.configure_chain({{"one", first}, {"two", second}});
    GenerationConfig config;
    config.tools = nlohmann::json::array({{{"type", "function"}, {"function", {{"name", "f"}}}}});
    router.stream(prompt, config, [](const std::string&) { return true; });
    require(first->stream_calls == 1 && second->stream_calls == 0 && first->configs[0].tools == config.tools &&
            same_prompt(first->prompts[0], prompt) && !router.successful_profile_id(),
            "stream definitions were changed or tools stream fell back");
}

void metadata_and_validation() {
    ProviderRouter router;
    auto one = fake(failure(ErrorCode::Network));
    auto two = fake();
    require(!router.configure_chain({{"primary", one}, {"backup", two}}), "configure failed");
    require(router.primary_provider() == one, "primary changed during fallback");
    require(router.generate({}, {}).ok(), "fallback should succeed");
    require(router.last_attempted_profile_id() == "backup" && router.successful_profile_id() == "backup",
            "successful profile metadata incorrect");
    require(router.primary_provider() == one, "fallback replaced primary");

    auto reject = [&](std::vector<NamedProvider> chain) {
        require(router.configure_chain(std::move(chain)).has_value(), "invalid chain accepted");
        require(router.primary_provider() == one, "failed configure replaced prior chain");
        require(router.last_attempted_profile_id() == "backup" && router.successful_profile_id() == "backup",
                "failed configure changed metadata");
    };
    reject({});
    reject({{"null", nullptr}});
    reject({{"", one}});
    reject({{"same", one}, {"same", two}});
    reject({{"bad id", one}});
    reject({{"bad\n", one}});
    reject({{"bad.id", one}});
    reject({{"профиль", one}});

    one->generated = failure(ErrorCode::InvalidResponse);
    require(!router.generate({}, {}).ok(), "expected failure");
    require(router.last_attempted_profile_id() == "primary" && !router.successful_profile_id(),
            "failed operation metadata stale");
    require(!router.configure_chain({{"new", two}}), "valid reconfigure failed");
    require(!router.last_attempted_profile_id() && !router.successful_profile_id(), "configure did not reset metadata");

    ProviderRouter empty;
    require(empty.generate({}, {}).error->code == ErrorCode::InvalidConfiguration &&
            !empty.last_attempted_profile_id(), "unconfigured router attempted a provider");

    ProviderRouter no_callback;
    auto provider = fake();
    require(!no_callback.configure_chain({{"valid", provider}}), "valid configure failed");
    const auto no_callback_response = no_callback.stream({}, {}, {});
    require(no_callback_response.error && no_callback_response.error->code == ErrorCode::InvalidConfiguration &&
            provider->stream_calls == 0 && !no_callback.last_attempted_profile_id() &&
            !no_callback.successful_profile_id(), "empty callback attempted a provider");
}

void stream_partial_and_empty() {
    {
        ProviderRouter router;
        auto first = fake(failure(ErrorCode::Network));
        first->chunks = {"visible"};
        first->streamed.text.clear();
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        router.stream({}, {}, [](const std::string&) { return true; });
        require(second->stream_calls == 0, "callback text did not block fallback");
    }
    {
        ProviderRouter router;
        auto first = fake(failure(ErrorCode::Network));
        first->streamed.text = "partial";
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        router.stream({}, {}, [](const std::string&) { return true; });
        require(second->stream_calls == 0, "response partial text did not block fallback");
    }
    {
        ProviderRouter router;
        auto first = fake(failure(ErrorCode::Network));
        first->chunks = {"", ""};
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        require(router.stream({}, {}, [](const std::string&) { return true; }).ok() && second->stream_calls == 1,
                "empty callback fragments blocked fallback");
    }
    {
        ProviderRouter router;
        auto first = fake(Response{});
        first->streamed = Response{};
        first->chunks = {""};
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        router.stream({}, {}, [](const std::string&) { return false; });
        require(second->stream_calls == 0, "callback cancellation allowed fallback");
        require(!router.successful_profile_id(), "callback cancellation marked success");
    }
    {
        ProviderRouter router;
        Response success_with_assistant;
        success_with_assistant.text = "provider result";
        success_with_assistant.assistant_message = Message{Role::Assistant, "provider result", {}, std::nullopt};
        auto first = fake(success_with_assistant);
        first->chunks = {"visible"};
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        const auto response = router.stream({}, {}, [](const std::string&) { return false; });
        require(response.error && response.error->code == ErrorCode::Cancelled && second->stream_calls == 0 &&
                !response.assistant_message && !router.successful_profile_id(),
                "callback cancellation did not terminate operation cleanly");
    }
    {
        ProviderRouter router;
        auto first = fake(failure(ErrorCode::Network));
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        bool stop = true;
        router.stream({}, {}, [](const std::string&) { return true; }, [&] { return stop; });
        require(first->stream_calls == 0 && second->stream_calls == 0, "pre-cancel attempted provider");
    }
    {
        ProviderRouter router;
        auto first = fake(failure(ErrorCode::Network));
        auto second = fake();
        router.configure_chain({{"one", first}, {"two", second}});
        int polls = 0;
        router.stream({}, {}, [](const std::string&) { return true; }, [&] { return ++polls >= 2; });
        require(first->stream_calls == 1 && second->stream_calls == 0, "mid-chain cancellation allowed fallback");
    }
}

void arguments_and_tool_guard() {
    const std::vector<Message> prompt = {{Role::User, "same"}};
    GenerationConfig config;
    config.temperature = 0.25f;
    config.tools = nlohmann::json::array({{{"type", "function"}, {"function", {{"name", "x"}}}}});
    {
        ProviderRouter router;
        auto one = fake(failure(ErrorCode::Network));
        auto two = fake();
        router.configure_chain({{"one", one}, {"two", two}});
        router.generate(prompt, config);
        require(two->generate_calls == 0 && same_prompt(one->prompts[0], prompt) && one->configs[0].tools == config.tools,
                "tool definitions were not preserved or primary-only");
    }
    {
        ProviderRouter router;
        auto one = fake(failure(ErrorCode::Network));
        auto two = fake();
        router.configure_chain({{"one", one}, {"two", two}});
        GenerationConfig plain;
        router.generate(prompt, plain);
        require(same_prompt(one->prompts[0], prompt) && same_prompt(two->prompts[0], prompt) &&
                one->configs[0].temperature == plain.temperature && two->configs[0].temperature == plain.temperature,
                "prompt/config changed between providers");
    }
    {
        ProviderRouter router;
        auto one = fake(failure(ErrorCode::Network));
        auto two = fake();
        router.configure_chain({{"one", one}, {"two", two}});
        const std::vector<Message> history = {{Role::Tool, "result", {}, std::string("call")}};
        router.generate(history, {});
        require(two->generate_calls == 0 && same_prompt(one->prompts[0], history), "tool history did not force primary");
    }
}
} // namespace

int main() {
    try {
        retry_policy();
        three_profile_order_and_retry();
        metadata_and_validation();
        stream_partial_and_empty();
        arguments_and_tool_guard();
        stream_retry_and_tool_guard();
        std::cout << "ProviderRouter tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ProviderRouter test failure: " << error.what() << '\n';
        return 1;
    }
}
