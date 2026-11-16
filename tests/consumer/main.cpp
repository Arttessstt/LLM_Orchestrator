#include <CloudProvider.hpp>
#include <ProviderRouter.hpp>

#include <memory>
#include <string>
#include <vector>

namespace {
class ConsumerProvider final : public llm_core::IProvider {
public:
    explicit ConsumerProvider(llm_core::Response response) : response_(std::move(response)) {}

    llm_core::Response generate(const std::vector<llm_core::Message>&,
                                const llm_core::GenerationConfig&) override {
        ++generate_calls;
        return response_;
    }

    llm_core::Response stream(const std::vector<llm_core::Message>&,
                              const llm_core::GenerationConfig&,
                              llm_core::StreamCallback callback,
                              llm_core::StopCallback should_stop = {}) override {
        ++stream_calls;
        if (should_stop && should_stop()) {
            llm_core::Response result;
            result.error = llm_core::Error{llm_core::ErrorCode::Cancelled, "cancelled", std::nullopt};
            return result;
        }
        if (!response_.text.empty() && callback && !callback(response_.text)) {
            auto result = response_;
            result.error = llm_core::Error{llm_core::ErrorCode::Cancelled, "cancelled", std::nullopt};
            return result;
        }
        return response_;
    }

    std::string get_provider_name() const override { return "consumer-example"; }

    int generate_calls = 0;
    int stream_calls = 0;

private:
    llm_core::Response response_;
};
}

int main() {
    llm_core::Response failed;
    failed.error = llm_core::Error{llm_core::ErrorCode::Network, "offline", std::nullopt};
    llm_core::Response succeeded;
    succeeded.text = "neutral response";

    auto primary = std::make_shared<ConsumerProvider>(failed);
    auto backup = std::make_shared<ConsumerProvider>(succeeded);
    llm_orchestrator::ProviderRouter router;
    if (router.configure_chain({{"primary", primary}, {"backup", backup}})) return 1;

    const std::vector<llm_core::Message> prompt{{llm_core::Role::User, "question"}};
    const auto generated = router.generate(prompt, {});
    if (!generated.ok() || generated.text != succeeded.text || primary->generate_calls != 1 ||
        backup->generate_calls != 1 || router.successful_profile_id() != "backup") return 2;

    std::string streamed;
    const auto response = router.stream(prompt, {}, [&streamed](const std::string& chunk) {
        streamed += chunk;
        return true;
    });
    if (!response.ok() || streamed != succeeded.text || backup->stream_calls != 1) return 3;

    int stop_checks = 0;
    const auto cancelled = router.stream(prompt, {}, [](const std::string&) { return true; },
        [&stop_checks] { return ++stop_checks == 1; });
    if (cancelled.ok() || !cancelled.error || cancelled.error->code != llm_core::ErrorCode::Cancelled) return 4;

    // Exercise the public HTTP provider's construction and validation without network access.
    llm_providers::CloudProvider cloud({"", "invalid-url", "model"});
    const auto invalid = cloud.generate(prompt, {});
    if (invalid.ok() || !invalid.error || invalid.error->code != llm_core::ErrorCode::InvalidConfiguration) return 5;

    return 0;
}
