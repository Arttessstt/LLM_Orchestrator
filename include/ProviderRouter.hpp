#pragma once

#include "IProvider.hpp"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace llm_orchestrator {

struct NamedProvider {
    std::string id;
    std::shared_ptr<llm_core::IProvider> provider;
};

class ProviderRouter final : public llm_core::IProvider {
public:
    std::optional<llm_core::Error> configure_chain(std::vector<NamedProvider> chain);
    std::shared_ptr<llm_core::IProvider> primary_provider() const;
    std::optional<std::string> last_attempted_profile_id() const;
    std::optional<std::string> successful_profile_id() const;

    llm_core::Response generate(const std::vector<llm_core::Message>& prompt,
                                const llm_core::GenerationConfig& config) override;
    llm_core::Response stream(const std::vector<llm_core::Message>& prompt,
                              const llm_core::GenerationConfig& config,
                              llm_core::StreamCallback callback,
                              llm_core::StopCallback should_stop = {}) override;
    std::string get_provider_name() const override { return "ProviderRouter"; }

private:
    std::vector<NamedProvider> chain_;
    std::optional<std::string> last_attempted_;
    std::optional<std::string> successful_;
};

} // namespace llm_orchestrator
