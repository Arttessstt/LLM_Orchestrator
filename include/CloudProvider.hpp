#pragma once
#include "IProvider.hpp"
#include <memory>
#include <string>

namespace llm_providers {

    // Адаптер OpenAI-совместимого Chat Completions API, локального или облачного.
    class CloudProvider : public llm_core::IProvider {
    public:
        
        explicit CloudProvider(llm_core::ClientConfig config);
        ~CloudProvider() override;

        llm_core::Response generate(const std::vector<llm_core::Message>& prompt,
                                    const llm_core::GenerationConfig& config) override;

        llm_core::Response stream(const std::vector<llm_core::Message>& prompt,
                                  const llm_core::GenerationConfig& config,
                                  llm_core::StreamCallback callback) override;

        std::string get_provider_name() const override;

    private:
        struct Impl; // Предварительное объявление
        std::unique_ptr<Impl> pimpl_; // Умный указатель на скрытую реализацию
    };

} // namespace llm_providers
