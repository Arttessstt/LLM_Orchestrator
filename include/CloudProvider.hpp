#pragma once
#include "Types.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace llm_core {
using StreamCallback = std::function<void(const std::string& chunk)>;
}

namespace llm_providers {

    std::optional<llm_core::Error> validate_client_config(const llm_core::ClientConfig& config);

    // Адаптер OpenAI-совместимого Chat Completions API, локального или облачного.
    class CloudProvider {
    public:
        
        explicit CloudProvider(llm_core::ClientConfig config);
        ~CloudProvider();

        llm_core::Response generate(const std::vector<llm_core::Message>& prompt);

        llm_core::Response stream(const std::vector<llm_core::Message>& prompt,
                                  llm_core::StreamCallback callback);

    private:
        struct Impl; // Предварительное объявление
        std::unique_ptr<Impl> pimpl_; // Умный указатель на скрытую реализацию
    };

} // namespace llm_providers
