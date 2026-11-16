#include "FallbackOrchestrator.hpp"

namespace llm_orchestrator {

    void FallbackOrchestrator::add_provider(std::shared_ptr<llm_core::IProvider> provider) {
        providers_.push_back(std::move(provider));
    }

    llm_core::Response FallbackOrchestrator::generate(const std::vector<llm_core::Message>& prompt,
                                                      const llm_core::GenerationConfig& config) {
        llm_core::Response last_response;
        last_response.error = llm_core::Error{llm_core::ErrorCode::InvalidConfiguration,
                                             "Нет доступных провайдеров.", std::nullopt};

        for (const auto& provider : providers_) {
            llm_core::Response current_response = provider->generate(prompt, config);

            // Старый адаптер сохранён, но консоль его больше не использует.
            if (current_response.ok()) {
                return current_response;
            } else {
                last_response = current_response;
            }
        }

        // Если все провайдеры упали, возвращаем последнюю ошибку
        return last_response;
    }

    llm_core::Response FallbackOrchestrator::stream(const std::vector<llm_core::Message>& prompt,
                                                    const llm_core::GenerationConfig& config,
                                                    llm_core::StreamCallback callback,
                                                    llm_core::StopCallback should_stop) {
        llm_core::Response last_response;
        last_response.error = llm_core::Error{llm_core::ErrorCode::InvalidConfiguration,
                                              "Нет доступных провайдеров.", std::nullopt};
        for (const auto& provider : providers_) {
            if (should_stop && should_stop()) {
                last_response.error = llm_core::Error{llm_core::ErrorCode::Cancelled, "Стриминг отменён.", std::nullopt};
                return last_response;
            }
            last_response = provider->stream(prompt, config, callback, should_stop);
            // После видимых частичных данных нельзя переключать провайдера: появится дубликат.
            if (last_response.ok() || last_response.error->code == llm_core::ErrorCode::Cancelled ||
                !last_response.text.empty()) return last_response;
        }
        return last_response;
    }
}
