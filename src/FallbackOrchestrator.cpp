#include "FallbackOrchestrator.hpp"
#include <iostream>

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
            std::cout << "[Orchestrator] Пробую провайдер: " << provider->get_provider_name() << "...\n";

            llm_core::Response current_response = provider->generate(prompt, config);

            // Старый адаптер сохранён, но консоль его больше не использует.
            if (current_response.ok()) {
                std::cout << "[Orchestrator] Успех! Получен ответ от: " << provider->get_provider_name() << "\n";
                return current_response;
            } else {
                std::cout << "[Orchestrator] Сбой. Переключаюсь на следующий...\n";
                last_response = current_response;
            }
        }

        // Если все провайдеры упали, возвращаем последнюю ошибку
        return last_response;
    }

    llm_core::Response FallbackOrchestrator::stream(const std::vector<llm_core::Message>& prompt,
                                                    const llm_core::GenerationConfig& config,
                                                    llm_core::StreamCallback callback) {
        llm_core::Response last_response;
        last_response.error = llm_core::Error{llm_core::ErrorCode::InvalidConfiguration,
                                              "Нет доступных провайдеров.", std::nullopt};
        for (const auto& provider : providers_) {
            last_response = provider->stream(prompt, config, callback);
            // После видимых частичных данных нельзя переключать провайдера: появится дубликат.
            if (last_response.ok() || last_response.error->code == llm_core::ErrorCode::Cancelled ||
                !last_response.text.empty()) return last_response;
        }
        return last_response;
    }
}
