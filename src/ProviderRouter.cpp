#include "ProviderRouter.hpp"

#include <algorithm>
#include <set>
#include <utility>

namespace llm_orchestrator {
namespace {
llm_core::Error invalid_configuration(std::string message) {
    return {llm_core::ErrorCode::InvalidConfiguration, std::move(message), std::nullopt};
}

bool valid_id(const std::string& id) {
    if (id.empty()) return false;
    return std::all_of(id.begin(), id.end(), [](unsigned char ch) {
        return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
               (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
    });
}

bool retryable(const llm_core::Error& error) {
    if (error.code == llm_core::ErrorCode::Network) return true;
    if (error.code != llm_core::ErrorCode::Http || !error.http_status) return false;
    const int status = *error.http_status;
    return status == 408 || status == 429 || (status >= 500 && status <= 599);
}

bool has_tool_history(const std::vector<llm_core::Message>& prompt) {
    return std::any_of(prompt.begin(), prompt.end(), [](const llm_core::Message& message) {
        return message.role == llm_core::Role::Tool || !message.tool_calls.empty() ||
               message.tool_call_id.has_value();
    });
}
} // namespace

std::optional<llm_core::Error> ProviderRouter::configure_chain(std::vector<NamedProvider> chain) {
    if (chain.empty()) return invalid_configuration("Цепочка провайдеров не должна быть пустой.");
    std::set<std::string> ids;
    for (const auto& named : chain) {
        if (!valid_id(named.id)) return invalid_configuration("Некорректный идентификатор профиля провайдера.");
        if (!ids.insert(named.id).second) return invalid_configuration("Идентификаторы профилей должны быть уникальными.");
        if (!named.provider) return invalid_configuration("Провайдер профиля не должен быть пустым.");
    }
    chain_ = std::move(chain);
    last_attempted_.reset();
    successful_.reset();
    return std::nullopt;
}

std::shared_ptr<llm_core::IProvider> ProviderRouter::primary_provider() const {
    return chain_.empty() ? nullptr : chain_.front().provider;
}

std::optional<std::string> ProviderRouter::last_attempted_profile_id() const { return last_attempted_; }
std::optional<std::string> ProviderRouter::successful_profile_id() const { return successful_; }

llm_core::Response ProviderRouter::generate(const std::vector<llm_core::Message>& prompt,
                                             const llm_core::GenerationConfig& config) {
    last_attempted_.reset();
    successful_.reset();
    if (chain_.empty()) return { .error = invalid_configuration("Цепочка провайдеров не настроена.") };

    const bool primary_only = !config.tools.empty() || has_tool_history(prompt);
    const std::size_t attempts = primary_only ? 1 : chain_.size();
    llm_core::Response last;
    for (std::size_t i = 0; i < attempts; ++i) {
        last_attempted_ = chain_[i].id;
        last = chain_[i].provider->generate(prompt, config);
        if (last.ok()) {
            successful_ = chain_[i].id;
            return last;
        }
        if (!last.text.empty() || i + 1 == attempts || !last.error || !retryable(*last.error)) return last;
    }
    return last;
}

llm_core::Response ProviderRouter::stream(const std::vector<llm_core::Message>& prompt,
                                           const llm_core::GenerationConfig& config,
                                           llm_core::StreamCallback callback,
                                           llm_core::StopCallback should_stop) {
    last_attempted_.reset();
    successful_.reset();
    if (chain_.empty()) return { .error = invalid_configuration("Цепочка провайдеров не настроена.") };
    if (!callback) return { .error = invalid_configuration("Для стриминга нужен callback.") };

    const bool primary_only = !config.tools.empty() || has_tool_history(prompt);
    const std::size_t attempts = primary_only ? 1 : chain_.size();
    bool delivered_text = false;
    bool callback_cancelled = false;
    llm_core::Response last;
    for (std::size_t i = 0; i < attempts; ++i) {
        if (should_stop && should_stop()) {
            return { .error = llm_core::Error{llm_core::ErrorCode::Cancelled, "Стриминг отменён.", std::nullopt} };
        }
        last_attempted_ = chain_[i].id;
        callback_cancelled = false;
        auto guarded_callback = [&](const std::string& chunk) {
            if (callback_cancelled) return false;
            if (!chunk.empty()) delivered_text = true;
            if (!callback(chunk)) {
                callback_cancelled = true;
                return false;
            }
            return true;
        };
        last = chain_[i].provider->stream(prompt, config, guarded_callback, should_stop);
        if (callback_cancelled) {
            last.error = llm_core::Error{llm_core::ErrorCode::Cancelled, "Стриминг отменён callback.", std::nullopt};
            last.assistant_message.reset();
            return last;
        }
        if (last.ok()) {
            successful_ = chain_[i].id;
            return last;
        }
        if (callback_cancelled || delivered_text || !last.text.empty() || i + 1 == attempts ||
            !last.error || !retryable(*last.error)) return last;
    }
    return last;
}

} // namespace llm_orchestrator
