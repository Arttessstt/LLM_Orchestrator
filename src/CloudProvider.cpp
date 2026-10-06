#include "CloudProvider.hpp"
#include "httplib.h"
#include "json.hpp"
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <regex>
#include <string_view>
#include <utility>

using json = nlohmann::json;

namespace llm_providers {
namespace {
llm_core::Response failure(llm_core::ErrorCode code, std::string message,
                           std::optional<int> status = std::nullopt) {
    llm_core::Response response;
    response.error = llm_core::Error{code, std::move(message), status};
    return response;
}

struct Endpoint { std::string origin; std::string path; };

std::optional<Endpoint> parse_endpoint(const std::string& url) {
    // BASE_URL — префикс API, без query/fragment или встроенных credentials.
    static const std::regex pattern(
        R"(^(https?://(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9._-]+)(?::([0-9]+))?)(/[^?#\s]*)?$)");
    std::smatch match;
    if (!std::regex_match(url, match, pattern)) return std::nullopt;
    if (match[2].matched) {
        const auto text = match[2].str();
        unsigned port = 0;
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), port);
        if (parsed.ec != std::errc{} || port == 0 || port > 65535) return std::nullopt;
    }
    std::string prefix = match[3].str();
    while (!prefix.empty() && prefix.back() == '/') prefix.pop_back();
    if (prefix.empty()) prefix = "/v1"; // Старый адрес сервера без пути.
    return Endpoint{match[1].str(), prefix + "/chat/completions"};
}

bool read_token_count(const json& usage, const char* key, int& output) {
    if (!usage.contains(key)) return true;
    const auto& value = usage.at(key);
    if (value.is_number_unsigned()) {
        const auto count = value.get<std::uint64_t>();
        if (count > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) return false;
        output = static_cast<int>(count);
        return true;
    }
    if (!value.is_number_integer()) return false;
    const auto count = value.get<std::int64_t>();
    if (count < 0 || count > std::numeric_limits<int>::max()) return false;
    output = static_cast<int>(count);
    return true;
}

std::optional<llm_core::Error> build_request_body(
    const llm_core::ClientConfig& connection,
    const std::vector<llm_core::Message>& prompt,
    const llm_core::GenerationConfig& config,
    bool streaming,
    std::string& body) {
    using llm_core::ErrorCode;
    if (config.max_tokens <= 0 || !std::isfinite(config.temperature) ||
        (config.top_p && !std::isfinite(*config.top_p)) ||
        (config.reasoning_effort && config.reasoning_effort->empty())) {
        return llm_core::Error{ErrorCode::InvalidConfiguration,
                               "Некорректные параметры генерации.", std::nullopt};
    }
    try {
        json request = {{"model", connection.model_name}, {"temperature", config.temperature},
                        {"max_tokens", config.max_tokens}, {"messages", json::array()}, {"stream", streaming}};
        if (config.top_p) request["top_p"] = *config.top_p;
        if (!config.stop_sequences.empty()) request["stop"] = config.stop_sequences;
        if (config.reasoning_effort) request["reasoning_effort"] = *config.reasoning_effort;
        for (const auto& message : prompt) {
            const char* role = nullptr;
            switch (message.role) {
            case llm_core::Role::System: role = "system"; break;
            case llm_core::Role::User: role = "user"; break;
            case llm_core::Role::Assistant: role = "assistant"; break;
            }
            if (!role) return llm_core::Error{ErrorCode::InvalidConfiguration,
                                              "Неизвестная роль сообщения.", std::nullopt};
            request["messages"].push_back({{"role", role}, {"content", message.content}});
        }
        body = request.dump();
    } catch (const json::exception&) {
        return llm_core::Error{ErrorCode::InvalidConfiguration,
                               "Запрос не удалось преобразовать в JSON; проверьте UTF-8.", std::nullopt};
    }
    return std::nullopt;
}

class SseDecoder {
public:
    explicit SseDecoder(llm_core::StreamCallback callback) : callback_(std::move(callback)) {}

    bool feed(std::string_view bytes) {
        pending_.append(bytes);
        std::size_t newline;
        while ((newline = pending_.find('\n')) != std::string::npos) {
            auto line = pending_.substr(0, newline);
            pending_.erase(0, newline + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!process_line(line)) return false;
            if (done_) return true;
        }
        return !failed_ && !cancelled_;
    }

    void finish() {
        if (!pending_.empty() && !done_ && !failed_ && !cancelled_) {
            auto line = std::move(pending_);
            pending_.clear();
            if (!line.empty() && line.back() == '\r') line.pop_back();
            process_line(line);
        }
        if (!done_ && !failed_ && !cancelled_) dispatch();
    }

    bool done() const { return done_; }
    bool failed() const { return failed_; }
    bool cancelled() const { return cancelled_; }
    const std::string& error() const { return error_; }
    const std::string& text() const { return text_; }
    const std::string& model() const { return model_; }
    int prompt_tokens() const { return prompt_tokens_; }
    int completion_tokens() const { return completion_tokens_; }

private:
    bool process_line(const std::string& line) {
        if (line.empty()) return dispatch();
        if (line.front() == ':') return true; // SSE comment/heartbeat
        const auto colon = line.find(':');
        const auto field = line.substr(0, colon);
        if (field != "data") return true;
        std::string value = colon == std::string::npos ? std::string{} : line.substr(colon + 1);
        if (!value.empty() && value.front() == ' ') value.erase(0, 1);
        if (!event_data_.empty()) event_data_.push_back('\n');
        event_data_ += value;
        return true;
    }

    bool dispatch() {
        if (event_data_.empty()) return true;
        const auto payload = std::move(event_data_);
        event_data_.clear();
        if (payload == "[DONE]") {
            done_ = true;
            return true;
        }
        const auto data = json::parse(payload, nullptr, false);
        if (data.is_discarded() || !data.is_object()) return fail("Некорректное SSE-событие: ожидался JSON-объект.");
        if (data.contains("error") && !data["error"].is_null()) {
            std::string message = "Сервер прислал ошибку в SSE-потоке.";
            if (data["error"].is_object() && data["error"].contains("message") &&
                data["error"]["message"].is_string()) {
                message = data["error"]["message"].get<std::string>();
            }
            return fail(std::move(message));
        }
        if (data.contains("model") && data["model"].is_string()) model_ = data["model"].get<std::string>();
        if (data.contains("usage") && !data["usage"].is_null()) {
            if (!data["usage"].is_object() ||
                !read_token_count(data["usage"], "prompt_tokens", prompt_tokens_) ||
                !read_token_count(data["usage"], "completion_tokens", completion_tokens_)) {
                return fail("Некорректные счётчики токенов в SSE-потоке.");
            }
        }
        if (!data.contains("choices")) return true; // Допускается отдельное usage-событие.
        const auto& choices = data["choices"];
        if (!choices.is_array()) return fail("Поле choices в SSE-потоке должно быть массивом.");
        if (choices.empty()) return true;
        const auto& choice = choices[0];
        if (!choice.is_object() || !choice.contains("delta") || !choice["delta"].is_object()) {
            return fail("В SSE-событии отсутствует объект choices[0].delta.");
        }
        const auto& delta = choice["delta"];
        if (delta.contains("tool_calls") && !delta["tool_calls"].empty()) {
            return fail("Ответ содержит tool_calls; их поддержка ещё не реализована в библиотеке.");
        }
        if (!delta.contains("content") || delta["content"].is_null()) return true;
        if (!delta["content"].is_string()) return fail("choices[0].delta.content должен быть строкой.");
        const auto chunk = delta["content"].get<std::string>();
        if (chunk.empty()) return true;
        text_ += chunk;
        if (callback_ && !callback_(chunk)) {
            cancelled_ = true;
            return false;
        }
        return true;
    }

    bool fail(std::string message) {
        failed_ = true;
        error_ = std::move(message);
        return false;
    }

    llm_core::StreamCallback callback_;
    std::string pending_;
    std::string event_data_;
    std::string text_;
    std::string model_;
    std::string error_;
    int prompt_tokens_ = 0;
    int completion_tokens_ = 0;
    bool done_ = false;
    bool failed_ = false;
    bool cancelled_ = false;
};
} // namespace

struct CloudProvider::Impl { llm_core::ClientConfig config; };

CloudProvider::CloudProvider(llm_core::ClientConfig config)
    : pimpl_(std::make_unique<Impl>(Impl{std::move(config)})) {}
CloudProvider::~CloudProvider() = default;

llm_core::Response CloudProvider::generate(const std::vector<llm_core::Message>& prompt,
                                          const llm_core::GenerationConfig& config) {
    using llm_core::ErrorCode;
    const auto& connection = pimpl_->config;
    const auto endpoint = parse_endpoint(connection.base_url);
    if (!endpoint || connection.model_name.empty()) {
        return failure(ErrorCode::InvalidConfiguration,
                       "Нужны MODEL_NAME и корректный BASE_URL с http:// или https://.");
    }
    std::string body;
    if (const auto error = build_request_body(connection, prompt, config, false, body)) {
        llm_core::Response response;
        response.error = *error;
        return response;
    }

    httplib::Client client(endpoint->origin);
    if (!client.is_valid()) return failure(ErrorCode::InvalidConfiguration, "Не удалось создать HTTP-клиент для BASE_URL.");
    if (!connection.api_key.empty()) client.set_bearer_token_auth(connection.api_key);
    const auto result = client.Post(endpoint->path, body, "application/json");
    if (!result) return failure(ErrorCode::Network, "Сбой HTTP-соединения: " + httplib::to_string(result.error()));
    if (result->status != 200) {
        std::string message = "Сервер вернул HTTP " + std::to_string(result->status) + ".";
        const auto details = json::parse(result->body, nullptr, false);
        if (details.is_object() && details.contains("error") && details["error"].is_object()) {
            const auto& error = details["error"];
            if (error.contains("message") && error["message"].is_string()) message += " " + error["message"].get<std::string>();
        }
        return failure(ErrorCode::Http, std::move(message), result->status);
    }

    try {
        const auto data = json::parse(result->body);
        const auto& message = data.at("choices").at(0).at("message");
        // Этот этап поддерживает текст. Контракт tool calls будет добавлен отдельно.
        if (message.contains("tool_calls") && !message.at("tool_calls").empty()) {
            return failure(ErrorCode::InvalidResponse, "Ответ содержит tool_calls; их поддержка ещё не реализована в библиотеке.");
        }
        llm_core::Response response;
        response.text = message.at("content").get<std::string>();
        response.model_name = data.value("model", connection.model_name);
        if (data.contains("usage") && !data.at("usage").is_null()) {
            const auto& usage = data.at("usage");
            if (!usage.is_object() || !read_token_count(usage, "prompt_tokens", response.prompt_tokens) ||
                !read_token_count(usage, "completion_tokens", response.completion_tokens)) {
                return failure(ErrorCode::InvalidResponse, "Некорректные счётчики токенов в ответе сервера.");
            }
        }
        return response;
    } catch (const json::exception&) {
        return failure(ErrorCode::InvalidResponse, "Ответ сервера не соответствует формату текстового Chat Completions.");
    }
}

llm_core::Response CloudProvider::stream(const std::vector<llm_core::Message>& prompt,
                                         const llm_core::GenerationConfig& config,
                                         llm_core::StreamCallback callback) {
    using llm_core::ErrorCode;
    const auto& connection = pimpl_->config;
    const auto endpoint = parse_endpoint(connection.base_url);
    if (!endpoint || connection.model_name.empty()) {
        return failure(ErrorCode::InvalidConfiguration,
                       "Нужны MODEL_NAME и корректный BASE_URL с http:// или https://.");
    }
    if (!callback) return failure(ErrorCode::InvalidConfiguration, "Для стриминга нужен callback.");

    std::string body;
    if (const auto error = build_request_body(connection, prompt, config, true, body)) {
        llm_core::Response response;
        response.error = *error;
        return response;
    }

    httplib::Client client(endpoint->origin);
    if (!client.is_valid()) return failure(ErrorCode::InvalidConfiguration, "Не удалось создать HTTP-клиент для BASE_URL.");
    httplib::Headers headers;
    if (!connection.api_key.empty()) headers.emplace("Authorization", "Bearer " + connection.api_key);
    headers.emplace("Accept", "text/event-stream");
    auto stream = client.open_stream("POST", endpoint->path, {}, headers, body, "application/json");
    if (!stream.is_valid()) {
        return failure(ErrorCode::Network, "Не удалось открыть SSE-поток: " + httplib::to_string(stream.error));
    }
    if (stream.response->status != 200) {
        std::string error_body;
        char buffer[4096];
        for (;;) {
            const auto count = stream.read(buffer, sizeof(buffer));
            if (count <= 0) break;
            error_body.append(buffer, static_cast<std::size_t>(count));
        }
        std::string message = "Сервер вернул HTTP " + std::to_string(stream.response->status) + ".";
        const auto details = json::parse(error_body, nullptr, false);
        if (details.is_object() && details.contains("error") && details["error"].is_object() &&
            details["error"].contains("message") && details["error"]["message"].is_string()) {
            message += " " + details["error"]["message"].get<std::string>();
        }
        return failure(ErrorCode::Http, std::move(message), stream.response->status);
    }

    SseDecoder decoder(std::move(callback));
    char buffer[4096];
    while (!decoder.done() && !decoder.failed() && !decoder.cancelled()) {
        const auto count = stream.read(buffer, sizeof(buffer));
        if (count > 0) {
            decoder.feed(std::string_view(buffer, static_cast<std::size_t>(count)));
            continue;
        }
        if (count < 0 || stream.has_read_error()) {
            llm_core::Response response = failure(
                ErrorCode::Network, "Ошибка чтения SSE-потока: " + httplib::to_string(stream.get_read_error()));
            response.text = decoder.text();
            response.model_name = decoder.model().empty() ? connection.model_name : decoder.model();
            response.prompt_tokens = decoder.prompt_tokens();
            response.completion_tokens = decoder.completion_tokens();
            return response;
        }
        break;
    }
    decoder.finish();

    llm_core::Response response;
    response.text = decoder.text();
    response.model_name = decoder.model().empty() ? connection.model_name : decoder.model();
    response.prompt_tokens = decoder.prompt_tokens();
    response.completion_tokens = decoder.completion_tokens();
    if (decoder.cancelled()) {
        response.error = llm_core::Error{ErrorCode::Cancelled, "Стриминг отменён callback.", std::nullopt};
    } else if (decoder.failed()) {
        response.error = llm_core::Error{ErrorCode::InvalidResponse, decoder.error(), std::nullopt};
    } else if (!decoder.done()) {
        response.error = llm_core::Error{ErrorCode::InvalidResponse,
                                         "SSE-поток завершился без маркера [DONE].", std::nullopt};
    }
    return response;
}
std::string CloudProvider::get_provider_name() const { return "CloudProvider"; }
} // namespace llm_providers
