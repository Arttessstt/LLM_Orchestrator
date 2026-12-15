#include "CloudProvider.hpp"
#include "httplib.h"
#include "json.hpp"
#include <charconv>
#include <cstdint>
#include <filesystem>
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

httplib::Client make_client(const std::string& origin) {
    httplib::Client client(origin);
#ifdef __linux__
    if (client.is_valid() && origin.starts_with("https://")) {
        // Встроенный LibreSSL может искать сертификаты под /usr/local.
        for (const auto* bundle : {"/etc/ssl/certs/ca-certificates.crt",
                                   "/etc/pki/tls/certs/ca-bundle.crt",
                                   "/etc/ssl/cert.pem"}) {
            std::error_code error;
            if (std::filesystem::is_regular_file(bundle, error)) {
                client.set_ca_cert_path(bundle);
                client.enable_system_ca(true);
                break;
            }
        }
    }
#endif
    return client;
}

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
    bool streaming,
    std::string& body) {
    using llm_core::ErrorCode;
    try {
        json request = {{"model", connection.model_name}, {"messages", json::array()}};
        if (streaming) request["stream"] = true;
        for (const auto& message : prompt) {
            if (message.role != llm_core::Role::System && message.role != llm_core::Role::User &&
                message.role != llm_core::Role::Assistant)
                return llm_core::Error{ErrorCode::InvalidConfiguration, "Неизвестная роль сообщения.", std::nullopt};
            const char* role = message.role == llm_core::Role::System ? "system" :
                               message.role == llm_core::Role::User ? "user" : "assistant";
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
            if (line.empty()) { if (!dispatch()) return false; }
            else if (line.starts_with("data:")) {
                auto value = line.substr(5);
                if (!value.empty() && value.front() == ' ') value.erase(0, 1);
                if (!event_.empty()) event_.push_back('\n');
                event_ += value;
            }
        }
        return !failed_ && !done_;
    }
    void finish() {
        if (!pending_.empty()) {
            auto line = std::move(pending_);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.starts_with("data:")) event_ += line.substr(5);
        }
        if (!event_.empty()) dispatch();
    }
    bool done() const { return done_; }
    bool failed() const { return failed_; }
    bool length_limit() const { return length_limit_; }
    const std::string& error() const { return error_; }
    const std::string& text() const { return text_; }
    const std::string& model() const { return model_; }
    int prompt_tokens() const { return prompt_tokens_; }
    int completion_tokens() const { return completion_tokens_; }
private:
    bool dispatch() {
        if (event_.empty()) return true;
        auto payload = std::move(event_);
        event_.clear();
        if (payload == "[DONE]") { done_ = true; return true; }
        const auto data = json::parse(payload, nullptr, false);
        if (!data.is_object() || data.is_discarded()) return fail("Некорректное SSE-событие: ожидался JSON-объект.");
        if (data.contains("error") && !data["error"].is_null()) {
            std::string message = "Сервер прислал ошибку в SSE-потоке.";
            if (data["error"].is_object() && data["error"].contains("message") &&
                data["error"]["message"].is_string())
                message = data["error"]["message"].get<std::string>();
            return fail(std::move(message));
        }
        if (data.contains("model") && data["model"].is_string()) model_ = data["model"].get<std::string>();
        if (data.contains("usage") && !data["usage"].is_null()) {
            if (!data["usage"].is_object() || !read_token_count(data["usage"], "prompt_tokens", prompt_tokens_) ||
                !read_token_count(data["usage"], "completion_tokens", completion_tokens_))
                return fail("Некорректные счётчики токенов в SSE-потоке.");
        }
        if (!data.contains("choices")) return true;
        const auto& choices = data["choices"];
        if (!choices.is_array() || choices.size() > 1) return fail("Некорректный массив choices в SSE-потоке.");
        if (choices.empty()) return true;
        const auto& choice = choices[0];
        if (!choice.is_object() || !choice.contains("delta") || !choice["delta"].is_object())
            return fail("Некорректный choice в SSE-потоке.");
        const auto& delta = choice["delta"];
        if (finish_reason_seen_ && delta.contains("role"))
            return fail("SSE содержит delta.role после finish_reason.");
        if (delta.contains("role") && (!delta["role"].is_string() || delta["role"] != "assistant"))
            return fail("delta.role должен быть assistant.");
        std::optional<std::string> reason;
        if (choice.contains("finish_reason") && !choice["finish_reason"].is_null()) {
            if (!choice["finish_reason"].is_string()) return fail("finish_reason должен быть строкой или null.");
            reason = choice["finish_reason"].get<std::string>();
            if (*reason != "stop" && *reason != "length") return fail("SSE завершился неподдерживаемым finish_reason.");
        }
        const bool has_text = delta.contains("content") && !delta["content"].is_null() &&
                              (!delta["content"].is_string() || !delta["content"].get_ref<const std::string&>().empty());
        if (finish_reason_seen_ && (has_text || (reason && *reason != finish_reason_)))
            return fail("SSE содержит данные или другую finish_reason после завершения choice.");
        if (delta.contains("content") && !delta["content"].is_null()) {
            if (!delta["content"].is_string()) return fail("choices[0].delta.content должен быть строкой.");
            const auto chunk = delta["content"].get<std::string>();
            text_ += chunk;
            if (!chunk.empty() && callback_) callback_(chunk);
        }
        if (reason && !finish_reason_seen_) {
            finish_reason_seen_ = true;
            finish_reason_ = *reason;
            if (*reason == "length") { failed_ = true; length_limit_ = true; error_ = "Ответ достиг ограничения длины."; }
        }
        return !failed_;
    }
    bool fail(std::string message) { failed_ = true; error_ = std::move(message); return false; }
    llm_core::StreamCallback callback_;
    std::string pending_, event_, text_, model_, error_;
    int prompt_tokens_ = 0, completion_tokens_ = 0;
    std::string finish_reason_;
    bool done_ = false, failed_ = false, length_limit_ = false, finish_reason_seen_ = false;
};
} // namespace

std::optional<llm_core::Error> validate_client_config(const llm_core::ClientConfig& config) {
    if (!parse_endpoint(config.base_url) || config.model_name.empty()) {
        return llm_core::Error{llm_core::ErrorCode::InvalidConfiguration,
                               "Нужны MODEL_NAME и корректный BASE_URL с http:// или https://.", std::nullopt};
    }
    return std::nullopt;
}

struct CloudProvider::Impl { llm_core::ClientConfig config; };

CloudProvider::CloudProvider(llm_core::ClientConfig config)
    : pimpl_(std::make_unique<Impl>(Impl{std::move(config)})) {}
CloudProvider::~CloudProvider() = default;

llm_core::Response CloudProvider::generate(const std::vector<llm_core::Message>& prompt) {
    using llm_core::ErrorCode;
    const auto& connection = pimpl_->config;
    if (const auto error = validate_client_config(connection)) {
        llm_core::Response response; response.error = *error; return response;
    }
    const auto endpoint = parse_endpoint(connection.base_url);
    std::string body;
    if (const auto error = build_request_body(connection, prompt, false, body)) {
        llm_core::Response response; response.error = *error; return response;
    }
    auto client = make_client(endpoint->origin);
    if (!client.is_valid()) return failure(ErrorCode::InvalidConfiguration, "Не удалось создать HTTP-клиент для BASE_URL.");
    if (!connection.api_key.empty()) client.set_bearer_token_auth(connection.api_key);
    const auto result = client.Post(endpoint->path, body, "application/json");
    if (!result) return failure(ErrorCode::Network, "Сбой HTTP-соединения: " + httplib::to_string(result.error()));
    if (result->status != 200) {
        std::string message = "Сервер вернул HTTP " + std::to_string(result->status) + ".";
        const auto details = json::parse(result->body, nullptr, false);
        if (details.is_object() && details.contains("error") && details["error"].is_object() &&
            details["error"].contains("message") && details["error"]["message"].is_string())
            message += " " + details["error"]["message"].get<std::string>();
        return failure(ErrorCode::Http, std::move(message), result->status);
    }
    try {
        const auto data = json::parse(result->body);
        const auto& choice = data.at("choices").at(0);
        const auto& message = choice.at("message");
        if (!message.is_object() || (message.contains("role") &&
            (!message["role"].is_string() || message["role"] != "assistant")))
            return failure(ErrorCode::InvalidResponse, "Некорректное текстовое сообщение assistant.");
        std::string reason;
        if (choice.contains("finish_reason") && !choice["finish_reason"].is_null()) {
            if (!choice["finish_reason"].is_string()) return failure(ErrorCode::InvalidResponse, "finish_reason должен быть строкой или null.");
            reason = choice["finish_reason"].get<std::string>();
            if (reason != "stop" && reason != "length") return failure(ErrorCode::InvalidResponse, "Ответ завершился неподдерживаемой причиной.");
        }
        if (!message.contains("content") || message["content"].is_null()) {
            if (reason != "length") return failure(ErrorCode::InvalidResponse, "Ответ assistant должен содержать текст.");
        } else if (!message["content"].is_string()) {
            return failure(ErrorCode::InvalidResponse, "content ответа assistant должен быть строкой.");
        }
        llm_core::Response response;
        if (message.contains("content") && message["content"].is_string()) response.text = message["content"].get<std::string>();
        response.model_name = data.value("model", connection.model_name);
        if (data.contains("usage") && !data["usage"].is_null()) {
            const auto& usage = data["usage"];
            if (!usage.is_object() || !read_token_count(usage, "prompt_tokens", response.prompt_tokens) ||
                !read_token_count(usage, "completion_tokens", response.completion_tokens))
                return failure(ErrorCode::InvalidResponse, "Некорректные счётчики токенов в ответе сервера.");
        }
        if (reason == "length")
            response.error = llm_core::Error{ErrorCode::LengthLimit, "Ответ достиг ограничения длины.", std::nullopt};
        return response;
    } catch (const json::exception&) {
        return failure(ErrorCode::InvalidResponse, "Ответ сервера не соответствует формату текстового Chat Completions.");
    }
}

llm_core::Response CloudProvider::stream(const std::vector<llm_core::Message>& prompt,
                                         llm_core::StreamCallback callback) {
    using llm_core::ErrorCode;
    const auto& connection = pimpl_->config;
    if (const auto error = validate_client_config(connection)) {
        llm_core::Response response; response.error = *error; return response;
    }
    const auto endpoint = parse_endpoint(connection.base_url);
    if (!callback) return failure(ErrorCode::InvalidConfiguration, "Для стриминга нужен callback.");
    std::string body;
    if (const auto error = build_request_body(connection, prompt, true, body)) {
        llm_core::Response response; response.error = *error; return response;
    }
    auto client = make_client(endpoint->origin);
    if (!client.is_valid()) return failure(ErrorCode::InvalidConfiguration, "Не удалось создать HTTP-клиент для BASE_URL.");
    httplib::Headers headers{{"Accept", "text/event-stream"}};
    if (!connection.api_key.empty()) headers.emplace("Authorization", "Bearer " + connection.api_key);
    auto stream = client.open_stream("POST", endpoint->path, {}, headers, body, "application/json");
    if (!stream.is_valid()) return failure(ErrorCode::Network, "Не удалось открыть SSE-поток: " + httplib::to_string(stream.error));
    if (stream.response->status != 200)
    {
        std::string message = "Сервер вернул HTTP " + std::to_string(stream.response->status) + ".";
        std::string error_body;
        char buffer[4096];
        for (;;) {
            const auto count = stream.read(buffer, sizeof(buffer));
            if (count <= 0) break;
            error_body.append(buffer, static_cast<std::size_t>(count));
        }
        const auto details = json::parse(error_body, nullptr, false);
        if (details.is_object() && details.contains("error") && details["error"].is_object() &&
            details["error"].contains("message") && details["error"]["message"].is_string())
            message += " " + details["error"]["message"].get<std::string>();
        return failure(ErrorCode::Http, std::move(message), stream.response->status);
    }

    SseDecoder decoder(std::move(callback));
    char buffer[4096];
    while (!decoder.done() && !decoder.failed()) {
        const auto count = stream.read(buffer, sizeof(buffer));
        if (count > 0) { decoder.feed(std::string_view(buffer, static_cast<std::size_t>(count))); continue; }
        if (count < 0 || stream.has_read_error()) {
            auto response = failure(ErrorCode::Network, "Ошибка чтения SSE-потока: " + httplib::to_string(stream.get_read_error()));
            response.text = decoder.text();
            response.model_name = decoder.model().empty() ? connection.model_name : decoder.model();
            return response;
        }
        break;
    }
    if (!decoder.done() && !decoder.failed()) decoder.finish();
    llm_core::Response response;
    response.text = decoder.text();
    response.model_name = decoder.model().empty() ? connection.model_name : decoder.model();
    response.prompt_tokens = decoder.prompt_tokens();
    response.completion_tokens = decoder.completion_tokens();
    if (decoder.length_limit()) response.error = llm_core::Error{ErrorCode::LengthLimit, decoder.error(), std::nullopt};
    else if (decoder.failed()) response.error = llm_core::Error{ErrorCode::InvalidResponse, decoder.error(), std::nullopt};
    else if (!decoder.done()) response.error = llm_core::Error{ErrorCode::InvalidResponse, "SSE-поток завершился без маркера [DONE].", std::nullopt};
    return response;
}
} // namespace llm_providers
