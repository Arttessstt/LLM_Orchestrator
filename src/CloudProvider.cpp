#include "CloudProvider.hpp"
#include "httplib.h"
#include "json.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <regex>
#include <set>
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
    if (!config.tools.is_array()) {
        return llm_core::Error{ErrorCode::InvalidConfiguration, "tools должен быть JSON-массивом.", std::nullopt};
    }
    std::set<std::string> tool_names;
    for (const auto& tool : config.tools) {
        if (!tool.is_object() || !tool.contains("type") || !tool["type"].is_string() || tool["type"] != "function" ||
            !tool.contains("function") || !tool["function"].is_object()) {
            return llm_core::Error{ErrorCode::InvalidConfiguration, "Некорректное описание инструмента.", std::nullopt};
        }
        const auto& function = tool["function"];
        if (!function.contains("name") || !function["name"].is_string() || function["name"].get_ref<const std::string&>().empty() ||
            (function.contains("description") && !function["description"].is_string()) ||
            !function.contains("parameters") || !function["parameters"].is_object() ||
            !tool_names.insert(function["name"].get<std::string>()).second) {
            return llm_core::Error{ErrorCode::InvalidConfiguration, "Некорректное описание инструмента.", std::nullopt};
        }
    }

    for (std::size_t i = 0; i < prompt.size(); ++i) {
        const auto& message = prompt[i];
        if (message.role == llm_core::Role::System || message.role == llm_core::Role::User) {
            if (!message.content || !message.tool_calls.empty() || message.tool_call_id) {
                return llm_core::Error{ErrorCode::InvalidConfiguration, "Некорректная история сообщений.", std::nullopt};
            }
        } else if (message.role == llm_core::Role::Assistant) {
            if (message.tool_call_id || (message.tool_calls.empty() && !message.content)) {
                return llm_core::Error{ErrorCode::InvalidConfiguration, "Некорректное сообщение assistant.", std::nullopt};
            }
            std::set<std::string> call_ids;
            for (const auto& call : message.tool_calls) {
                if (call.id.empty() || call.name.empty() || !call_ids.insert(call.id).second) {
                    return llm_core::Error{ErrorCode::InvalidConfiguration, "Некорректные вызовы инструмента в истории.", std::nullopt};
                }
            }
            if (!message.tool_calls.empty()) {
                if (i + message.tool_calls.size() >= prompt.size()) {
                    return llm_core::Error{ErrorCode::InvalidConfiguration, "История содержит незавершённую пачку вызовов.", std::nullopt};
                }
                for (std::size_t call_index = 0; call_index < message.tool_calls.size(); ++call_index) {
                    const auto& result = prompt[i + call_index + 1];
                    if (result.role != llm_core::Role::Tool || !result.content || !result.tool_calls.empty() ||
                        !result.tool_call_id || result.tool_call_id->empty() ||
                        *result.tool_call_id != message.tool_calls[call_index].id) {
                        return llm_core::Error{ErrorCode::InvalidConfiguration, "История содержит несвязанный результат инструмента.", std::nullopt};
                    }
                }
                i += message.tool_calls.size();
            }
        } else {
            return llm_core::Error{ErrorCode::InvalidConfiguration, "Сообщение tool не связано с assistant-вызовом.", std::nullopt};
        }
    }

    const bool has_tool_history = std::any_of(prompt.begin(), prompt.end(), [](const llm_core::Message& message) {
        return message.role == llm_core::Role::Tool || !message.tool_calls.empty() || message.tool_call_id.has_value();
    });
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
        if (!config.tools.empty()) request["tools"] = config.tools;
        for (const auto& message : prompt) {
            const char* role = nullptr;
            switch (message.role) {
            case llm_core::Role::System: role = "system"; break;
            case llm_core::Role::User: role = "user"; break;
            case llm_core::Role::Assistant: role = "assistant"; break;
            case llm_core::Role::Tool: role = "tool"; break;
            }
            if (!role) return llm_core::Error{ErrorCode::InvalidConfiguration,
                                              "Неизвестная роль сообщения.", std::nullopt};
            json wire_message = {{"role", role}};
            if (message.content) wire_message["content"] = *message.content;
            else if (message.role == llm_core::Role::Assistant) wire_message["content"] = nullptr;
            if (message.role == llm_core::Role::Assistant && !message.tool_calls.empty()) {
                wire_message["tool_calls"] = json::array();
                for (const auto& call : message.tool_calls) {
                    wire_message["tool_calls"].push_back({{"id", call.id}, {"type", "function"},
                        {"function", {{"name", call.name}, {"arguments", call.arguments_json}}}});
                }
            }
            if (message.role == llm_core::Role::Tool) wire_message["tool_call_id"] = *message.tool_call_id;
            request["messages"].push_back(std::move(wire_message));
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
    explicit SseDecoder(llm_core::StreamCallback callback, llm_core::StopCallback should_stop)
        : callback_(std::move(callback)), should_stop_(std::move(should_stop)) {}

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
    const std::vector<llm_core::ToolCall>& tool_calls() const { return completed_calls_; }
    bool poll_stop() {
        if (should_stop_ && should_stop_()) cancelled_ = true;
        return cancelled_;
    }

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
        if (should_stop_ && should_stop_()) { cancelled_ = true; return false; }
        const auto payload = std::move(event_data_);
        event_data_.clear();
        if (payload == "[DONE]") {
            if (!calls_.empty() && (!finish_reason_seen_ || finish_reason_ != "tool_calls" || !complete_calls()))
                return fail("Незавершённая или некорректная пачка tool_calls в SSE.");
            if (calls_.empty() && finish_reason_ == "tool_calls")
                return fail("finish_reason=tool_calls без вызовов.");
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
        if (choices.size() != 1) return fail("SSE должен содержать ровно один choice.");
        const auto& choice = choices[0];
        if (!choice.is_object()) return fail("Некорректный choice в SSE-потоке.");
        if (choice.contains("index") && (!choice["index"].is_number_integer() || choice["index"] != 0))
            return fail("Поддерживается только choice с index 0.");
        if (!choice.contains("delta") || !choice["delta"].is_object()) {
            return fail("В SSE-событии отсутствует объект choices[0].delta.");
        }
        std::optional<std::string> reason;
        if (choice.contains("finish_reason") && !choice["finish_reason"].is_null()) {
            if (!choice["finish_reason"].is_string()) return fail("finish_reason должен быть строкой или null.");
            reason = choice["finish_reason"].get<std::string>();
        }
        if (finish_reason_seen_ && reason && *reason != finish_reason_) return fail("finish_reason изменился после завершения choice.");
        if (reason && *reason != "stop" && *reason != "tool_calls") return fail("SSE завершился неподдерживаемым finish_reason.");
        const auto& delta = choice["delta"];
        if (delta.contains("role") && (!delta["role"].is_string() || delta["role"] != "assistant"))
            return fail("delta.role должен быть assistant.");
        if (finish_reason_seen_ && delta.contains("role")) return fail("SSE содержит delta.role после finish_reason.");
        bool has_call_data = false;
        if (delta.contains("tool_calls")) {
            if (!delta["tool_calls"].is_array()) return fail("delta.tool_calls должен быть массивом.");
            has_call_data = !delta["tool_calls"].empty();
        }
        const bool has_text = delta.contains("content") && !delta["content"].is_null() &&
                              (!delta["content"].is_string() || !delta["content"].get_ref<const std::string&>().empty());
        if (finish_reason_seen_ && (has_call_data || has_text)) return fail("SSE содержит данные после finish_reason.");
        if (has_call_data) {
            for (const auto& call : delta["tool_calls"]) if (!merge_call(call)) return false;
        }
        if (!delta.contains("content") || delta["content"].is_null()) {
            if (reason) { finish_reason_seen_ = true; finish_reason_ = *reason; }
            return true;
        }
        if (!delta["content"].is_string()) return fail("choices[0].delta.content должен быть строкой.");
        const auto chunk = delta["content"].get<std::string>();
        if (!chunk.empty()) {
            text_ += chunk;
            if (callback_ && !callback_(chunk)) {
                cancelled_ = true;
                return false;
            }
        }
        if (reason) { finish_reason_seen_ = true; finish_reason_ = *reason; }
        return true;
    }

    struct PendingCall {
        std::optional<std::string> id, type, name;
        std::string arguments;
        bool arguments_seen = false;
    };

    bool merge_call(const json& call) {
        if (!call.is_object() || !call.contains("index") || !call["index"].is_number_integer())
            return fail("Некорректный индекс tool call.");
        if (!call["index"].is_number_unsigned() && call["index"].get<std::int64_t>() < 0)
            return fail("Индекс tool call не может быть отрицательным.");
        const auto index = call["index"].get<std::uint64_t>();
        auto& pending = calls_[index];
        auto metadata = [&](const char* key, std::optional<std::string>& target) {
            if (!call.contains(key)) return true;
            if (!call[key].is_string()) return false;
            auto value = call[key].get<std::string>();
            if (target && *target != value) return false;
            target = std::move(value);
            return true;
        };
        if (!metadata("id", pending.id)) return fail("ID tool call отсутствует, имеет неверный тип или конфликтует.");
        if (!metadata("type", pending.type)) return fail("type tool call имеет неверный тип или конфликтует.");
        if (call.contains("function")) {
            if (!call["function"].is_object()) return fail("function tool call должен быть объектом.");
            const auto& function = call["function"];
            if (function.contains("name")) {
                if (!function["name"].is_string()) return fail("Имя tool call должно быть строкой.");
                const auto value = function["name"].get<std::string>();
                if (pending.name && *pending.name != value) return fail("Имя tool call конфликтует между фрагментами.");
                pending.name = value;
            }
            if (function.contains("arguments")) {
                if (!function["arguments"].is_string()) return fail("Фрагмент arguments должен быть строкой.");
                pending.arguments_seen = true;
                pending.arguments += function["arguments"].get<std::string>();
            }
        }
        return true;
    }

    bool complete_calls() {
        completed_calls_.clear();
        std::set<std::string> ids;
        for (const auto& [index, call] : calls_) {
            (void)index;
            if (!call.id || call.id->empty() || !call.name || call.name->empty() ||
                call.type != std::optional<std::string>("function") || !call.arguments_seen ||
                !ids.insert(*call.id).second) return false;
            completed_calls_.push_back({*call.id, *call.name, call.arguments});
        }
        return true;
    }

    bool fail(std::string message) {
        failed_ = true;
        error_ = std::move(message);
        return false;
    }

    llm_core::StreamCallback callback_;
    llm_core::StopCallback should_stop_;
    std::string pending_;
    std::string event_data_;
    std::string text_;
    std::string model_;
    std::string error_;
    int prompt_tokens_ = 0;
    int completion_tokens_ = 0;
    std::map<std::uint64_t, PendingCall> calls_;
    std::vector<llm_core::ToolCall> completed_calls_;
    std::string finish_reason_;
    bool finish_reason_seen_ = false;
    bool done_ = false;
    bool failed_ = false;
    bool cancelled_ = false;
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

llm_core::Response CloudProvider::generate(const std::vector<llm_core::Message>& prompt,
                                          const llm_core::GenerationConfig& config) {
    using llm_core::ErrorCode;
    const auto& connection = pimpl_->config;
    if (const auto error = validate_client_config(connection)) {
        llm_core::Response response; response.error = *error; return response;
    }
    const auto endpoint = parse_endpoint(connection.base_url);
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
        if (!message.is_object() || (message.contains("role") &&
            (!message["role"].is_string() || message["role"] != "assistant")) || message.contains("tool_call_id")) {
            return failure(ErrorCode::InvalidResponse, "Некорректное сообщение assistant в ответе сервера.");
        }
        std::optional<std::string> content;
        if (message.contains("content") && !message["content"].is_null()) {
            if (!message["content"].is_string()) {
                return failure(ErrorCode::InvalidResponse, "content ответа assistant должен быть строкой или null.");
            }
            content = message["content"].get<std::string>();
        }

        std::vector<llm_core::ToolCall> calls;
        if (message.contains("tool_calls")) {
            if (!message["tool_calls"].is_array()) {
                return failure(ErrorCode::InvalidResponse, "tool_calls ответа assistant должен быть массивом.");
            }
            std::set<std::string> ids;
            for (const auto& call : message["tool_calls"]) {
                if (!call.is_object() || !call.contains("type") || call["type"] != "function" ||
                    !call.contains("id") || !call["id"].is_string() || call["id"].get_ref<const std::string&>().empty() ||
                    !ids.insert(call["id"].get<std::string>()).second || !call.contains("function") ||
                    !call["function"].is_object()) {
                    return failure(ErrorCode::InvalidResponse, "Некорректный элемент tool_calls в ответе сервера.");
                }
                const auto& function = call["function"];
                if (!function.contains("name") || !function["name"].is_string() ||
                    function["name"].get_ref<const std::string&>().empty() ||
                    !function.contains("arguments") || !function["arguments"].is_string()) {
                    return failure(ErrorCode::InvalidResponse, "Некорректная функция в tool_calls ответа сервера.");
                }
                calls.push_back({call["id"].get<std::string>(), function["name"].get<std::string>(),
                                 function["arguments"].get<std::string>()});
            }
        }
        if (calls.empty() && !content) {
            return failure(ErrorCode::InvalidResponse, "Ответ assistant без вызовов должен содержать строковый content.");
        }

        llm_core::Response response;
        response.text = content.value_or("");
        response.model_name = data.value("model", connection.model_name);
        if (data.contains("usage") && !data.at("usage").is_null()) {
            const auto& usage = data.at("usage");
            if (!usage.is_object() || !read_token_count(usage, "prompt_tokens", response.prompt_tokens) ||
                !read_token_count(usage, "completion_tokens", response.completion_tokens)) {
                return failure(ErrorCode::InvalidResponse, "Некорректные счётчики токенов в ответе сервера.");
            }
        }
        response.assistant_message = llm_core::Message{llm_core::Role::Assistant, std::move(content),
                                                       std::move(calls), std::nullopt};
        return response;
    } catch (const json::exception&) {
        return failure(ErrorCode::InvalidResponse, "Ответ сервера не соответствует формату текстового Chat Completions.");
    }
}

llm_core::Response CloudProvider::stream(const std::vector<llm_core::Message>& prompt,
                                         const llm_core::GenerationConfig& config,
                                         llm_core::StreamCallback callback,
                                         llm_core::StopCallback should_stop) {
    using llm_core::ErrorCode;
    const auto& connection = pimpl_->config;
    if (const auto error = validate_client_config(connection)) {
        llm_core::Response response; response.error = *error; return response;
    }
    const auto endpoint = parse_endpoint(connection.base_url);
    if (!callback) return failure(ErrorCode::InvalidConfiguration, "Для стриминга нужен callback.");
    if (should_stop && should_stop()) return failure(ErrorCode::Cancelled, "Стриминг отменён до запроса.");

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
            if (should_stop && should_stop()) return failure(ErrorCode::Cancelled, "Стриминг отменён.");
            const auto count = stream.read(buffer, sizeof(buffer));
            if (should_stop && should_stop()) return failure(ErrorCode::Cancelled, "Стриминг отменён.");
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

    SseDecoder decoder(std::move(callback), std::move(should_stop));
    char buffer[4096];
    while (!decoder.done() && !decoder.failed() && !decoder.cancelled()) {
        if (decoder.poll_stop()) break;
        const auto count = stream.read(buffer, sizeof(buffer));
        if (decoder.poll_stop()) break;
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
    } else {
        response.assistant_message = llm_core::Message{llm_core::Role::Assistant, response.text,
                                                        decoder.tool_calls(), std::nullopt};
    }
    return response;
}
std::string CloudProvider::get_provider_name() const { return "CloudProvider"; }
} // namespace llm_providers
