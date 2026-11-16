#pragma once
#include <optional>
#include <string>
#include <string_view>

namespace llm_core {
enum class ErrorCode { InvalidConfiguration, Network, Http, InvalidResponse, Cancelled, ToolRoundLimit };

struct Error {
    ErrorCode code;
    std::string message;
    std::optional<int> http_status;
};

inline std::string_view error_code_name(ErrorCode code) noexcept {
    switch (code) {
    case ErrorCode::InvalidConfiguration: return "configuration";
    case ErrorCode::Network: return "network";
    case ErrorCode::Http: return "http";
    case ErrorCode::InvalidResponse: return "response_format";
    case ErrorCode::Cancelled: return "cancelled";
    case ErrorCode::ToolRoundLimit: return "tool_round_limit";
    }
    return "unknown";
}
} // namespace llm_core
