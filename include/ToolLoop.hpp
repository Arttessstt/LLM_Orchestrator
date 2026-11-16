#pragma once

#include "ToolRegistry.hpp"
#include "Types.hpp"
#include "IProvider.hpp"
#include <functional>
#include <string>

namespace llm_orchestrator {

struct ToolLoopOptions {
    llm_core::GenerationConfig generation;
    int max_model_requests = 10;
};

struct ToolLoopResult {
    llm_core::Response response;
    std::vector<llm_core::Message> history;
    std::size_t model_requests = 0;
};

[[nodiscard]] ToolLoopResult run_tool_turn(
    llm_core::IProvider& provider,
    const llm_tools::ToolRegistry& registry,
    const std::vector<llm_core::Message>& history,
    std::string user_text,
    ToolLoopOptions options = {});

[[nodiscard]] ToolLoopResult run_tool_turn_stream(
    llm_core::IProvider& provider,
    const llm_tools::ToolRegistry& registry,
    const std::vector<llm_core::Message>& history,
    std::string user_text,
    llm_core::StreamCallback on_text,
    ToolLoopOptions options = {},
    llm_core::StopCallback should_stop = {});

} // namespace llm_orchestrator
