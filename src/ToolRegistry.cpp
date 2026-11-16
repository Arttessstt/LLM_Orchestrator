#include "ToolRegistry.hpp"

#include <algorithm>

namespace llm_tools {
namespace {

std::string error_content(const std::string& code, const std::string& message) {
    try {
        return Json{{"ok", false}, {"error", {{"code", code}, {"message", message}}}}.dump();
    } catch (...) {
        return Json{{"ok", false}, {"error", {{"code", code}, {"message", "Tool error."}}}}.dump();
    }
}

ToolRegistry::ToolInvocationResult failed(std::string code, std::string message,
                                         bool execution_failed = false) {
    return {error_content(code, message), execution_failed};
}

} // namespace

void ToolRegistry::add_definition(std::string name, std::string description, Json parameters, Invoker invoke) {
    if (name.empty()) throw std::invalid_argument("Tool name cannot be empty");
    if (std::any_of(definitions_.begin(), definitions_.end(), [&](const Definition& item) { return item.name == name; }))
        throw std::invalid_argument("Duplicate tool name: " + name);
    definitions_.push_back({std::move(name), std::move(description), std::move(parameters), std::move(invoke)});
}

Json ToolRegistry::definitions() const {
    Json result = Json::array();
    for (const auto& tool : definitions_) {
        result.push_back({{"type", "function"}, {"function", {
            {"name", tool.name}, {"description", tool.description}, {"parameters", tool.parameters}
        }}});
    }
    return result;
}

Json ToolRegistry::invoke(std::string_view name, const Json& arguments) const {
    const auto found = std::find_if(definitions_.begin(), definitions_.end(), [&](const Definition& item) {
        return item.name == name;
    });
    if (found == definitions_.end()) throw std::out_of_range("Unknown tool: " + std::string(name));
    return found->invoke(arguments);
}

ToolRegistry::ToolInvocationResult ToolRegistry::invoke_for_model(
    std::string_view name, std::string_view arguments_json) const {
    const auto found = std::find_if(definitions_.begin(), definitions_.end(), [&](const Definition& item) {
        return item.name == name;
    });
    if (found == definitions_.end()) return failed("unknown_tool", "No registered tool has this name.");

    Json arguments;
    try {
        arguments = Json::parse(arguments_json);
    } catch (const Json::exception&) {
        return failed("invalid_json", "Tool arguments are not valid JSON.");
    }
    if (!arguments.is_object()) return failed("invalid_arguments", "Tool arguments must be a JSON object.");

    Json result;
    try {
        result = found->invoke(arguments);
    } catch (const detail::ArgumentParseError& error) {
        return failed("invalid_arguments", error.what());
    } catch (...) {
        return failed("execution_error", "Tool execution failed.", true);
    }

    try {
        return {Json{{"ok", true}, {"result", std::move(result)}}.dump(), false};
    } catch (...) {
        return failed("execution_error", "Tool execution failed.", true);
    }
}

} // namespace llm_tools
