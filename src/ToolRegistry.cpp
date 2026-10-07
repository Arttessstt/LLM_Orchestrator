#include "ToolRegistry.hpp"

#include <algorithm>

namespace llm_tools {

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

} // namespace llm_tools
