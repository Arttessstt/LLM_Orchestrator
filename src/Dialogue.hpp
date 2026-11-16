#pragma once
#include "IProvider.hpp"
#include "ProfileConfig.hpp"
#include "ToolLoop.hpp"
#include <iosfwd>

namespace llm_console {
void print_error(std::ostream& output, const llm_core::Error& error);
int run_dialogue(llm_core::IProvider& provider, const llm_core::GenerationConfig& config,
                 std::istream& input, std::ostream& output, std::ostream& errors);
int run_tool_dialogue(llm_core::IProvider& provider,
                      const llm_tools::ToolRegistry& registry,
                      const llm_orchestrator::ToolLoopOptions& options,
                      std::istream& input, std::ostream& output, std::ostream& errors);
int run_profile_dialogue(const ProfileCatalog& catalog,
                         const llm_core::GenerationConfig& config,
                         std::istream& input, std::ostream& output, std::ostream& errors,
                         EnvLookup env_lookup = {});
int run_profile_tool_dialogue(const ProfileCatalog& catalog,
                              const llm_tools::ToolRegistry& registry,
                              const llm_orchestrator::ToolLoopOptions& options,
                              std::istream& input, std::ostream& output, std::ostream& errors,
                              EnvLookup env_lookup = {});
} // namespace llm_console
