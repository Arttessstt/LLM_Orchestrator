#pragma once
#include "CloudProvider.hpp"
#include <iosfwd>

namespace llm_console {
void print_error(std::ostream& output, const llm_core::Error& error);
int run_dialogue(llm_providers::CloudProvider& provider,
                 std::istream& input, std::ostream& output, std::ostream& errors);
} // namespace llm_console
