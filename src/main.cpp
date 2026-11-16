#include "CloudProvider.hpp"
#include "ConfigLoader.hpp"
#include "Dialogue.hpp"
#include "OrderCalculation.hpp"
#include "ProfileConfig.hpp"
#include "ToolRegistry.hpp"
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#endif

int main(int argc, char* argv[]) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    bool tools_mode = false;
    bool demo_order = false;
    std::optional<std::filesystem::path> profiles_path;
    std::optional<std::filesystem::path> env_argument;
    const auto usage = [] {
        std::cerr << "Использование: LLM_Orchestrator [--tools] [--demo-order] [путь-к-.env] | "
                     "LLM_Orchestrator [--tools] [--demo-order] --profiles <путь>\n";
    };
    for (int i = 1; i < argc; ++i) {
        const std::string argument(argv[i]);
        if (argument == "--tools") {
            if (tools_mode) { usage(); return 1; }
            tools_mode = true;
        } else if (argument == "--demo-order") {
            if (demo_order) { usage(); return 1; }
            demo_order = true;
        } else if (argument == "--profiles") {
            if (profiles_path || i + 1 >= argc || std::string(argv[i + 1]).empty() ||
                std::string(argv[i + 1]).starts_with("--")) {
                usage(); return 1;
            }
            profiles_path = std::filesystem::path(argv[++i]);
        } else if (argument.starts_with("--")) {
            usage(); return 1;
        } else {
            if (env_argument) { usage(); return 1; }
            env_argument = std::filesystem::path(argument);
        }
    }
    if ((demo_order && !tools_mode) || (profiles_path && env_argument)) {
        usage();
        return 1;
    }
    if (profiles_path) {
        auto loaded = llm_console::load_profile_catalog_file(*profiles_path);
        if (!loaded.ok()) {
            std::cerr << "Ошибка [" << llm_core::error_code_name(loaded.error->code) << "]\n";
            return 1;
        }
        llm_core::GenerationConfig generation;
        generation.temperature = 0.5f;
        if (tools_mode) {
            llm_tools::ToolRegistry registry;
            if (demo_order) llm_demo::register_order_calculation(registry);
            llm_orchestrator::ToolLoopOptions options;
            options.generation = generation;
            return llm_console::run_profile_tool_dialogue(loaded.catalog, registry, options,
                                                         std::cin, std::cout, std::cerr);
        }
        return llm_console::run_profile_dialogue(loaded.catalog, generation,
                                                std::cin, std::cout, std::cerr);
    }

    std::filesystem::path env_path = env_argument.value_or(std::filesystem::path(".env"));
    if (!env_argument) {
        std::error_code error;
        if (!std::filesystem::exists(env_path, error) && !error) env_path = "../.env";
    }
    auto loaded = llm_console::load_config_file(env_path);
    if (!loaded.ok()) {
        llm_console::print_error(std::cerr, *loaded.error);
        return 1;
    }
    llm_providers::CloudProvider provider(loaded.config.client);
    loaded.config.generation.temperature = 0.5f;
    std::cout << "Сервер: " << loaded.config.client.base_url
              << "\nМодель: " << loaded.config.client.model_name << "\n\n";
    if (tools_mode) {
        llm_tools::ToolRegistry registry;
        if (demo_order) llm_demo::register_order_calculation(registry);
        std::cout << "Зарегистрировано инструментов: " << registry.size() << ".\n";
        llm_orchestrator::ToolLoopOptions options;
        options.generation = loaded.config.generation;
        return llm_console::run_tool_dialogue(provider, registry, options,
                                             std::cin, std::cout, std::cerr);
    }
    return llm_console::run_dialogue(provider, loaded.config.generation,
                                    std::cin, std::cout, std::cerr);
}
