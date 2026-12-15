#include "CloudProvider.hpp"
#include <ConfigLoader.hpp>
#include "Dialogue.hpp"
#include <filesystem>
#include <iostream>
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
    std::filesystem::path env_path = ".env";
    const auto usage = [] {
        std::cerr << "Использование: LLM_Orchestrator [путь-к-.env]\n";
    };
    for (int i = 1; i < argc; ++i) {
        const std::string argument(argv[i]);
        if (argument.starts_with("--")) {
            usage(); return 1;
        } else {
            if (i != 1) { usage(); return 1; }
            env_path = argument;
        }
    }
    if (argc == 1) {
        std::error_code error;
        if (!std::filesystem::exists(env_path, error) && !error) env_path = "../.env";
    }
    auto loaded = llm_core::load_config_file(env_path);
    if (!loaded.ok()) {
        llm_console::print_error(std::cerr, *loaded.error);
        return 1;
    }
    llm_providers::CloudProvider provider(loaded.config);
    std::cout << "Сервер: " << loaded.config.base_url
              << "\nМодель: " << loaded.config.model_name << "\n\n";
    return llm_console::run_dialogue(provider,
                                    std::cin, std::cout, std::cerr);
}
