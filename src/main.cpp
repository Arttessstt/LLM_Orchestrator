#include "CloudProvider.hpp"
#include "ConfigLoader.hpp"
#include "Dialogue.hpp"
#include <filesystem>
#include <iostream>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#endif

int main(int argc, char* argv[]) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    if (argc > 2) {
        std::cerr << "Использование: LLM_Orchestrator [путь-к-.env]\n";
        return 1;
    }
    std::filesystem::path env_path = argc == 2 ? argv[1] : ".env";
    if (argc == 1) {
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
    return llm_console::run_dialogue(provider, loaded.config.generation,
                                    std::cin, std::cout, std::cerr);
}
