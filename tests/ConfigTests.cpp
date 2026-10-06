#include "ConfigLoader.hpp"
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void expect_error(const std::string& text) {
    std::istringstream input(text);
    const auto result = llm_console::load_config(input);
    require(!result.ok() && result.error->code == llm_core::ErrorCode::InvalidConfiguration,
            "Expected configuration error");
    require(result.error->message.find("secret") == std::string::npos, "Error exposed a value");
}
}

int main(int argc, char* argv[]) {
    try {
        std::istringstream input("\xEF\xBB\xBF# comments\r\n"
            " API_KEY = 'key=with#hash' # note\r\n"
            "export BASE_URL = \"http://localhost:11434/v1/\"\r\n"
            "MODEL_NAME=old\r\nMODEL_NAME=qwen3:8b-tools # note\r\n"
            "REASONING_EFFORT=none\r\nUNRELATED=value\r\n");
        const auto config = llm_console::load_config(input);
        require(config.ok(), "Valid config rejected");
        require(config.config.client.api_key == "key=with#hash", "Quoted API key corrupted");
        require(config.config.client.base_url == "http://localhost:11434/v1/", "URL corrupted");
        require(config.config.client.model_name == "qwen3:8b-tools", "Comment/duplicate handling failed");
        require(config.config.generation.reasoning_effort == "none", "Reasoning missing");

        std::istringstream local("BASE_URL=http://localhost:11434\nMODEL_NAME=test\nREASONING_EFFORT=\n");
        const auto minimal = llm_console::load_config(local);
        require(minimal.ok() && minimal.config.client.api_key.empty(), "Local key must be optional");
        require(!minimal.config.generation.reasoning_effort, "Blank reasoning must be omitted");

        expect_error("");
        expect_error("BASE_URL=http://localhost\n");
        expect_error("MODEL_NAME=test\n");
        expect_error("API_KEY=secret\nBASE_URL=\nMODEL_NAME=test\n");
        expect_error("API_KEY=\"secret\nBASE_URL=http://localhost\nMODEL_NAME=test\n");
        expect_error("API_KEY='secret' garbage\n");
        expect_error("secret-without-equals\n");
        expect_error("=secret\n");
        std::istringstream failed("BASE_URL=http://localhost\nMODEL_NAME=test\n");
        failed.setstate(std::ios::badbit);
        require(!llm_console::load_config(failed).ok(), "Read failure accepted");
        if (argc == 2) require(llm_console::load_config_file(argv[1]).ok(), ".env.example rejected");
        std::cout << "Config tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
