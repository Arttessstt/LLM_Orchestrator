#include <ConfigLoader.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <chrono>

namespace {
std::filesystem::path temp_dir;
std::filesystem::path temp_path;
bool temp_created = false;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
void write_config(const std::string& text) {
    std::ofstream output(temp_path);
    require(output.is_open(), "Could not create temporary config");
    output << text;
    output.close();
    require(!output.fail(), "Could not write temporary config");
}

void cleanup() noexcept {
    if (!temp_created) return;
    std::error_code error;
    std::filesystem::remove_all(temp_dir, error);
    temp_created = false;
}

void expect_error(const std::string& text) {
    write_config(text);
    const auto result = llm_core::load_config_file(temp_path);
    require(!result.ok() && result.error->code == llm_core::ErrorCode::InvalidConfiguration,
            "Expected configuration error");
    require(result.error->message.find("secret") == std::string::npos, "Error exposed a value");
}
}

int main(int argc, char* argv[]) {
    try {
        const auto unique_id = std::chrono::steady_clock::now().time_since_epoch().count();
        temp_dir = std::filesystem::temp_directory_path() /
                   ("orchestrator-config-test-" + std::to_string(unique_id));
        require(std::filesystem::create_directory(temp_dir), "Could not create temporary test directory");
        temp_created = true;
        temp_path = temp_dir / "config.env";
        write_config("\xEF\xBB\xBF# comments\r\n"
            " API_KEY = 'key=with#hash' # note\r\n"
            "export BASE_URL = \"http://localhost:11434/v1/\"\r\n"
            "MODEL_NAME=old\r\nMODEL_NAME=qwen3:8b-tools # note\r\n"
            "REASONING_EFFORT=none\r\nUNRELATED=value\r\n");
        const auto config = llm_core::load_config_file(temp_path);
        require(config.ok(), "Valid config rejected");
        require(config.config.api_key == "key=with#hash", "Quoted API key corrupted");
        require(config.config.base_url == "http://localhost:11434/v1/", "URL corrupted");
        require(config.config.model_name == "qwen3:8b-tools", "Comment/duplicate handling failed");

        write_config("BASE_URL=http://localhost:11434\nMODEL_NAME=test\nREASONING_EFFORT=\n");
        const auto minimal = llm_core::load_config_file(temp_path);
        require(minimal.ok() && minimal.config.api_key.empty(), "Local key must be optional");
        write_config("BASE_URL=http://localhost:11434\nMODEL_NAME=test\nAPI_KEY=\n");
        const auto empty_key = llm_core::load_config_file(temp_path);
        require(empty_key.ok() && empty_key.config.api_key.empty(), "Empty API key must be optional");

        expect_error("");
        expect_error("BASE_URL=http://localhost\n");
        expect_error("MODEL_NAME=test\n");
        expect_error("API_KEY=secret\nBASE_URL=\nMODEL_NAME=test\n");
        expect_error("API_KEY=\"secret\nBASE_URL=http://localhost\nMODEL_NAME=test\n");
        expect_error("API_KEY='secret' garbage\n");
        expect_error("secret-without-equals\n");
        expect_error("=secret\n");
        write_config("BASE_URL=http://localhost\nMODEL_NAME=test\nAPI_KEY=secret\n");
        const auto from_file = llm_core::load_config_file(temp_path);
        require(from_file.ok() && from_file.config.api_key == "secret", "Explicit file path rejected");
        cleanup();
        require(!llm_core::load_config_file(temp_path).ok(), "Missing file accepted");
        if (argc == 2) require(llm_core::load_config_file(argv[1]).ok(), ".env.example rejected");
        std::cout << "Config tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        cleanup();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
