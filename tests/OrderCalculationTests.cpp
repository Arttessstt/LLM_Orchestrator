#include "Dialogue.hpp"
#include "OrderCalculation.hpp"

#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using llm_demo::OrderArguments;
using llm_demo::OrderItem;
using llm_demo::ShippingAddress;
using Json = llm_tools::Json;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

OrderArguments order(std::vector<OrderItem> items = {{"BOOK-1", 2, 2499}},
                    std::int64_t shipping_fee = 500,
                    std::optional<std::int64_t> discount = 10) {
    return {std::move(items), {"Moscow", "101000"}, shipping_fee, discount};
}

void examples_and_rounding() {
    const auto example = llm_demo::calculate_order(order());
    require(example.receipt && !example.error, "Expected a successful receipt");
    require(example.receipt->subtotal_kopecks == 4998 && example.receipt->discount_kopecks == 500 &&
            example.receipt->total_kopecks == 4998, "T07 example calculation is wrong");
    require(example.receipt->items.size() == 1 && example.receipt->items[0].line_total_kopecks == 4998 &&
            example.receipt->currency == "RUB", "Receipt fields are wrong");
    const auto contract_example = llm_demo::calculate_order(order({{"x", 1, 5997}}, 500, 10));
    require(contract_example.receipt && contract_example.receipt->discount_kopecks == 600 &&
            contract_example.receipt->total_kopecks == 5897, "Second T07 calculation example is wrong");

    const auto half_up = llm_demo::calculate_order(order({{"x", 1, 105}}, 0, 10));
    require(half_up.receipt && half_up.receipt->discount_kopecks == 11 &&
            half_up.receipt->total_kopecks == 94, "Half-kopeck must round up");
    for (const auto discount : {std::optional<std::int64_t>{}, std::optional<std::int64_t>{0}}) {
        const auto no_discount = llm_demo::calculate_order(order({{"x", 1, 105}}, 12, discount));
        require(no_discount.receipt && no_discount.receipt->discount_kopecks == 0 &&
                no_discount.receipt->total_kopecks == 117, "Missing or zero discount must be zero");
    }
    const auto full = llm_demo::calculate_order(order({{"x", 1, 105}}, 12, 100));
    require(full.receipt && full.receipt->total_kopecks == 12, "Full discount must leave shipping only");
    const auto null_discount = llm_tools::Json::parse(llm_tools::Json{
        {"items", {{{"sku", "x"}, {"quantity", 1}, {"unit_price_kopecks", 105}}}},
        {"shipping", {{"city", "Moscow"}, {"postal_code", "101000"}}},
        {"shipping_fee_kopecks", 0}, {"discount_percent", nullptr}}.dump());
    llm_tools::ToolRegistry registry;
    llm_demo::register_order_calculation(registry);
    require(registry.invoke("calculate_order", null_discount).at("receipt").at("discount_kopecks") == 0,
            "Explicit null discount must be zero");
    const auto omitted_discount = registry.invoke("calculate_order", {
        {"items", {{{"sku", "x"}, {"quantity", 1}, {"unit_price_kopecks", 105}}}},
        {"shipping", {{"city", "Moscow"}, {"postal_code", "101000"}}},
        {"shipping_fee_kopecks", 0}});
    require(omitted_discount["receipt"]["discount_kopecks"] == 0,
            "Omitted discount must be zero when invoked through the registry");

    const auto max_case = llm_demo::calculate_order(order({{"x", 1,
        (std::numeric_limits<std::int64_t>::max)()}}, 0, 100));
    require(max_case.receipt && max_case.receipt->total_kopecks == 0 &&
            max_case.receipt->discount_kopecks == (std::numeric_limits<std::int64_t>::max)(),
            "INT64_MAX with full discount must remain valid");
}

void validation_and_order() {
    auto expect_invalid = [](const OrderArguments& input, const std::string& path) {
        const auto result = llm_demo::calculate_order(input);
        require(!result.receipt && result.error && result.error->code == "invalid_order" &&
                result.error->message == "Order fields are invalid." && result.error->path == path,
                "Expected invalid_order at the requested path");
    };
    expect_invalid(order({}), "$.items");
    auto value = order(); value.items[0].sku = ""; expect_invalid(value, "$.items[0].sku");
    value = order(); value.items[0].quantity = 0; expect_invalid(value, "$.items[0].quantity");
    value = order(); value.items[0].unit_price_kopecks = -1; expect_invalid(value, "$.items[0].unit_price_kopecks");
    value = order(); value.shipping.city = ""; expect_invalid(value, "$.shipping.city");
    value = order(); value.shipping.postal_code = ""; expect_invalid(value, "$.shipping.postal_code");
    value = order({}, -1); expect_invalid(value, "$.items"); // Empty items are checked first.
    value = order({{"x", 1, 0}}, -1); expect_invalid(value, "$.shipping_fee_kopecks");
    value = order(); value.shipping_fee_kopecks = -1; expect_invalid(value, "$.shipping_fee_kopecks");
    value = order({{"x", 1, 0}}, 0, -1); expect_invalid(value, "$.discount_percent");
    value = order({{"x", 1, 0}}, 0, 101); expect_invalid(value, "$.discount_percent");

    const auto permissive = llm_demo::calculate_order(order({{" ", 1, 0}, {" ", 2, 0}}, 0, std::nullopt));
    require(permissive.receipt && permissive.receipt->items.size() == 2 &&
            permissive.receipt->items[0].sku == " " && permissive.receipt->items[1].sku == " ",
            "Whitespace and duplicate SKUs must be preserved as separate lines");
}

void overflow_cases() {
    constexpr auto max = (std::numeric_limits<std::int64_t>::max)();
    auto expect_overflow = [](const OrderArguments& input, const std::string& path) {
        const auto result = llm_demo::calculate_order(input);
        require(!result.receipt && result.error && result.error->code == "amount_overflow" &&
                result.error->message == "Order amount exceeds int64 range." && result.error->path == path,
                "Expected amount_overflow at the requested path");
    };
    expect_overflow(order({{"x", 2, max}}, 0, 0), "$.items[0]");
    expect_overflow(order({{"x", 1, max}, {"y", 1, 1}}, 0, 0), "$.items");
    expect_overflow(order({{"x", 1, max}}, 1, 0), "$.shipping_fee_kopecks");
}

class ScriptedProvider final : public llm_core::IProvider {
public:
    std::vector<llm_core::Response> responses;
    std::vector<std::vector<llm_core::Message>> prompts;
    std::vector<llm_core::GenerationConfig> configs;

    llm_core::Response generate(const std::vector<llm_core::Message>& prompt,
                                const llm_core::GenerationConfig& config) override {
        prompts.push_back(prompt);
        configs.push_back(config);
        if (responses.empty()) throw std::runtime_error("Unexpected provider request");
        auto response = std::move(responses.front());
        responses.erase(responses.begin());
        return response;
    }
    llm_core::Response stream(const std::vector<llm_core::Message>&,
                              const llm_core::GenerationConfig&,
                              llm_core::StreamCallback, llm_core::StopCallback = {}) override {
        throw std::runtime_error("Tool dialogue must use the synchronous generation path");
    }
    std::string get_provider_name() const override { return "ScriptedProvider"; }
};

llm_core::Response answer(std::string text, std::vector<llm_core::ToolCall> calls = {}) {
    llm_core::Response response;
    response.text = text;
    response.assistant_message = llm_core::Message{llm_core::Role::Assistant, std::move(text),
                                                    std::move(calls), std::nullopt};
    return response;
}

void schema_envelopes_and_dialogue() {
    llm_tools::ToolRegistry registry;
    llm_demo::register_order_calculation(registry);
    require(registry.size() == 1 && registry.definitions()[0]["function"]["name"] == "calculate_order",
            "Expected calculate_order definition");
    const auto definitions = registry.definitions();
    const auto& schema = definitions[0]["function"]["parameters"];
    require(schema["required"].size() == 3 && schema["properties"]["discount_percent"]["anyOf"].size() == 2,
            "Discount must be optional and nullable");
    require(schema["properties"]["shipping_fee_kopecks"]["minimum"] == (std::numeric_limits<std::int64_t>::min)() &&
            schema["properties"]["shipping_fee_kopecks"]["maximum"] == (std::numeric_limits<std::int64_t>::max)(),
            "Schema must publish int64 bounds");

    const auto args = R"({"items":[{"sku":"x","quantity":1,"unit_price_kopecks":105}],"shipping":{"city":"Moscow","postal_code":"101000"},"shipping_fee_kopecks":0,"discount_percent":10})";
    const auto success = Json::parse(registry.invoke_for_model("calculate_order", args).content);
    require(success["ok"] == true && success["result"]["receipt"]["total_kopecks"] == 94 &&
            success["result"]["error"].is_null(), "Successful invocation envelope is wrong");
    const auto domain = Json::parse(registry.invoke_for_model("calculate_order",
        R"({"items":[],"shipping":{"city":"Moscow","postal_code":"101000"},"shipping_fee_kopecks":0})").content);
    require(domain["ok"] == true && domain["result"]["error"]["code"] == "invalid_order" &&
            domain["result"]["receipt"].is_null(), "Domain errors must stay successful tool results");
    const auto malformed = Json::parse(registry.invoke_for_model("calculate_order", "{").content);
    require(malformed["ok"] == false && malformed["error"]["code"] == "invalid_json",
            "Malformed JSON must be rejected before tool execution");
    const auto wrong_type = Json::parse(registry.invoke_for_model("calculate_order",
        R"({"items":[],"shipping":{"city":"Moscow","postal_code":"101000"},"shipping_fee_kopecks":0,"discount_percent":1.5})").content);
    require(wrong_type["ok"] == false && wrong_type["error"]["code"] == "invalid_arguments",
            "Wrong argument types must be rejected");
    const auto missing = Json::parse(registry.invoke_for_model("calculate_order",
        R"({"items":[],"shipping":{"city":"Moscow","postal_code":"101000"}})").content);
    require(missing["ok"] == false && missing["error"]["code"] == "invalid_arguments",
            "Missing required fields must be rejected");
    const auto unknown = Json::parse(registry.invoke_for_model("calculate_order",
        R"({"items":[],"shipping":{"city":"Moscow","postal_code":"101000"},"shipping_fee_kopecks":0,"extra":true})").content);
    require(unknown["ok"] == false && unknown["error"]["code"] == "invalid_arguments",
            "Unknown fields must be rejected");
    const auto too_large = Json::parse(registry.invoke_for_model("calculate_order",
        R"({"items":[],"shipping":{"city":"Moscow","postal_code":"101000"},"shipping_fee_kopecks":0,"discount_percent":9223372036854775808})").content);
    require(too_large["ok"] == false && too_large["error"]["code"] == "invalid_arguments",
            "Out-of-range int64 argument must be rejected");

    ScriptedProvider provider;
    provider.responses = {
        answer("Working", {{"order-id-1", "calculate_order", args}}), answer("Done")};
    std::istringstream input("calculate\n/exit\n");
    std::ostringstream output, errors;
    require(llm_console::run_tool_dialogue(provider, registry, {}, input, output, errors) == 0,
            "Fake-provider tool dialogue failed");
    require(provider.configs.size() == 2 && provider.configs[0].tools == registry.definitions(),
            "Tool definitions were not passed to the provider");
    require(provider.prompts.size() == 2 && provider.prompts[1].size() == 4 &&
            provider.prompts[1][3].tool_call_id == "order-id-1" && provider.prompts[1][3].role == llm_core::Role::Tool,
            "Tool result must preserve the original call ID");
    const auto tool_result = Json::parse(*provider.prompts[1][3].content);
    require(tool_result["ok"] == true && tool_result["result"]["receipt"]["total_kopecks"] == 94 &&
            output.str().find("Done") != std::string::npos,
            "Tool result or final response is missing");
}

} // namespace

int main() {
    try {
        examples_and_rounding();
        validation_and_order();
        overflow_cases();
        schema_envelopes_and_dialogue();
        std::cout << "Order calculation tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << "Order calculation tests failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
