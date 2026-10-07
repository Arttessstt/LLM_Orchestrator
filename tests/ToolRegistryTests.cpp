#include "ToolRegistry.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

struct Address { std::string city; int postal_code{}; };
struct LineItem { std::string sku; int quantity{}; };
struct OrderArguments { Address shipping; std::vector<LineItem> items; std::optional<double> discount; };
struct OrderReceipt { Address destination; std::vector<std::string> accepted_skus; std::vector<bool> active_flags; std::optional<std::string> note; };

namespace llm_tools {
template <> struct ObjectSchema<Address> {
    static auto fields() {
        return std::make_tuple(field("city", "Destination city", &Address::city),
                               field("postal_code", "Postal code", &Address::postal_code));
    }
};
template <> struct ObjectSchema<LineItem> {
    static auto fields() {
        return std::make_tuple(field("sku", "Product identifier", &LineItem::sku),
                               field("quantity", "Number of units", &LineItem::quantity));
    }
};
template <> struct ObjectSchema<OrderReceipt> {
    static auto fields() {
        return std::make_tuple(field("destination", "Shipping destination", &OrderReceipt::destination),
                               field("accepted_skus", "Accepted product identifiers", &OrderReceipt::accepted_skus),
                               field("active_flags", "Active state flags", &OrderReceipt::active_flags),
                               field("note", "Optional note", &OrderReceipt::note));
    }
};
}

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

OrderReceipt create_order(const OrderArguments& arguments) {
    OrderReceipt result;
    result.destination = arguments.shipping;
    for (const auto& item : arguments.items) result.accepted_skus.push_back(item.sku);
    result.active_flags = {true, false};
    if (arguments.discount) result.note = "discount provided";
    return result;
}

void recursive_schema_and_round_trip() {
    llm_tools::ToolRegistry registry;
    registry.register_tool<OrderArguments>("create_order", "Create an order", create_order,
        llm_tools::field("shipping", "Shipping address", &OrderArguments::shipping),
        llm_tools::field("items", "Requested products", &OrderArguments::items),
        llm_tools::field("discount", "Optional discount", &OrderArguments::discount));

    const auto definitions = registry.definitions();
    const auto& schema = definitions.at(0).at("function").at("parameters");
    require(schema.at("properties").at("shipping").at("properties").at("city").at("type") == "string",
            "Nested object schema is wrong");
    require(schema.at("properties").at("items").at("type") == "array" &&
            schema.at("properties").at("items").at("items").at("properties").at("quantity").at("type") == "integer",
            "Array item schema is wrong");
    require(schema.at("properties").at("discount").at("anyOf").size() == 2,
            "Optional schema must permit null");
    require(schema.at("properties").at("shipping").at("properties").at("postal_code").at("minimum") == -2147483648LL,
            "Integer schema must publish its lower bound");
    require(schema.at("required").size() == 2, "Optional field must not be required");

    const auto result = registry.invoke("create_order", {
        {"shipping", {{"city", "Berlin"}, {"postal_code", 10115}}},
        {"items", {{{"sku", "mug"}, {"quantity", 2}}, {{"sku", "book"}, {"quantity", 1}}}}
    });
    require(result.at("destination").at("city") == "Berlin" &&
            result.at("destination").at("postal_code") == 10115,
            "Nested result serialization failed");
    require(result.at("accepted_skus") == llm_tools::Json::array({"mug", "book"}),
            "Vector result serialization failed");
    require(result.at("active_flags") == llm_tools::Json::array({true, false}),
            "Boolean vector result serialization failed");
    require(result.at("note").is_null(), "Missing optional argument must become nullopt");

    const auto explicit_null = registry.invoke("create_order", {
        {"shipping", {{"city", "Berlin"}, {"postal_code", 10115}}},
        {"items", {{{"sku", "mug"}, {"quantity", 1}}}},
        {"discount", nullptr}
    });
    require(explicit_null.at("note").is_null(), "Explicit null must become nullopt");
    const auto present = registry.invoke("create_order", {
        {"shipping", {{"city", "Berlin"}, {"postal_code", 10115}}},
        {"items", {{{"sku", "mug"}, {"quantity", 1}}}},
        {"discount", 0.1}
    });
    require(present.at("note") == "discount provided", "Present optional value was not converted");
}

void validation_paths() {
    llm_tools::ToolRegistry registry;
    registry.register_tool<OrderArguments>("create_order", "Create an order", create_order,
        llm_tools::field("shipping", "Shipping address", &OrderArguments::shipping),
        llm_tools::field("items", "Requested products", &OrderArguments::items),
        llm_tools::field("discount", "Optional discount", &OrderArguments::discount));

    const auto assert_path = [&](const llm_tools::Json& input, const std::string& expected) {
        try {
            (void)registry.invoke("create_order", input);
        } catch (const std::invalid_argument& error) {
            require(std::string(error.what()).find(expected) != std::string::npos, "Validation error omitted its field path");
            return;
        }
        throw std::runtime_error("Invalid nested arguments were accepted");
    };
    assert_path({{"shipping", {{"city", "Berlin"}}}, {"items", llm_tools::Json::array()}}, "$.shipping.postal_code");
    assert_path({{"shipping", {{"city", "Berlin"}, {"postal_code", 10115}}},
                 {"items", {{{"sku", "mug"}, {"quantity", "two"}}}}}, "$.items[0].quantity");
    assert_path({{"shipping", {{"city", "Berlin"}, {"postal_code", 10115}}},
                 {"items", {{{"sku", "mug"}, {"quantity", 2147483648LL}}}}}, "$.items[0].quantity");
    assert_path({{"shipping", {{"city", "Berlin"}, {"postal_code", 10115}, {"unexpected", true}}},
                 {"items", llm_tools::Json::array()}}, "$.shipping.unexpected");
}

void scalar_api_and_errors() {
    struct Pair { int left{}; double right{}; };
    llm_tools::ToolRegistry registry;
    registry.register_tool<Pair>("sum", "Add values", [](const Pair& pair) { return pair.left + pair.right; },
        llm_tools::field("left", "Left operand", &Pair::left),
        llm_tools::field("right", "Right operand", &Pair::right));
    require(registry.invoke("sum", {{"left", 2}, {"right", 3.5}}) == 5.5,
            "Scalar lambda invocation failed");

    bool unknown_rejected = false;
    try { (void)registry.invoke("missing", llm_tools::Json::object()); }
    catch (const std::out_of_range&) { unknown_rejected = true; }
    require(unknown_rejected, "Unknown tool was accepted");
    bool duplicate_rejected = false;
    try {
        registry.register_tool<Pair>("sum", "Duplicate", [](const Pair& pair) { return pair.left; },
            llm_tools::field("left", "Left operand", &Pair::left),
            llm_tools::field("right", "Right operand", &Pair::right));
    } catch (const std::invalid_argument&) { duplicate_rejected = true; }
    require(duplicate_rejected, "Duplicate tool name was accepted");
}
}

int main() {
    try {
        recursive_schema_and_round_trip();
        validation_paths();
        scalar_api_and_errors();
        std::cout << "tool registry tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
