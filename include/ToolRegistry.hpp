#pragma once

#include "json.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace llm_tools {

namespace detail {
class ArgumentParseError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};
} // namespace detail

using Json = nlohmann::json;

// Specialize custom structures with a static fields() tuple of field(name, description, member) descriptors.
template <typename T>
struct ObjectSchema {};

template <typename Object, typename Member>
struct FieldDescriptor {
    using object_type = Object;
    using member_type = Member;
    std::string name;
    std::string description;
    Member Object::*member;
};

template <typename Object, typename Member>
FieldDescriptor<Object, Member> field(std::string name, std::string description, Member Object::*member) {
    return {std::move(name), std::move(description), member};
}

namespace detail {
template <typename>
inline constexpr bool dependent_false_v = false;

template <typename T>
struct is_optional : std::false_type {};
template <typename T>
struct is_optional<std::optional<T>> : std::true_type {};
template <typename T>
inline constexpr bool is_optional_v = is_optional<std::remove_cv_t<T>>::value;

template <typename T>
struct is_vector : std::false_type {};
template <typename T, typename Allocator>
struct is_vector<std::vector<T, Allocator>> : std::true_type {};
template <typename T>
inline constexpr bool is_vector_v = is_vector<std::remove_cv_t<T>>::value;

template <typename T>
concept HasObjectSchema = requires { ObjectSchema<T>::fields(); };

template <typename Tuple>
Json schema_for_fields(const Tuple& fields);

template <typename T>
Json schema_for() {
    using Value = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<Value, std::string>) {
        return {{"type", "string"}};
    } else if constexpr (std::is_same_v<Value, bool>) {
        return {{"type", "boolean"}};
    } else if constexpr (std::is_integral_v<Value>) {
        Json result = {{"type", "integer"}};
        if constexpr (std::is_signed_v<Value>) {
            result["minimum"] = static_cast<std::int64_t>((std::numeric_limits<Value>::min)());
            result["maximum"] = static_cast<std::int64_t>((std::numeric_limits<Value>::max)());
        } else {
            result["minimum"] = std::uint64_t{0};
            result["maximum"] = static_cast<std::uint64_t>((std::numeric_limits<Value>::max)());
        }
        return result;
    } else if constexpr (std::is_floating_point_v<Value>) {
        return {{"type", "number"},
                {"minimum", static_cast<double>((std::numeric_limits<Value>::lowest)())},
                {"maximum", static_cast<double>((std::numeric_limits<Value>::max)())}};
    } else if constexpr (is_optional_v<Value>) {
        using Element = typename Value::value_type;
        return {{"anyOf", Json::array({schema_for<Element>(), Json{{"type", "null"}}})}};
    } else if constexpr (is_vector_v<Value>) {
        using Element = typename Value::value_type;
        return {{"type", "array"}, {"items", schema_for<Element>()}};
    } else if constexpr (HasObjectSchema<Value>) {
        return schema_for_fields(ObjectSchema<Value>::fields());
    } else {
        static_assert(dependent_false_v<Value>, "Unsupported tool type; define ObjectSchema<T> for custom structures");
    }
}

template <typename Field>
void append_field_schema(Json& properties, Json& required, const Field& descriptor) {
    if (descriptor.name.empty()) throw std::invalid_argument("Tool field name cannot be empty");
    if (properties.contains(descriptor.name)) throw std::invalid_argument("Duplicate tool field: " + descriptor.name);
    Json property = schema_for<typename Field::member_type>();
    property["description"] = descriptor.description;
    properties[descriptor.name] = std::move(property);
    if constexpr (!is_optional_v<typename Field::member_type>) required.push_back(descriptor.name);
}

template <typename Tuple>
Json schema_for_fields(const Tuple& fields) {
    Json properties = Json::object();
    Json required = Json::array();
    std::apply([&](const auto&... descriptor) {
        (append_field_schema(properties, required, descriptor), ...);
    }, fields);
    return {{"type", "object"}, {"properties", std::move(properties)},
            {"required", std::move(required)}, {"additionalProperties", false}};
}

template <typename T>
T parse_json_value(const Json& value, const std::string& path);

template <typename Object, typename Tuple>
Object parse_object(const Json& value, const Tuple& fields, const std::string& path) {
    if (!value.is_object()) throw std::invalid_argument("Expected object at " + path);
    for (auto it = value.begin(); it != value.end(); ++it) {
        bool found = false;
        std::apply([&](const auto&... descriptor) {
            found = ((it.key() == descriptor.name) || ...);
        }, fields);
        if (!found) throw std::invalid_argument("Unknown field at " + path + "." + it.key());
    }

    Object result{};
    std::apply([&](const auto&... descriptor) {
        ([&] {
            using Member = typename std::decay_t<decltype(descriptor)>::member_type;
            const auto field_path = path + "." + descriptor.name;
            if (!value.contains(descriptor.name)) {
                if constexpr (is_optional_v<Member>) {
                    result.*(descriptor.member) = std::nullopt;
                } else {
                    throw std::invalid_argument("Missing required field at " + field_path);
                }
            } else {
                result.*(descriptor.member) = parse_json_value<Member>(value.at(descriptor.name), field_path);
            }
        }(), ...);
    }, fields);
    return result;
}

template <typename T>
T parse_json_value(const Json& value, const std::string& path) {
    using Value = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<Value, std::string>) {
        if (!value.is_string()) throw std::invalid_argument("Expected string at " + path);
        return value.get<std::string>();
    } else if constexpr (std::is_same_v<Value, bool>) {
        if (!value.is_boolean()) throw std::invalid_argument("Expected boolean at " + path);
        return value.get<bool>();
    } else if constexpr (std::is_integral_v<Value>) {
        if constexpr (std::is_signed_v<Value>) {
            if (value.is_number_unsigned()) {
                const auto number = value.get<std::uint64_t>();
                if (number > static_cast<std::uint64_t>((std::numeric_limits<Value>::max)()))
                    throw std::invalid_argument("Integer out of range at " + path);
                return static_cast<Value>(number);
            }
            if (!value.is_number_integer()) throw std::invalid_argument("Expected integer at " + path);
            const auto number = value.get<std::int64_t>();
            if (number < static_cast<std::int64_t>((std::numeric_limits<Value>::min)()) ||
                number > static_cast<std::int64_t>((std::numeric_limits<Value>::max)()))
                throw std::invalid_argument("Integer out of range at " + path);
            return static_cast<Value>(number);
        } else {
            if (value.is_number_unsigned()) {
                const auto number = value.get<std::uint64_t>();
                if (number > static_cast<std::uint64_t>((std::numeric_limits<Value>::max)()))
                    throw std::invalid_argument("Integer out of range at " + path);
                return static_cast<Value>(number);
            }
            if (!value.is_number_integer()) throw std::invalid_argument("Expected non-negative integer at " + path);
            const auto number = value.get<std::int64_t>();
            if (number < 0 || static_cast<std::uint64_t>(number) > static_cast<std::uint64_t>((std::numeric_limits<Value>::max)()))
                throw std::invalid_argument("Integer out of range at " + path);
            return static_cast<Value>(number);
        }
    } else if constexpr (std::is_floating_point_v<Value>) {
        if (!value.is_number()) throw std::invalid_argument("Expected number at " + path);
        const auto number = value.get<double>();
        if (!std::isfinite(number) || number < -static_cast<double>((std::numeric_limits<Value>::max)()) ||
            number > static_cast<double>((std::numeric_limits<Value>::max)()))
            throw std::invalid_argument("Number out of range at " + path);
        return static_cast<Value>(number);
    } else if constexpr (is_optional_v<Value>) {
        using Element = typename Value::value_type;
        if (value.is_null()) return std::nullopt;
        return Value{parse_json_value<Element>(value, path)};
    } else if constexpr (is_vector_v<Value>) {
        using Element = typename Value::value_type;
        if (!value.is_array()) throw std::invalid_argument("Expected array at " + path);
        Value result;
        result.reserve(value.size());
        for (std::size_t index = 0; index < value.size(); ++index)
            result.push_back(parse_json_value<Element>(value.at(index), path + "[" + std::to_string(index) + "]"));
        return result;
    } else if constexpr (HasObjectSchema<Value>) {
        return parse_object<Value>(value, ObjectSchema<Value>::fields(), path);
    } else {
        static_assert(dependent_false_v<Value>, "Unsupported tool type; define ObjectSchema<T> for custom structures");
    }
}

template <typename T>
Json to_json_value(const T& value);

template <typename T>
Json object_to_json(const T& value) {
    Json result = Json::object();
    const auto fields = ObjectSchema<T>::fields();
    std::apply([&](const auto&... descriptor) {
        ((result[descriptor.name] = to_json_value(value.*(descriptor.member))), ...);
    }, fields);
    return result;
}

template <typename T>
Json to_json_value(const T& value) {
    using Value = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<Value, std::string> || std::is_same_v<Value, bool> || std::is_integral_v<Value>) {
        return Json(value);
    } else if constexpr (std::is_floating_point_v<Value>) {
        const auto number = static_cast<double>(value);
        if (!std::isfinite(number)) throw std::invalid_argument("Non-finite floating-point result");
        return Json(number);
    } else if constexpr (is_optional_v<Value>) {
        if (!value) return nullptr;
        return to_json_value(*value);
    } else if constexpr (is_vector_v<Value>) {
        using Element = typename Value::value_type;
        Json result = Json::array();
        for (const auto& item : value) result.push_back(to_json_value(static_cast<Element>(item)));
        return result;
    } else if constexpr (HasObjectSchema<Value>) {
        return object_to_json(value);
    } else {
        static_assert(dependent_false_v<Value>, "Unsupported result type; define ObjectSchema<T> for custom structures");
    }
}
} // namespace detail

class ToolRegistry {
public:
    using Invoker = std::function<Json(const Json&)>;

    struct Definition {
        std::string name;
        std::string description;
        Json parameters;
        Invoker invoke;
    };

    template <typename Arguments, typename Callable, typename... Fields>
    void register_tool(std::string name, std::string description, Callable&& callable, Fields... fields) {
        static_assert(std::is_default_constructible_v<Arguments>, "Tool argument type must be default constructible");
        static_assert(std::is_invocable_v<std::decay_t<Callable>&, Arguments&>,
                      "Tool callable must accept its argument object by value or reference");
        static_assert((std::is_same_v<typename Fields::object_type, Arguments> && ...),
                      "Every field descriptor must refer to the tool argument type");

        auto descriptors = std::make_tuple(std::move(fields)...);
        Json parameters = detail::schema_for_fields(descriptors);
        auto function = std::decay_t<Callable>(std::forward<Callable>(callable));
        using Result = std::invoke_result_t<decltype(function)&, Arguments&>;
        Invoker invoker = [descriptors = std::move(descriptors), function = std::move(function)](const Json& input) mutable -> Json {
            Arguments arguments = [&] {
                try {
                    return detail::parse_object<Arguments>(input, descriptors, "$");
                } catch (const std::invalid_argument& error) {
                    throw detail::ArgumentParseError(error.what());
                }
            }();
            try {
                if constexpr (std::is_void_v<Result>) {
                    std::invoke(function, arguments);
                    return nullptr;
                } else {
                    return detail::to_json_value(std::invoke(function, arguments));
                }
            } catch (const detail::ArgumentParseError& error) {
                throw std::invalid_argument(error.what());
            }
        };
        add_definition(std::move(name), std::move(description), std::move(parameters), std::move(invoker));
    }

    [[nodiscard]] Json definitions() const;
    [[nodiscard]] Json invoke(std::string_view name, const Json& arguments) const;
    struct ToolInvocationResult {
        std::string content;
        bool execution_failed = false;
    };
    [[nodiscard]] ToolInvocationResult invoke_for_model(std::string_view name,
                                                        std::string_view arguments_json) const;
    [[nodiscard]] std::size_t size() const noexcept { return definitions_.size(); }

private:
    void add_definition(std::string name, std::string description, Json parameters, Invoker invoke);
    std::vector<Definition> definitions_;
};

} // namespace llm_tools
