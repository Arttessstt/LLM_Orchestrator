#pragma once

#include "ToolRegistry.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace llm_demo {

struct OrderItem {
    std::string sku;
    std::int64_t quantity{};
    std::int64_t unit_price_kopecks{};
};

struct ShippingAddress {
    std::string city;
    std::string postal_code;
};

struct OrderArguments {
    std::vector<OrderItem> items;
    ShippingAddress shipping;
    std::int64_t shipping_fee_kopecks{};
    std::optional<std::int64_t> discount_percent;
};

struct ReceiptItem {
    std::string sku;
    std::int64_t quantity{};
    std::int64_t unit_price_kopecks{};
    std::int64_t line_total_kopecks{};
};

struct Receipt {
    std::vector<ReceiptItem> items;
    std::int64_t subtotal_kopecks{};
    std::int64_t discount_kopecks{};
    std::int64_t shipping_fee_kopecks{};
    std::int64_t total_kopecks{};
    std::string currency = "RUB";
};

struct OrderError {
    std::string code;
    std::string message;
    std::string path;
};

struct OrderResult {
    std::optional<Receipt> receipt;
    std::optional<OrderError> error;
};

[[nodiscard]] OrderResult calculate_order(const OrderArguments& order);
void register_order_calculation(llm_tools::ToolRegistry& registry);

} // namespace llm_demo

namespace llm_tools {

template <> struct ObjectSchema<llm_demo::OrderItem> {
    static auto fields() {
        return std::make_tuple(
            field("sku", "Non-empty stock keeping unit.", &llm_demo::OrderItem::sku),
            field("quantity", "Positive number of units.", &llm_demo::OrderItem::quantity),
            field("unit_price_kopecks", "Non-negative price in RUB kopecks.",
                  &llm_demo::OrderItem::unit_price_kopecks));
    }
};

template <> struct ObjectSchema<llm_demo::ShippingAddress> {
    static auto fields() {
        return std::make_tuple(
            field("city", "Non-empty city name.", &llm_demo::ShippingAddress::city),
            field("postal_code", "Non-empty postal code.", &llm_demo::ShippingAddress::postal_code));
    }
};

template <> struct ObjectSchema<llm_demo::OrderArguments> {
    static auto fields() {
        return std::make_tuple(
            field("items", "Non-empty ordered list; each SKU is kept as a separate line.",
                  &llm_demo::OrderArguments::items),
            field("shipping", "Address data; deliverability is not checked.",
                  &llm_demo::OrderArguments::shipping),
            field("shipping_fee_kopecks", "Non-negative shipping fee in RUB kopecks.",
                  &llm_demo::OrderArguments::shipping_fee_kopecks),
            field("discount_percent", "Optional integer from 0 to 100; applies to goods only and rounds half up.",
                  &llm_demo::OrderArguments::discount_percent));
    }
};

template <> struct ObjectSchema<llm_demo::ReceiptItem> {
    static auto fields() {
        return std::make_tuple(
            field("sku", "Stock keeping unit.", &llm_demo::ReceiptItem::sku),
            field("quantity", "Number of units.", &llm_demo::ReceiptItem::quantity),
            field("unit_price_kopecks", "Unit price in RUB kopecks.", &llm_demo::ReceiptItem::unit_price_kopecks),
            field("line_total_kopecks", "Line total in RUB kopecks.", &llm_demo::ReceiptItem::line_total_kopecks));
    }
};

template <> struct ObjectSchema<llm_demo::Receipt> {
    static auto fields() {
        return std::make_tuple(
            field("items", "Receipt lines in input order.", &llm_demo::Receipt::items),
            field("subtotal_kopecks", "Goods subtotal in RUB kopecks.", &llm_demo::Receipt::subtotal_kopecks),
            field("discount_kopecks", "Discount on goods in RUB kopecks.", &llm_demo::Receipt::discount_kopecks),
            field("shipping_fee_kopecks", "Shipping fee in RUB kopecks.", &llm_demo::Receipt::shipping_fee_kopecks),
            field("total_kopecks", "Final total in RUB kopecks.", &llm_demo::Receipt::total_kopecks),
            field("currency", "Currency code.", &llm_demo::Receipt::currency));
    }
};

template <> struct ObjectSchema<llm_demo::OrderError> {
    static auto fields() {
        return std::make_tuple(
            field("code", "Stable domain error code.", &llm_demo::OrderError::code),
            field("message", "Safe domain error message.", &llm_demo::OrderError::message),
            field("path", "Path to the invalid value or overflow location.", &llm_demo::OrderError::path));
    }
};

template <> struct ObjectSchema<llm_demo::OrderResult> {
    static auto fields() {
        return std::make_tuple(
            field("receipt", "Receipt on success, otherwise null.", &llm_demo::OrderResult::receipt),
            field("error", "Domain error on failure, otherwise null.", &llm_demo::OrderResult::error));
    }
};

} // namespace llm_tools
