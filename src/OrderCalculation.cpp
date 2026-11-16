#include "OrderCalculation.hpp"

#include <limits>
#include <string>
#include <utility>

namespace llm_demo {
namespace {

constexpr auto kInvalidMessage = "Order fields are invalid.";
constexpr auto kOverflowMessage = "Order amount exceeds int64 range.";

OrderResult invalid(std::string path) {
    return {.receipt = std::nullopt,
            .error = OrderError{"invalid_order", kInvalidMessage, std::move(path)}};
}

OrderResult overflow(std::string path) {
    return {.receipt = std::nullopt,
            .error = OrderError{"amount_overflow", kOverflowMessage, std::move(path)}};
}

} // namespace

OrderResult calculate_order(const OrderArguments& order) {
    if (order.items.empty()) return invalid("$.items");

    for (std::size_t i = 0; i < order.items.size(); ++i) {
        const auto& item = order.items[i];
        const auto path = "$.items[" + std::to_string(i) + "]";
        if (item.sku.empty()) return invalid(path + ".sku");
        if (item.quantity < 1) return invalid(path + ".quantity");
        if (item.unit_price_kopecks < 0) return invalid(path + ".unit_price_kopecks");
    }
    if (order.shipping.city.empty()) return invalid("$.shipping.city");
    if (order.shipping.postal_code.empty()) return invalid("$.shipping.postal_code");
    if (order.shipping_fee_kopecks < 0) return invalid("$.shipping_fee_kopecks");
    const auto discount_percent = order.discount_percent.value_or(0);
    if (discount_percent < 0 || discount_percent > 100) return invalid("$.discount_percent");

    constexpr auto max = (std::numeric_limits<std::int64_t>::max)();
    Receipt receipt;
    receipt.items.reserve(order.items.size());
    for (std::size_t i = 0; i < order.items.size(); ++i) {
        const auto& item = order.items[i];
        if (item.unit_price_kopecks != 0 &&
            item.quantity > max / item.unit_price_kopecks)
            return overflow("$.items[" + std::to_string(i) + "]");
        const auto line_total = item.quantity * item.unit_price_kopecks;
        if (line_total > max - receipt.subtotal_kopecks) return overflow("$.items");
        receipt.subtotal_kopecks += line_total;
        receipt.items.push_back({item.sku, item.quantity, item.unit_price_kopecks, line_total});
    }

    const auto whole = (receipt.subtotal_kopecks / 100) * discount_percent;
    const auto remainder = ((receipt.subtotal_kopecks % 100) * discount_percent + 50) / 100;
    receipt.discount_kopecks = whole + remainder;
    receipt.shipping_fee_kopecks = order.shipping_fee_kopecks;
    const auto discounted_subtotal = receipt.subtotal_kopecks - receipt.discount_kopecks;
    if (order.shipping_fee_kopecks > max - discounted_subtotal)
        return overflow("$.shipping_fee_kopecks");
    receipt.total_kopecks = discounted_subtotal + order.shipping_fee_kopecks;
    return {.receipt = std::move(receipt), .error = std::nullopt};
}

void register_order_calculation(llm_tools::ToolRegistry& registry) {
    registry.register_tool<OrderArguments>(
        "calculate_order",
        "Calculate a RUB order receipt. Requires a non-empty item list, non-empty SKU and shipping strings, "
        "positive quantities, non-negative prices and shipping, and an optional integer discount from 0 to 100. "
        "Discount applies to goods only and rounds half up once for the goods subtotal. This does not place or pay for an order.",
        [](const OrderArguments& order) { return calculate_order(order); },
        llm_tools::field("items", "Non-empty ordered list of items.", &OrderArguments::items),
        llm_tools::field("shipping", "Shipping address data.", &OrderArguments::shipping),
        llm_tools::field("shipping_fee_kopecks", "Non-negative shipping fee in RUB kopecks.",
                         &OrderArguments::shipping_fee_kopecks),
        llm_tools::field("discount_percent", "Optional integer from 0 to 100.",
                         &OrderArguments::discount_percent));
}

} // namespace llm_demo
