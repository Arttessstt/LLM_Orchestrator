#pragma once
#include "Types.hpp"
#include <functional>

namespace llm_core {

    // false от callback отменяет запрос; Response.text содержит уже полученный текст,
    // в том числе при отмене или ошибке.
    using StreamCallback = std::function<bool(const std::string& chunk)>;
    using StopCallback = std::function<bool()>;

    class IProvider {
    public:
        // Виртуальный деструктор обязателен для интерфейсов
        virtual ~IProvider() = default;

        // Чистая виртуальная функция генерации (синхронная)
        [[nodiscard]]
        virtual Response generate(const std::vector<Message>& prompt,
                                  const GenerationConfig& config) = 0;

        // Успех возвращается после [DONE]; обрыв до маркера считается ошибкой.
        // Callback вызывается для каждого текстового фрагмента.
        [[nodiscard]]
        virtual Response stream(const std::vector<Message>& prompt,
                                const GenerationConfig& config,
                                StreamCallback callback,
                                StopCallback should_stop = {}) = 0;

        [[nodiscard]]
        virtual std::string get_provider_name() const = 0;
    };

} // namespace llm_core
