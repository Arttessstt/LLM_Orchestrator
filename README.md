# LLM-orchestrator

LLM-orchestrator — статическая библиотека C++20 для OpenAI-совместимого Chat Completions API. Передайте список сообщений клиенту `llm_providers::CloudProvider` и выберите способ получить ответ.

- `generate(messages)` возвращает ответ целиком в `Response.text`.
- `stream(messages, callback)` передаёт фрагменты текста в callback по мере поступления и возвращает `Response` с накопленным текстом.

Консольная программа `LLM_Orchestrator` показывает, как использовать библиотеку для диалога с моделью.

## Быстрый старт

Для команд ниже нужны CMake 3.20 или новее, Ninja, компилятор C и компилятор C++ с поддержкой C++20. При первой конфигурации CMake скачивает LibreSSL 3.8.2 и сверяет SHA-256 архива. Заголовки cpp-httplib и nlohmann/json уже в репозитории.

### Windows, PowerShell

Откройте корень репозитория в VS Code и создайте терминал PowerShell. Если CMake, Ninja, GCC и G++ уже доступны, переходите к сборке. Иначе на Windows x64 установите официальный CMake и пакет WinLibs, в который входят GCC, G++ и Ninja. Установщик CMake может запросить права администратора. WinGet входит в App Installer. [Документация WinGet](https://learn.microsoft.com/windows/package-manager/winget/)

```powershell
winget install --id Kitware.CMake --exact --version 4.3.1 --scope machine --source winget
winget install --id BrechtSanders.WinLibs.POSIX.UCRT --exact --architecture x64 --source winget
```

Дождитесь завершения обеих команд. На строке «Извлечение архива…» WinGet распаковывает тысячи файлов без счётчика прогресса. После установки полностью закройте VS Code, откройте его из меню «Пуск» и создайте новый терминал PowerShell в корне репозитория.

Проверьте доступность инструментов.

```powershell
Get-Command cmake, ninja, gcc, g++
```

Когда команды найдены, соберите и запустите консоль. Блок сохраняет существующий `.env`.

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON
cmake --build build --parallel 3
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
.\build\LLM_Orchestrator.exe .\.env
```

Если CMake сообщает, что не нашёл Ninja или компилятор, проверьте завершение установки и повторите `Get-Command` в новом терминале. При ошибке TLS во время скачивания LibreSSL проверьте, что `cmake` взят из официального комплекта Kitware. Если вы меняли компилятор, замените `build` на новый каталог во всех командах.

### Ubuntu 24.04, Bash

Установите инструменты.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake ninja-build ca-certificates
```

Из корня репозитория выполните сборку и запустите консоль.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON
cmake --build build --parallel 3
if [ ! -e .env ]; then cp .env.example .env; fi
./build/LLM_Orchestrator ./.env
```

### Подключение к серверу

Если появилась строка `Вы:`, консоль запустилась. Введите `/exit`, чтобы проверить запуск без запроса к модели. Для диалога запустите отдельно сервер с моделью, который поддерживает потоковые ответы Chat Completions через Server-Sent Events (SSE).

Укажите адрес сервера и имя модели в `.env`. В репозитории есть шаблон. [`.env.example`](.env.example)

```dotenv
BASE_URL=http://127.0.0.1:18089/v1
MODEL_NAME=test-model
API_KEY=
```

| Параметр | Значение |
| --- | --- |
| `BASE_URL` | Адрес с префиксом API. Клиент добавляет `/chat/completions`. Если префикса нет, клиент использует `/v1`. |
| `MODEL_NAME` | Имя модели, которое принимает сервер. |
| `API_KEY` | Bearer-токен. Для локального сервера без авторизации оставьте поле пустым или пропустите его. |

Не добавляйте рабочий `.env` с ключом в Git.

Команда `/clear` очищает историю и восстанавливает системную инструкцию «Отвечай по-русски». Команда `/exit` завершает программу.

## Подключение к своему C++ проекту

Поместите исходники библиотеки в подкаталог `LLM-orchestrator/` вашего проекта. В корне своего проекта создайте `CMakeLists.txt` и `main.cpp` из примера ниже. Там же разместите `.env` с настройками сервера. Цель `LLM::Orchestrator` передаёт приложению пути к заголовкам и требование C++20.

**CMakeLists.txt**

```cmake
cmake_minimum_required(VERSION 3.20)
project(ChatExample LANGUAGES C CXX)

add_subdirectory(LLM-orchestrator EXCLUDE_FROM_ALL)
add_executable(chat main.cpp)
target_link_libraries(chat PRIVATE LLM::Orchestrator)
```

**main.cpp**

Программа отправляет два независимых запроса с одним вопросом. Сначала она печатает готовый ответ, затем выводит второй ответ по частям.

```cpp
#include <CloudProvider.hpp>
#include <ConfigLoader.hpp>
#include <iostream>
#include <string>
#include <vector>

int main() {
    const auto loaded = llm_core::load_config_file(".env");
    if (!loaded.ok()) {
        std::cerr << loaded.error->message << '\n';
        return 1;
    }

    llm_providers::CloudProvider client(loaded.config);
    const std::vector<llm_core::Message> messages{
        {llm_core::Role::User, "Что такое SSE?"}
    };

    const auto answer = client.generate(messages);
    if (!answer.ok()) {
        if (!answer.text.empty())
            std::cerr << "Частичный ответ: " << answer.text << '\n';
        std::cerr << answer.error->message << '\n';
        return 1;
    }
    std::cout << answer.text << '\n';

    const auto streamed = client.stream(messages, [](const std::string& chunk) {
        std::cout << chunk << std::flush;
    });
    std::cout << '\n';
    if (!streamed.ok()) {
        if (!streamed.text.empty())
            std::cerr << "Выше напечатан неполный ответ.\n";
        std::cerr << streamed.error->message << '\n';
        return 1;
    }
}
```

Оба метода возвращают `llm_core::Response`. Проверяйте `ok()`, даже если текст уже получен. При `finish_reason: "length"` оба метода сохраняют полученный текст и возвращают ошибку `llm_core::ErrorCode::LengthLimit`. При обрыве SSE в `streamed.text` остаются принятые фрагменты. Callback уже вывел их, поэтому пример повторно текст не печатает.

Соберите пример из каталога вашего приложения в PowerShell или Bash. Относительный путь `.env` отсчитывается от рабочего каталога процесса.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=OFF
cmake --build build --target chat --parallel 3
```

Запуск в Windows, PowerShell

```powershell
.\build\chat.exe
```

Запуск в Linux, Bash

```bash
./build/chat
```

Отдельный проект в репозитории проверяет, что фрагменты, собранные в callback, совпадают с итоговым текстом. [Пример потребителя и проверка на локальном сервере](tests/consumer/)

## Как устроен проект

- [ConfigLoader.cpp](src/ConfigLoader.cpp) реализует `llm_core::load_config_file(path)`. Загрузчик читает указанный файл и возвращает настройки или ошибку.
- [CloudProvider.cpp](src/CloudProvider.cpp) формирует JSON с полями `model` и `messages` и отправляет HTTP POST. Для потока клиент добавляет `"stream": true`. Декодер SSE извлекает текст из `choices[0].delta.content`, передаёт его в callback и накапливает в ответе. Для успешного завершения нужен маркер `[DONE]`.
- [Dialogue.cpp](src/Dialogue.cpp) хранит историю в памяти консоли до выхода. В неё попадают только успешные пары «вопрос — ответ». В своём приложении вы сами формируете список сообщений для каждого вызова.

## Тесты

Запустите CTest из корня репозитория библиотеки после сборки с `BUILD_TESTING=ON`.

```sh
ctest --test-dir build --output-on-failure --no-tests=error
```

Сетевые тесты запускают локальный HTTP-сервер с подготовленными JSON-ответами и SSE-событиями. Они проверяют формат запросов, ошибки HTTP, некорректные ответы, лимит длины и обрыв потока. Другие тесты проверяют загрузку конфигурации и историю консоли. Для CTest достаточно локального соединения.

| Проверенная среда | Инструменты | CTest |
| --- | --- | --- |
| Windows 10 x64 | Kitware CMake 4.3.1, WinLibs GCC 16.2.0, Ninja 1.13.2 | 6/6 |
| Ubuntu 24.04 x64 | CMake 3.28.3, GCC 13.3.0, Ninja 1.11.1 | 6/6 |
