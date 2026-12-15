cmake_minimum_required(VERSION 3.20)
project(LLM_Orchestrator LANGUAGES C CXX)

# Устанавливаем стандарт C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Зависимость HTTPS остаётся прежней; приложения и тесты LibreSSL не нужны.
include(FetchContent)
if (POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

FetchContent_Declare(
        libressl
        URL https://cdn.openbsd.org/pub/OpenBSD/LibreSSL/libressl-3.8.2.tar.gz
        URL_HASH SHA256=6d4b8d5bbb25a1f8336639e56ec5088052d43a95256697a85c4ce91323c25954
)
set(LIBRESSL_APPS OFF CACHE BOOL "" FORCE)
set(LIBRESSL_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(libressl)

# Переиспользуемое ядро: публичные заголовки отделены от HTTP/JSON реализации.
add_library(llm_orchestrator STATIC
        include/Error.hpp
        include/Types.hpp
        include/ConfigLoader.hpp
        include/CloudProvider.hpp
        src/ConfigLoader.cpp
        src/CloudProvider.cpp
        )
add_library(LLM::Orchestrator ALIAS llm_orchestrator)
target_compile_features(llm_orchestrator PUBLIC cxx_std_20)
target_include_directories(llm_orchestrator
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
target_compile_definitions(llm_orchestrator PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
target_link_libraries(llm_orchestrator PRIVATE ssl crypto)

# Демонстрационная программа использует библиотеку через её публичную цель.
add_executable(LLM_Orchestrator src/main.cpp
        src/Dialogue.cpp src/Dialogue.hpp)
target_link_libraries(LLM_Orchestrator PRIVATE LLM::Orchestrator)

# Ручная проверка с локальной моделью; обычная сборка и CTest не запускают сеть.
option(LLM_BUILD_LOCAL_MODEL_SMOKE "Build the opt-in local model smoke program" OFF)
if (LLM_BUILD_LOCAL_MODEL_SMOKE)
    add_executable(local_model_smoke tests/LocalModelSmoke.cpp)
    target_link_libraries(local_model_smoke PRIVATE LLM::Orchestrator)
endif()

option(LLM_BUILD_CLOUD_MODEL_SMOKE "Build the opt-in cloud model smoke program" OFF)
if (LLM_BUILD_CLOUD_MODEL_SMOKE)
    add_executable(cloud_model_smoke tests/CloudModelSmoke.cpp)
    target_link_libraries(cloud_model_smoke PRIVATE LLM::Orchestrator)
endif()

if (WIN32)
    target_compile_definitions(llm_orchestrator PRIVATE _WIN32_WINNT=0x0A00 WINVER=0x0A00)
    target_compile_definitions(LLM_Orchestrator PRIVATE _WIN32_WINNT=0x0A00 WINVER=0x0A00)
    target_link_libraries(llm_orchestrator PRIVATE ws2_32 crypt32)
endif()

include(CTest)
if (BUILD_TESTING)
    add_executable(config_tests tests/ConfigTests.cpp)
    target_link_libraries(config_tests PRIVATE LLM::Orchestrator)
    add_test(NAME config_loading COMMAND config_tests "${CMAKE_CURRENT_SOURCE_DIR}/.env.example")

    add_executable(dialogue_tests tests/DialogueTests.cpp src/Dialogue.cpp)
    target_include_directories(dialogue_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(dialogue_tests PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(dialogue_tests PRIVATE LLM::Orchestrator ssl crypto)
    if (WIN32)
        target_compile_definitions(dialogue_tests PRIVATE _WIN32_WINNT=0x0A00 WINVER=0x0A00)
    endif()
    add_test(NAME console_dialogue COMMAND dialogue_tests)

    add_executable(provider_tests tests/ProviderTests.cpp)
    target_include_directories(provider_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
    # httplib должен иметь те же TLS-макросы в тесте и библиотеке (ODR).
    target_compile_definitions(provider_tests PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(provider_tests PRIVATE LLM::Orchestrator ssl crypto)
    if (WIN32)
        target_compile_definitions(provider_tests PRIVATE _WIN32_WINNT=0x0A00 WINVER=0x0A00)
    endif()
    foreach(group wire protocol network stream)
        add_test(NAME provider_${group} COMMAND provider_tests ${group})
        set_tests_properties(provider_${group} PROPERTIES TIMEOUT 30)
    endforeach()

endif()
