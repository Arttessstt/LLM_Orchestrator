cmake_minimum_required(VERSION 3.20)
project(OrchestratorConsumer LANGUAGES C CXX)

if (NOT DEFINED LLM_ORCHESTRATOR_SOURCE_DIR)
    message(FATAL_ERROR "Set LLM_ORCHESTRATOR_SOURCE_DIR to the LLM-orchestrator source directory")
endif()

add_subdirectory("${LLM_ORCHESTRATOR_SOURCE_DIR}" orchestrator EXCLUDE_FROM_ALL)

add_executable(orchestrator_consumer main.cpp)
target_link_libraries(orchestrator_consumer PRIVATE LLM::Orchestrator)
