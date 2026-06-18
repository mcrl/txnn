add_executable(research_topology_export export_topology.cpp)
target_compile_definitions(research_topology_export PRIVATE RESEARCH_COMMON_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(research_topology_export PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/tt_metal ${PROJECT_SOURCE_DIR}/tt_metal/api/tt-metalium)
target_link_libraries(research_topology_export PRIVATE TT::Metalium)
