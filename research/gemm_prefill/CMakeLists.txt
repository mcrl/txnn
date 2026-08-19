if(ENABLE_TTNN_SHARED_SUBLIBS)
    add_library(ttnn_op_experimental_optimized_gemm SHARED)
else()
    add_library(ttnn_op_experimental_optimized_gemm OBJECT)
endif()
add_library(TTNN::Ops::Experimental::OptimizedGemm ALIAS ttnn_op_experimental_optimized_gemm)

tt_reuse_precompile_headers(ttnn_op_experimental_optimized_gemm TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_optimized_gemm)

target_sources(
    ttnn_op_experimental_optimized_gemm
    PRIVATE
        kernel/optimized_gemm.cpp
        kernel/optimized_gemm_device_operation.cpp
        kernel/optimized_gemm_program_factory.cpp
)

target_include_directories(
    ttnn_op_experimental_optimized_gemm
    PUBLIC
        ${PROJECT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${PROJECT_SOURCE_DIR}/tt_metal/api/tt-metalium
)
target_link_libraries(
    ttnn_op_experimental_optimized_gemm
    PRIVATE
        TT::Metalium
        TTNN::Ops::Matmul
    PUBLIC
        TTNN::Core
)

target_link_libraries(ttnncpp PRIVATE TTNN::Ops::Experimental::OptimizedGemm)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE kernel/optimized_gemm_nanobind.cpp)
    target_include_directories(ttnn PRIVATE ${PROJECT_SOURCE_DIR})
endif()
