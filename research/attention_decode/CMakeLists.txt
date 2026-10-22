add_library(ttnn_op_experimental_optimized_attention OBJECT)
add_library(TTNN::Ops::Experimental::OptimizedAttention ALIAS ttnn_op_experimental_optimized_attention)

tt_reuse_precompile_headers(ttnn_op_experimental_optimized_attention TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_optimized_attention)

target_sources(
    ttnn_op_experimental_optimized_attention
    PRIVATE
        kernel/optimized_attention_decode.cpp
        kernel/optimized_attention_kv_cache.cpp
        kernel/optimized_attention_decode_device_operation.cpp
        kernel/optimized_attention_decode_program_factory.cpp
        kernel/optimized_attention_kv_cache_reorder_device_operation.cpp
        kernel/optimized_attention_kv_cache_reorder_program_factory.cpp
        kernel/optimized_attention_kv_cache_update_device_operation.cpp
        kernel/optimized_attention_kv_cache_update_program_factory.cpp
)

target_include_directories(
    ttnn_op_experimental_optimized_attention
    PUBLIC
        ${PROJECT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${PROJECT_SOURCE_DIR}/tt_metal/api/tt-metalium
)

target_link_libraries(
    ttnn_op_experimental_optimized_attention
    PRIVATE
        TT::Metalium
    PUBLIC
        TTNN::Core
)

target_link_libraries(ttnncpp PRIVATE TTNN::Ops::Experimental::OptimizedAttention)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE kernel/optimized_attention_nanobind.cpp)
    target_include_directories(ttnn PRIVATE ${PROJECT_SOURCE_DIR})
endif()
