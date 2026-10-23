add_library(ttnn_op_experimental_optimized_attention_prefill OBJECT)
add_library(TTNN::Ops::Experimental::OptimizedAttentionPrefill ALIAS ttnn_op_experimental_optimized_attention_prefill)

tt_reuse_precompile_headers(ttnn_op_experimental_optimized_attention_prefill TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_optimized_attention_prefill)

target_sources(
    ttnn_op_experimental_optimized_attention_prefill
    PRIVATE
        kernel/optimized_rotary_embedding_prefill.cpp
        kernel/optimized_attention_prefill.cpp
        kernel/optimized_qkv_head.cpp
        kernel/optimized_attention_prefill_device_operation.cpp
        kernel/optimized_attention_prefill_placement.cpp
        kernel/optimized_attention_prefill_program_factory.cpp
)

target_include_directories(
    ttnn_op_experimental_optimized_attention_prefill
    PUBLIC
        ${PROJECT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${PROJECT_SOURCE_DIR}/tt_metal/api/tt-metalium
)

target_link_libraries(
    ttnn_op_experimental_optimized_attention_prefill
    PRIVATE
        TT::Metalium
    PUBLIC
        TTNN::Core
        TTNN::Ops::Experimental::Transformer
        TTNN::Ops::Eltwise::Unary
        TTNN::Ops::Transformer
        TTNN::Ops::Normalization
)

target_link_libraries(ttnncpp PRIVATE TTNN::Ops::Experimental::OptimizedAttentionPrefill)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE kernel/optimized_attention_prefill_nanobind.cpp)
    target_include_directories(ttnn PRIVATE ${PROJECT_SOURCE_DIR})
endif()
