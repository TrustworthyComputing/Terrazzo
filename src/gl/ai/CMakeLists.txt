find_package(nlohmann_json 3.11.3 CONFIG QUIET)
if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    FetchContent_Declare(nlohmann_json GIT_REPOSITORY https://github.com/nlohmann/json.git
                         GIT_TAG 9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03 EXCLUDE_FROM_ALL)  # v3.11.3
    FetchContent_MakeAvailable(nlohmann_json)
endif()
# OpenBLAS: dgesv for the minimax fits (bench_llama: dgemm for the reference LM head).
find_library(OPENBLAS_LIBRARY openblas REQUIRED)

add_library(gl_ai_lib gl_ai_argmax.cpp gl_ai_attention.cpp gl_ai_feed_forward.cpp gl_ai_layernorm.cpp
            gl_ai_linear.cpp gl_ai_model.cpp)
target_link_libraries(gl_ai_lib PUBLIC cuda_gl_lib nlohmann_json::nlohmann_json PRIVATE ${OPENBLAS_LIBRARY})
add_library(gl_bert_lib bert/gl_bert.cpp bert/gl_bert_data.cpp)
target_link_libraries(gl_bert_lib PUBLIC gl_ai_lib)
add_library(gl_llama_lib llama3-8b/gl_llama.cpp llama3-8b/gl_llama_data.cpp)
target_link_libraries(gl_llama_lib PUBLIC gl_ai_lib)
