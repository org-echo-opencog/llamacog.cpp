# LlamaCog Examples

# Cognitive Chat example
add_executable(llamacog-chat cognitive-chat.cpp)
target_link_libraries(llamacog-chat PRIVATE llamacog llama common)
target_include_directories(llamacog-chat PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/common
)
install(TARGETS llamacog-chat RUNTIME DESTINATION bin)

# Knowledge Extraction example
add_executable(llamacog-extract knowledge-extract.cpp)
target_link_libraries(llamacog-extract PRIVATE llamacog llama common)
target_include_directories(llamacog-extract PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/common
)
install(TARGETS llamacog-extract RUNTIME DESTINATION bin)
