# LlamaCog - OpenCog AtomSpace integration for llama.cpp
#
# This CMakeLists.txt builds the LlamaCog library and examples.

# LlamaCog library sources
set(LLAMACOG_SOURCES
    types.cpp
    atomspace.cpp
    bridge.cpp
    knowledge.cpp
    llamacog.cpp
)

# Header files
set(LLAMACOG_HEADERS
    ${CMAKE_SOURCE_DIR}/include/llamacog/types.h
    ${CMAKE_SOURCE_DIR}/include/llamacog/atomspace.h
    ${CMAKE_SOURCE_DIR}/include/llamacog/bridge.h
    ${CMAKE_SOURCE_DIR}/include/llamacog/knowledge.h
    ${CMAKE_SOURCE_DIR}/include/llamacog/llamacog.h
)

# Create the LlamaCog library
add_library(llamacog STATIC ${LLAMACOG_SOURCES} ${LLAMACOG_HEADERS})

target_include_directories(llamacog PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/llamacog
)

# Link against llama library
target_link_libraries(llamacog PUBLIC llama common)

# C++17 is required
target_compile_features(llamacog PUBLIC cxx_std_17)

# Platform-specific settings
if(WIN32)
    target_compile_definitions(llamacog PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# Optional: Link against full OpenCog AtomSpace if available
option(LLAMACOG_USE_OPENCOG "Use full OpenCog AtomSpace library" OFF)

if(LLAMACOG_USE_OPENCOG)
    find_package(AtomSpace)
    if(AtomSpace_FOUND)
        message(STATUS "Using OpenCog AtomSpace")
        target_link_libraries(llamacog PUBLIC AtomSpace::atomspace)
        target_compile_definitions(llamacog PUBLIC LLAMACOG_USE_OPENCOG)
    else()
        message(WARNING "OpenCog AtomSpace not found, using embedded implementation")
    endif()
endif()

# Install targets
install(TARGETS llamacog
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY ${CMAKE_SOURCE_DIR}/include/llamacog
    DESTINATION include
)
