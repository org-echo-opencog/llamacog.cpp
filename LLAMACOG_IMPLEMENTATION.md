# LlamaCog.cpp Implementation Plan

## Overview

LlamaCog.cpp integrates OpenCog's AtomSpace cognitive architecture with llama.cpp's efficient LLM inference engine. This enables:

- **Knowledge-grounded LLM inference**: LLM outputs represented as Atoms for reasoning
- **Cognitive memory**: Persistent knowledge graphs that inform LLM context
- **Hybrid reasoning**: Combine neural (LLM) and symbolic (AtomSpace) reasoning
- **Attention-guided generation**: Use AtomSpace attention values to guide inference

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        LlamaCog API                             │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────────┐    ┌──────────────────────────────────┐  │
│  │   llama.cpp      │◄──►│     Cognitive Bridge Layer       │  │
│  │   LLM Inference  │    │  (llamacog_bridge.h/cpp)         │  │
│  └──────────────────┘    └──────────────────────────────────┘  │
│           │                            │                        │
│           ▼                            ▼                        │
│  ┌──────────────────┐    ┌──────────────────────────────────┐  │
│  │  GGML Tensors    │    │      AtomSpace Integration       │  │
│  │  (Embeddings)    │◄──►│   (llamacog_atomspace.h/cpp)     │  │
│  └──────────────────┘    └──────────────────────────────────┘  │
│                                        │                        │
│                                        ▼                        │
│                          ┌──────────────────────────────────┐  │
│                          │     Knowledge Representation     │  │
│                          │   (llamacog_knowledge.h/cpp)     │  │
│                          └──────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Implementation Phases

### Phase 1: Core Integration Layer (Current)
- [x] Fork and prepare llama.cpp codebase
- [ ] Create AtomSpace integration headers
- [ ] Implement cognitive bridge layer
- [ ] Add knowledge representation types
- [ ] Create CMake build integration

### Phase 2: Cognitive Context System
- [ ] Implement context atoms for conversation history
- [ ] Add attention value propagation
- [ ] Create truth value integration for uncertainty
- [ ] Build memory consolidation mechanisms

### Phase 3: Hybrid Reasoning
- [ ] Pattern matching on LLM outputs
- [ ] Rule-based inference enhancement
- [ ] Probabilistic logic integration
- [ ] Cognitive synergy mechanisms

### Phase 4: Applications & Tools
- [ ] Cognitive chat server
- [ ] Knowledge extraction tools
- [ ] AtomSpace visualization for LLM reasoning
- [ ] Benchmark suite

## Core Components

### 1. AtomSpace Types for LLM (`include/llamacog/types.h`)

```cpp
// Atom types for LLM integration
CONCEPT_NODE      // Represents tokens, concepts
SENTENCE_LINK     // Represents generated sentences
CONTEXT_LINK      // Links context atoms
EMBEDDING_VALUE   // Stores embedding vectors
INFERENCE_LINK    // Represents inference chains
```

### 2. Cognitive Bridge (`src/llamacog/bridge.cpp`)

The bridge layer connects llama.cpp inference with AtomSpace:
- Converts tokens to ConceptNodes
- Maps embeddings to EmbeddingValues
- Propagates attention through AtomSpace
- Retrieves relevant context from knowledge graph

### 3. Knowledge Representation (`src/llamacog/knowledge.cpp`)

Converts between:
- LLM token sequences ↔ AtomSpace sentence structures
- Embedding vectors ↔ FloatValue atoms
- Attention patterns ↔ AttentionValue
- Logits/probabilities ↔ TruthValue

## API Design

### C API (for compatibility)

```c
// Initialize cognitive-enhanced model
llamacog_context * llamacog_init(const char * model_path, llamacog_params params);

// Add knowledge to AtomSpace
void llamacog_add_knowledge(llamacog_context * ctx, const char * knowledge);

// Generate with cognitive enhancement
int llamacog_generate(llamacog_context * ctx, const char * prompt, char * output, int max_len);

// Query AtomSpace for relevant context
char * llamacog_query_context(llamacog_context * ctx, const char * query);

// Free resources
void llamacog_free(llamacog_context * ctx);
```

### C++ API

```cpp
namespace llamacog {
    class CognitiveModel {
    public:
        CognitiveModel(const std::string& model_path, const Config& config);

        // Knowledge management
        void addKnowledge(const std::string& knowledge);
        void addAtom(const Atom& atom);

        // Generation with cognitive enhancement
        std::string generate(const std::string& prompt, const GenerateParams& params);

        // AtomSpace queries
        std::vector<Atom> queryContext(const std::string& query);

        // Attention and truth values
        AttentionValue getAttention(const Atom& atom);
        TruthValue getTruthValue(const Atom& atom);
    };
}
```

## Directory Structure

```
llamacog.cpp/
├── include/
│   └── llamacog/
│       ├── llamacog.h          # Main public API
│       ├── types.h             # Atom types and structures
│       ├── bridge.h            # Cognitive bridge interface
│       ├── atomspace.h         # AtomSpace integration
│       └── knowledge.h         # Knowledge representation
├── src/
│   └── llamacog/
│       ├── llamacog.cpp        # Main implementation
│       ├── bridge.cpp          # Bridge layer
│       ├── atomspace.cpp       # AtomSpace integration
│       └── knowledge.cpp       # Knowledge converters
├── examples/
│   └── llamacog/
│       ├── cognitive-chat.cpp  # Example chat with knowledge
│       └── knowledge-extract.cpp # Knowledge extraction demo
└── tests/
    └── llamacog/
        ├── test-bridge.cpp
        ├── test-atomspace.cpp
        └── test-knowledge.cpp
```

## Build Configuration

```cmake
# Enable LlamaCog integration
option(LLAMA_LLAMACOG "Enable OpenCog AtomSpace integration" OFF)

if (LLAMA_LLAMACOG)
    find_package(AtomSpace QUIET)
    if (AtomSpace_FOUND)
        target_link_libraries(llama PRIVATE AtomSpace::atomspace)
        target_compile_definitions(llama PRIVATE LLAMA_LLAMACOG)
    else()
        # Use embedded lightweight AtomSpace implementation
        add_subdirectory(src/llamacog/atomspace-lite)
    endif()
endif()
```

## Dependencies

### Required
- llama.cpp (base)
- C++17 compiler

### Optional
- OpenCog AtomSpace (full integration)
- CogUtil (OpenCog utilities)

### Embedded (no external deps)
- AtomSpace-Lite: Lightweight embedded implementation for standalone use

## Usage Examples

### Basic Cognitive Chat

```cpp
#include "llamacog/llamacog.h"

int main() {
    llamacog::CognitiveModel model("model.gguf", {
        .n_ctx = 4096,
        .use_atomspace = true,
        .knowledge_file = "knowledge.scm"
    });

    // Add domain knowledge
    model.addKnowledge("(Inheritance (Concept \"cat\") (Concept \"animal\"))");
    model.addKnowledge("(Inheritance (Concept \"dog\") (Concept \"animal\"))");

    // Generate with knowledge-grounded reasoning
    auto response = model.generate("What do cats and dogs have in common?", {
        .use_knowledge = true,
        .max_tokens = 256
    });

    std::cout << response << std::endl;
    return 0;
}
```

### Knowledge Extraction

```cpp
#include "llamacog/llamacog.h"

int main() {
    llamacog::CognitiveModel model("model.gguf", {});

    // Extract knowledge from text
    auto atoms = model.extractKnowledge(
        "Paris is the capital of France. France is in Europe."
    );

    // Atoms now contains:
    // (Evaluation (Predicate "capital-of")
    //   (List (Concept "Paris") (Concept "France")))
    // (Inheritance (Concept "France") (Concept "Europe"))

    for (const auto& atom : atoms) {
        std::cout << atom.to_string() << std::endl;
    }
    return 0;
}
```

## Testing

```bash
# Build with LlamaCog support
cmake -B build -DLLAMA_LLAMACOG=ON
cmake --build build

# Run tests
ctest --test-dir build -R llamacog

# Run example
./build/bin/llamacog-chat -m model.gguf -k knowledge.scm
```

## Contributing

1. Follow llama.cpp coding standards
2. Add tests for new functionality
3. Update documentation
4. Submit PR to `claude/next-phase-implementation-*` branch

## License

MIT License (same as llama.cpp)
