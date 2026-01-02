/**
 * @file types.h
 * @brief Core types for LlamaCog OpenCog integration
 *
 * Defines atom types, truth values, attention values, and other
 * fundamental data structures for cognitive LLM integration.
 */

#ifndef LLAMACOG_TYPES_H
#define LLAMACOG_TYPES_H

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <functional>

#ifdef __cplusplus
extern "C" {
#endif

// Forward declarations for C API
typedef struct llamacog_context llamacog_context;
typedef struct llamacog_atom llamacog_atom;
typedef struct llamacog_atomspace llamacog_atomspace;

/**
 * @brief Atom type identifiers
 *
 * Based on OpenCog atom type hierarchy, extended for LLM integration
 */
typedef enum llamacog_atom_type {
    // Base types
    LLAMACOG_ATOM_NODE = 0,
    LLAMACOG_ATOM_LINK = 1,

    // Node types
    LLAMACOG_CONCEPT_NODE     = 10,   // General concept (tokens, words)
    LLAMACOG_PREDICATE_NODE   = 11,   // Predicates for relations
    LLAMACOG_VARIABLE_NODE    = 12,   // Variables for pattern matching
    LLAMACOG_NUMBER_NODE      = 13,   // Numeric values
    LLAMACOG_ANCHOR_NODE      = 14,   // Named anchors
    LLAMACOG_SCHEMA_NODE      = 15,   // Executable schemas

    // LLM-specific node types
    LLAMACOG_TOKEN_NODE       = 20,   // Raw token (tied to tokenizer)
    LLAMACOG_EMBEDDING_NODE   = 21,   // Node with embedding vector
    LLAMACOG_PROMPT_NODE      = 22,   // Prompt template
    LLAMACOG_RESPONSE_NODE    = 23,   // Generated response

    // Link types
    LLAMACOG_INHERITANCE_LINK = 100,  // A inherits from B
    LLAMACOG_SIMILARITY_LINK  = 101,  // Symmetric similarity
    LLAMACOG_EVALUATION_LINK  = 102,  // Predicate evaluation
    LLAMACOG_LIST_LINK        = 103,  // Ordered list
    LLAMACOG_SET_LINK         = 104,  // Unordered set
    LLAMACOG_CONTEXT_LINK     = 105,  // Context relationship
    LLAMACOG_REFERENCE_LINK   = 106,  // Reference to external data

    // LLM-specific link types
    LLAMACOG_SENTENCE_LINK    = 110,  // Sentence structure
    LLAMACOG_ATTENTION_LINK   = 111,  // Attention relationship
    LLAMACOG_INFERENCE_LINK   = 112,  // Inference chain
    LLAMACOG_MEMORY_LINK      = 113,  // Memory association
    LLAMACOG_REASONING_LINK   = 114,  // Reasoning step

    // Control links
    LLAMACOG_SEQUENTIAL_LINK  = 120,  // Sequential execution
    LLAMACOG_BIND_LINK        = 121,  // Pattern binding

    LLAMACOG_ATOM_TYPE_MAX    = 255
} llamacog_atom_type;

/**
 * @brief Truth value representing confidence and strength
 *
 * Based on OpenCog's Simple Truth Value (STV)
 */
typedef struct llamacog_truth_value {
    float strength;     // [0,1] - probability/confidence
    float confidence;   // [0,1] - certainty of the strength
    int64_t count;      // Evidence count (for counting TV)
} llamacog_truth_value;

/**
 * @brief Attention value for importance and STI/LTI
 *
 * Based on OpenCog's ECAN (Economic Attention Networks)
 */
typedef struct llamacog_attention_value {
    int16_t sti;        // Short-term importance [-32768, 32767]
    int16_t lti;        // Long-term importance [-32768, 32767]
    uint16_t vlti;      // Very-long-term importance [0, 65535]
} llamacog_attention_value;

/**
 * @brief Embedding value for storing vector representations
 */
typedef struct llamacog_embedding_value {
    float * data;       // Embedding vector data
    size_t size;        // Vector dimension
} llamacog_embedding_value;

/**
 * @brief Configuration parameters for LlamaCog
 */
typedef struct llamacog_params {
    // Model parameters
    const char * model_path;        // Path to GGUF model
    int32_t n_ctx;                  // Context size
    int32_t n_batch;                // Batch size
    int32_t n_threads;              // Number of threads
    int32_t n_gpu_layers;           // Layers to offload to GPU

    // AtomSpace parameters
    bool use_atomspace;             // Enable AtomSpace integration
    const char * knowledge_file;    // Path to knowledge file (.scm)
    size_t atomspace_size;          // Initial AtomSpace size hint
    bool persist_atomspace;         // Persist AtomSpace to disk

    // Cognitive parameters
    float attention_threshold;      // Minimum attention for retrieval
    float similarity_threshold;     // Minimum similarity for matching
    int32_t max_context_atoms;      // Maximum atoms in context
    bool use_attention_allocation;  // Enable ECAN attention allocation

    // Generation parameters
    float temperature;              // Sampling temperature
    int32_t max_tokens;             // Maximum tokens to generate
    bool use_knowledge_grounding;   // Ground generation in AtomSpace
} llamacog_params;

/**
 * @brief Get default parameters
 */
llamacog_params llamacog_params_default(void);

/**
 * @brief Atom handle (reference to atom in AtomSpace)
 */
typedef uint64_t llamacog_handle;

#define LLAMACOG_INVALID_HANDLE ((llamacog_handle)0)

/**
 * @brief Callback for atom iteration
 */
typedef bool (*llamacog_atom_callback)(llamacog_handle handle, void * user_data);

/**
 * @brief Callback for generation tokens
 */
typedef bool (*llamacog_token_callback)(const char * token, void * user_data);

#ifdef __cplusplus
}
#endif

// C++ API
#ifdef __cplusplus

#include <optional>
#include <variant>
#include <span>

namespace llamacog {

/**
 * @brief Truth value with probabilistic semantics
 */
struct TruthValue {
    float strength   = 1.0f;
    float confidence = 0.0f;
    int64_t count    = 0;

    TruthValue() = default;
    TruthValue(float s, float c) : strength(s), confidence(c) {}
    TruthValue(float s, float c, int64_t n) : strength(s), confidence(c), count(n) {}

    // Merge two truth values (revision)
    TruthValue merge(const TruthValue& other) const;

    // Convert to/from C struct
    operator llamacog_truth_value() const {
        return {strength, confidence, count};
    }
    TruthValue(const llamacog_truth_value& tv)
        : strength(tv.strength), confidence(tv.confidence), count(tv.count) {}

    bool operator==(const TruthValue& other) const {
        return strength == other.strength && confidence == other.confidence;
    }
};

/**
 * @brief Attention value for ECAN
 */
struct AttentionValue {
    int16_t sti  = 0;   // Short-term importance
    int16_t lti  = 0;   // Long-term importance
    uint16_t vlti = 0;  // Very-long-term importance

    AttentionValue() = default;
    AttentionValue(int16_t s, int16_t l, uint16_t v = 0) : sti(s), lti(l), vlti(v) {}

    operator llamacog_attention_value() const {
        return {sti, lti, vlti};
    }
    AttentionValue(const llamacog_attention_value& av)
        : sti(av.sti), lti(av.lti), vlti(av.vlti) {}

    // Check if atom is in attentional focus
    bool inAttentionalFocus(int16_t threshold = 0) const {
        return sti >= threshold;
    }
};

/**
 * @brief Embedding vector wrapper
 */
class EmbeddingValue {
public:
    EmbeddingValue() = default;
    explicit EmbeddingValue(size_t dim) : data_(dim) {}
    EmbeddingValue(const float* data, size_t size) : data_(data, data + size) {}
    EmbeddingValue(std::vector<float> data) : data_(std::move(data)) {}

    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }
    size_t size() const { return data_.size(); }

    float& operator[](size_t i) { return data_[i]; }
    float operator[](size_t i) const { return data_[i]; }

    // Cosine similarity
    float cosineSimilarity(const EmbeddingValue& other) const;

    // L2 distance
    float l2Distance(const EmbeddingValue& other) const;

private:
    std::vector<float> data_;
};

/**
 * @brief Atom type enumeration (C++ enum class)
 */
enum class AtomType : uint8_t {
    // Base types
    Node = LLAMACOG_ATOM_NODE,
    Link = LLAMACOG_ATOM_LINK,

    // Node types
    ConceptNode    = LLAMACOG_CONCEPT_NODE,
    PredicateNode  = LLAMACOG_PREDICATE_NODE,
    VariableNode   = LLAMACOG_VARIABLE_NODE,
    NumberNode     = LLAMACOG_NUMBER_NODE,
    AnchorNode     = LLAMACOG_ANCHOR_NODE,
    SchemaNode     = LLAMACOG_SCHEMA_NODE,

    // LLM-specific nodes
    TokenNode      = LLAMACOG_TOKEN_NODE,
    EmbeddingNode  = LLAMACOG_EMBEDDING_NODE,
    PromptNode     = LLAMACOG_PROMPT_NODE,
    ResponseNode   = LLAMACOG_RESPONSE_NODE,

    // Link types
    InheritanceLink = LLAMACOG_INHERITANCE_LINK,
    SimilarityLink  = LLAMACOG_SIMILARITY_LINK,
    EvaluationLink  = LLAMACOG_EVALUATION_LINK,
    ListLink        = LLAMACOG_LIST_LINK,
    SetLink         = LLAMACOG_SET_LINK,
    ContextLink     = LLAMACOG_CONTEXT_LINK,
    ReferenceLink   = LLAMACOG_REFERENCE_LINK,

    // LLM-specific links
    SentenceLink   = LLAMACOG_SENTENCE_LINK,
    AttentionLink  = LLAMACOG_ATTENTION_LINK,
    InferenceLink  = LLAMACOG_INFERENCE_LINK,
    MemoryLink     = LLAMACOG_MEMORY_LINK,
    ReasoningLink  = LLAMACOG_REASONING_LINK,

    // Control links
    SequentialLink = LLAMACOG_SEQUENTIAL_LINK,
    BindLink       = LLAMACOG_BIND_LINK,
};

/**
 * @brief Check if type is a node type
 */
inline bool isNode(AtomType type) {
    auto t = static_cast<uint8_t>(type);
    return t == 0 || (t >= 10 && t < 100);
}

/**
 * @brief Check if type is a link type
 */
inline bool isLink(AtomType type) {
    auto t = static_cast<uint8_t>(type);
    return t == 1 || t >= 100;
}

/**
 * @brief Get string name for atom type
 */
const char* atomTypeName(AtomType type);

/**
 * @brief Configuration for LlamaCog
 */
struct Config {
    // Model configuration
    std::string model_path;
    int32_t n_ctx          = 4096;
    int32_t n_batch        = 512;
    int32_t n_threads      = 4;
    int32_t n_gpu_layers   = 0;

    // AtomSpace configuration
    bool use_atomspace           = true;
    std::string knowledge_file;
    size_t atomspace_size        = 100000;
    bool persist_atomspace       = false;

    // Cognitive parameters
    float attention_threshold    = 0.0f;
    float similarity_threshold   = 0.7f;
    int32_t max_context_atoms    = 100;
    bool use_attention_allocation = true;

    // Generation parameters
    float temperature            = 0.7f;
    int32_t max_tokens          = 256;
    bool use_knowledge_grounding = true;

    // Convert to C struct
    llamacog_params toParams() const;
};

/**
 * @brief Generation parameters
 */
struct GenerateParams {
    int32_t max_tokens          = 256;
    float temperature           = 0.7f;
    float top_p                 = 0.9f;
    int32_t top_k               = 40;
    float repeat_penalty        = 1.1f;
    bool use_knowledge          = true;
    int32_t knowledge_depth     = 2;    // Hops in knowledge graph
    std::vector<std::string> stop_tokens;
};

} // namespace llamacog

#endif // __cplusplus

#endif // LLAMACOG_TYPES_H
