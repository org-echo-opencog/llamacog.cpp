/**
 * @file types.cpp
 * @brief Implementation of LlamaCog type utilities
 */

#include "llamacog/types.h"
#include <cmath>
#include <algorithm>

// C API implementation

llamacog_params llamacog_params_default(void) {
    llamacog_params params = {};

    // Model defaults
    params.model_path = nullptr;
    params.n_ctx = 4096;
    params.n_batch = 512;
    params.n_threads = 4;
    params.n_gpu_layers = 0;

    // AtomSpace defaults
    params.use_atomspace = true;
    params.knowledge_file = nullptr;
    params.atomspace_size = 100000;
    params.persist_atomspace = false;

    // Cognitive defaults
    params.attention_threshold = 0.0f;
    params.similarity_threshold = 0.7f;
    params.max_context_atoms = 100;
    params.use_attention_allocation = true;

    // Generation defaults
    params.temperature = 0.7f;
    params.max_tokens = 256;
    params.use_knowledge_grounding = true;

    return params;
}

// C++ implementation

namespace llamacog {

// --- TruthValue ---

TruthValue TruthValue::merge(const TruthValue& other) const {
    // Simple truth value revision formula
    // Based on OpenCog's PLN revision rule
    if (confidence == 0.0f && other.confidence == 0.0f) {
        return TruthValue(0.5f, 0.0f);
    }

    float total_confidence = confidence + other.confidence;
    float merged_strength = (strength * confidence + other.strength * other.confidence) / total_confidence;

    // Confidence increases with evidence
    float merged_confidence = 1.0f - (1.0f - confidence) * (1.0f - other.confidence);

    // Merge evidence counts
    int64_t merged_count = count + other.count;

    return TruthValue(merged_strength, merged_confidence, merged_count);
}

// --- EmbeddingValue ---

float EmbeddingValue::cosineSimilarity(const EmbeddingValue& other) const {
    if (size() != other.size() || size() == 0) {
        return 0.0f;
    }

    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;

    for (size_t i = 0; i < size(); ++i) {
        dot += data_[i] * other.data_[i];
        norm_a += data_[i] * data_[i];
        norm_b += other.data_[i] * other.data_[i];
    }

    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 0.0f;
    }

    return dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

float EmbeddingValue::l2Distance(const EmbeddingValue& other) const {
    if (size() != other.size()) {
        return std::numeric_limits<float>::max();
    }

    float sum = 0.0f;
    for (size_t i = 0; i < size(); ++i) {
        float diff = data_[i] - other.data_[i];
        sum += diff * diff;
    }

    return std::sqrt(sum);
}

// --- Atom Type Names ---

static const char* atom_type_names[] = {
    // Base types (0-9)
    "Node",           // 0
    "Link",           // 1
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,

    // Node types (10-19)
    "ConceptNode",    // 10
    "PredicateNode",  // 11
    "VariableNode",   // 12
    "NumberNode",     // 13
    "AnchorNode",     // 14
    "SchemaNode",     // 15
    nullptr, nullptr, nullptr, nullptr,

    // LLM-specific nodes (20-29)
    "TokenNode",      // 20
    "EmbeddingNode",  // 21
    "PromptNode",     // 22
    "ResponseNode",   // 23
};

static const size_t num_node_names = sizeof(atom_type_names) / sizeof(atom_type_names[0]);

static const struct {
    int type;
    const char* name;
} link_type_names[] = {
    {100, "InheritanceLink"},
    {101, "SimilarityLink"},
    {102, "EvaluationLink"},
    {103, "ListLink"},
    {104, "SetLink"},
    {105, "ContextLink"},
    {106, "ReferenceLink"},
    {110, "SentenceLink"},
    {111, "AttentionLink"},
    {112, "InferenceLink"},
    {113, "MemoryLink"},
    {114, "ReasoningLink"},
    {120, "SequentialLink"},
    {121, "BindLink"},
};

static const size_t num_link_names = sizeof(link_type_names) / sizeof(link_type_names[0]);

const char* atomTypeName(AtomType type) {
    auto t = static_cast<size_t>(type);

    // Check node types
    if (t < num_node_names && atom_type_names[t] != nullptr) {
        return atom_type_names[t];
    }

    // Check link types
    for (size_t i = 0; i < num_link_names; ++i) {
        if (link_type_names[i].type == static_cast<int>(t)) {
            return link_type_names[i].name;
        }
    }

    return "UnknownType";
}

// --- Config ---

llamacog_params Config::toParams() const {
    llamacog_params params = llamacog_params_default();

    params.n_ctx = n_ctx;
    params.n_batch = n_batch;
    params.n_threads = n_threads;
    params.n_gpu_layers = n_gpu_layers;

    params.use_atomspace = use_atomspace;
    params.atomspace_size = atomspace_size;
    params.persist_atomspace = persist_atomspace;

    params.attention_threshold = attention_threshold;
    params.similarity_threshold = similarity_threshold;
    params.max_context_atoms = max_context_atoms;
    params.use_attention_allocation = use_attention_allocation;

    params.temperature = temperature;
    params.max_tokens = max_tokens;
    params.use_knowledge_grounding = use_knowledge_grounding;

    return params;
}

} // namespace llamacog
