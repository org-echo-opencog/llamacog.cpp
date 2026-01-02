/**
 * @file bridge.h
 * @brief Bridge layer connecting llama.cpp with AtomSpace
 *
 * The bridge provides:
 * - Token to atom conversion
 * - Embedding synchronization
 * - Context retrieval from knowledge graph
 * - Attention value propagation
 */

#ifndef LLAMACOG_BRIDGE_H
#define LLAMACOG_BRIDGE_H

#include "types.h"
#include "atomspace.h"

#ifdef __cplusplus
extern "C" {
#endif

// Forward declarations
struct llama_context;
struct llama_model;

/**
 * @brief Bridge state between llama.cpp and AtomSpace
 */
typedef struct llamacog_bridge llamacog_bridge;

/**
 * @brief Create a bridge between llama context and AtomSpace
 * @param lctx llama.cpp context
 * @param as AtomSpace
 * @return Bridge instance, or NULL on failure
 */
llamacog_bridge * llamacog_bridge_create(
    struct llama_context * lctx,
    llamacog_atomspace * as
);

/**
 * @brief Destroy bridge and free resources
 */
void llamacog_bridge_destroy(llamacog_bridge * bridge);

// --- Token/Atom Conversion ---

/**
 * @brief Convert token ID to atom handle
 * @param bridge Bridge instance
 * @param token Token ID from llama.cpp
 * @return Handle to TokenNode, creating if necessary
 */
llamacog_handle llamacog_token_to_atom(
    llamacog_bridge * bridge,
    int32_t token
);

/**
 * @brief Convert atom handle to token ID
 * @param bridge Bridge instance
 * @param handle Handle to TokenNode
 * @return Token ID, or -1 if not a token node
 */
int32_t llamacog_atom_to_token(
    const llamacog_bridge * bridge,
    llamacog_handle handle
);

/**
 * @brief Convert token sequence to sentence link
 * @param bridge Bridge instance
 * @param tokens Array of token IDs
 * @param n_tokens Number of tokens
 * @return Handle to SentenceLink
 */
llamacog_handle llamacog_tokens_to_sentence(
    llamacog_bridge * bridge,
    const int32_t * tokens,
    size_t n_tokens
);

/**
 * @brief Convert text to concept node
 * @param bridge Bridge instance
 * @param text Text string
 * @return Handle to ConceptNode
 */
llamacog_handle llamacog_text_to_concept(
    llamacog_bridge * bridge,
    const char * text
);

// --- Embedding Synchronization ---

/**
 * @brief Compute and store embedding for token
 * @param bridge Bridge instance
 * @param token Token ID
 * @return 0 on success, -1 on failure
 */
int llamacog_compute_token_embedding(
    llamacog_bridge * bridge,
    int32_t token
);

/**
 * @brief Compute and store embedding for text
 * @param bridge Bridge instance
 * @param text Text to embed
 * @param handle Output handle (ConceptNode or EmbeddingNode)
 * @return 0 on success, -1 on failure
 */
int llamacog_compute_text_embedding(
    llamacog_bridge * bridge,
    const char * text,
    llamacog_handle * handle
);

/**
 * @brief Sync embeddings from llama context to AtomSpace
 * @param bridge Bridge instance
 * @param tokens Tokens to sync
 * @param n_tokens Number of tokens
 * @return Number of embeddings synced
 */
int llamacog_sync_embeddings(
    llamacog_bridge * bridge,
    const int32_t * tokens,
    size_t n_tokens
);

// --- Context Retrieval ---

/**
 * @brief Retrieve relevant context from AtomSpace
 * @param bridge Bridge instance
 * @param query Query embedding or text
 * @param query_len Query length (0 if text)
 * @param is_embedding True if query is embedding, false if text
 * @param context Output buffer for context atoms
 * @param max_atoms Maximum atoms to retrieve
 * @param threshold Minimum relevance threshold
 * @return Number of atoms retrieved
 */
size_t llamacog_retrieve_context(
    llamacog_bridge * bridge,
    const void * query,
    size_t query_len,
    bool is_embedding,
    llamacog_handle * context,
    size_t max_atoms,
    float threshold
);

/**
 * @brief Convert context atoms to text for LLM prompt
 * @param bridge Bridge instance
 * @param context Array of context atom handles
 * @param n_atoms Number of atoms
 * @param buffer Output text buffer
 * @param buffer_size Buffer size
 * @return Length of generated text
 */
size_t llamacog_context_to_text(
    const llamacog_bridge * bridge,
    const llamacog_handle * context,
    size_t n_atoms,
    char * buffer,
    size_t buffer_size
);

// --- Attention Propagation ---

/**
 * @brief Propagate attention from token attention weights
 * @param bridge Bridge instance
 * @param tokens Token IDs
 * @param attention Attention weights (n_tokens x n_tokens)
 * @param n_tokens Number of tokens
 */
void llamacog_propagate_attention(
    llamacog_bridge * bridge,
    const int32_t * tokens,
    const float * attention,
    size_t n_tokens
);

/**
 * @brief Decay attention values (ECAN forgetting)
 * @param bridge Bridge instance
 * @param decay_factor Factor to multiply STI by (0-1)
 */
void llamacog_decay_attention(
    llamacog_bridge * bridge,
    float decay_factor
);

// --- Knowledge Integration ---

/**
 * @brief Add knowledge triple to AtomSpace
 * @param bridge Bridge instance
 * @param subject Subject text
 * @param predicate Predicate text
 * @param object Object text
 * @return Handle to created link
 */
llamacog_handle llamacog_add_triple(
    llamacog_bridge * bridge,
    const char * subject,
    const char * predicate,
    const char * object
);

/**
 * @brief Parse and add knowledge from text
 * @param bridge Bridge instance
 * @param text Knowledge text (Scheme or natural language)
 * @param format Format: "scm", "triples", "natural"
 * @return Number of atoms added
 */
int llamacog_add_knowledge(
    llamacog_bridge * bridge,
    const char * text,
    const char * format
);

/**
 * @brief Extract knowledge from LLM output
 * @param bridge Bridge instance
 * @param text LLM generated text
 * @param atoms Output buffer for created atoms
 * @param max_atoms Maximum atoms to create
 * @return Number of atoms extracted
 */
size_t llamacog_extract_knowledge(
    llamacog_bridge * bridge,
    const char * text,
    llamacog_handle * atoms,
    size_t max_atoms
);

// --- Inference Support ---

/**
 * @brief Create inference chain link
 * @param bridge Bridge instance
 * @param premises Array of premise handles
 * @param n_premises Number of premises
 * @param conclusion Conclusion handle
 * @return Handle to InferenceLink
 */
llamacog_handle llamacog_create_inference(
    llamacog_bridge * bridge,
    const llamacog_handle * premises,
    size_t n_premises,
    llamacog_handle conclusion
);

/**
 * @brief Get reasoning trace for atom
 * @param bridge Bridge instance
 * @param handle Atom handle
 * @param trace Output buffer for inference chain
 * @param max_depth Maximum inference depth
 * @return Length of trace
 */
size_t llamacog_get_reasoning_trace(
    const llamacog_bridge * bridge,
    llamacog_handle handle,
    llamacog_handle * trace,
    size_t max_depth
);

#ifdef __cplusplus
}
#endif

// C++ API
#ifdef __cplusplus

#include <string>
#include <vector>
#include <optional>

namespace llamacog {

/**
 * @brief Bridge between llama.cpp and AtomSpace
 */
class Bridge {
public:
    Bridge(struct llama_context* lctx, AtomSpace& atomspace);
    ~Bridge();

    // Non-copyable
    Bridge(const Bridge&) = delete;
    Bridge& operator=(const Bridge&) = delete;

    // --- Token/Atom Conversion ---

    Handle tokenToAtom(int32_t token);
    int32_t atomToToken(Handle h) const;
    Handle tokensToSentence(const std::vector<int32_t>& tokens);
    Handle textToConcept(const std::string& text);

    // --- Embedding Operations ---

    bool computeTokenEmbedding(int32_t token);
    std::optional<Handle> computeTextEmbedding(const std::string& text);
    int syncEmbeddings(const std::vector<int32_t>& tokens);

    // --- Context Retrieval ---

    /**
     * @brief Retrieve relevant atoms for query
     */
    std::vector<Handle> retrieveContext(
        const std::string& query,
        size_t max_atoms = 10,
        float threshold = 0.7f
    );

    std::vector<Handle> retrieveContext(
        const EmbeddingValue& query_embedding,
        size_t max_atoms = 10,
        float threshold = 0.7f
    );

    /**
     * @brief Convert context atoms to text
     */
    std::string contextToText(const std::vector<Handle>& context) const;

    // --- Attention Propagation ---

    void propagateAttention(
        const std::vector<int32_t>& tokens,
        const std::vector<float>& attention
    );

    void decayAttention(float decay_factor = 0.95f);

    // --- Knowledge Integration ---

    Handle addTriple(
        const std::string& subject,
        const std::string& predicate,
        const std::string& object
    );

    int addKnowledge(const std::string& text, const std::string& format = "scm");

    std::vector<Handle> extractKnowledge(const std::string& text);

    // --- Inference ---

    Handle createInference(
        const std::vector<Handle>& premises,
        Handle conclusion
    );

    std::vector<Handle> getReasoningTrace(Handle h, size_t max_depth = 5) const;

    // Access underlying C struct
    llamacog_bridge* raw() { return bridge_; }
    const llamacog_bridge* raw() const { return bridge_; }

private:
    llamacog_bridge* bridge_;
    AtomSpace& atomspace_;
};

} // namespace llamacog

#endif // __cplusplus

#endif // LLAMACOG_BRIDGE_H
