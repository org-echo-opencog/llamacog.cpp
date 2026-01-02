/**
 * @file llamacog.h
 * @brief Main public API for LlamaCog
 *
 * LlamaCog integrates OpenCog's AtomSpace cognitive architecture
 * with llama.cpp's efficient LLM inference engine.
 *
 * Key features:
 * - Knowledge-grounded LLM inference
 * - Cognitive memory with persistent knowledge graphs
 * - Hybrid neural-symbolic reasoning
 * - Attention-guided generation
 *
 * @example
 * ```cpp
 * #include "llamacog/llamacog.h"
 *
 * llamacog::CognitiveModel model("model.gguf", {
 *     .n_ctx = 4096,
 *     .use_atomspace = true
 * });
 *
 * model.addKnowledge("(Inheritance (Concept \"cat\") (Concept \"animal\"))");
 * auto response = model.generate("What is a cat?", {.use_knowledge = true});
 * ```
 */

#ifndef LLAMACOG_H
#define LLAMACOG_H

#define LLAMACOG_VERSION_MAJOR 0
#define LLAMACOG_VERSION_MINOR 1
#define LLAMACOG_VERSION_PATCH 0
#define LLAMACOG_VERSION_STRING "0.1.0"

#include "types.h"
#include "atomspace.h"
#include "bridge.h"
#include "knowledge.h"

#ifdef __cplusplus
extern "C" {
#endif

// Forward declarations
struct llama_model;
struct llama_context;

/**
 * @brief Main LlamaCog context
 */
typedef struct llamacog_context {
    struct llama_model * model;
    struct llama_context * lctx;
    llamacog_atomspace * atomspace;
    llamacog_bridge * bridge;
    llamacog_knowledge * knowledge;
    llamacog_params params;
} llamacog_context;

// --- Initialization ---

/**
 * @brief Initialize LlamaCog system
 * @return 0 on success
 */
int llamacog_init_system(void);

/**
 * @brief Shutdown LlamaCog system
 */
void llamacog_shutdown_system(void);

/**
 * @brief Create LlamaCog context with model
 * @param model_path Path to GGUF model file
 * @param params Configuration parameters
 * @return Context, or NULL on failure
 */
llamacog_context * llamacog_create(
    const char * model_path,
    llamacog_params params
);

/**
 * @brief Create LlamaCog context from existing llama context
 * @param model llama model
 * @param lctx llama context
 * @param params Configuration parameters
 * @return Context, or NULL on failure
 */
llamacog_context * llamacog_create_from_llama(
    struct llama_model * model,
    struct llama_context * lctx,
    llamacog_params params
);

/**
 * @brief Destroy LlamaCog context
 */
void llamacog_destroy(llamacog_context * ctx);

// --- Knowledge Management ---

/**
 * @brief Add knowledge to AtomSpace
 * @param ctx LlamaCog context
 * @param knowledge Knowledge in Scheme format
 * @return Number of atoms added, or -1 on error
 */
int llamacog_add_knowledge_scm(
    llamacog_context * ctx,
    const char * knowledge
);

/**
 * @brief Load knowledge from file
 * @param ctx LlamaCog context
 * @param path Path to knowledge file
 * @return Number of atoms loaded, or -1 on error
 */
int llamacog_load_knowledge(
    llamacog_context * ctx,
    const char * path
);

/**
 * @brief Save knowledge to file
 * @param ctx LlamaCog context
 * @param path Path to output file
 * @return 0 on success, -1 on error
 */
int llamacog_save_knowledge(
    const llamacog_context * ctx,
    const char * path
);

/**
 * @brief Query knowledge base
 * @param ctx LlamaCog context
 * @param query Query in Scheme pattern format
 * @param results Output buffer for matching atoms
 * @param max_results Maximum results
 * @return Number of results
 */
size_t llamacog_query_knowledge(
    const llamacog_context * ctx,
    const char * query,
    llamacog_handle * results,
    size_t max_results
);

// --- Text Generation ---

/**
 * @brief Generation result
 */
typedef struct llamacog_generation {
    char * text;                    // Generated text
    size_t length;                  // Text length
    llamacog_handle * atoms;        // Atoms created during generation
    size_t n_atoms;                 // Number of atoms
    float * logprobs;               // Log probabilities (optional)
    size_t n_tokens;                // Number of tokens
} llamacog_generation;

/**
 * @brief Free generation result
 */
void llamacog_generation_free(llamacog_generation * gen);

/**
 * @brief Generate text with cognitive enhancement
 * @param ctx LlamaCog context
 * @param prompt Input prompt
 * @param max_tokens Maximum tokens to generate
 * @param callback Token callback (can be NULL)
 * @param user_data User data for callback
 * @return Generation result
 */
llamacog_generation * llamacog_generate(
    llamacog_context * ctx,
    const char * prompt,
    int32_t max_tokens,
    llamacog_token_callback callback,
    void * user_data
);

/**
 * @brief Generate with knowledge-grounded context
 * @param ctx LlamaCog context
 * @param prompt Input prompt
 * @param knowledge_query Query to retrieve relevant knowledge
 * @param max_tokens Maximum tokens
 * @param callback Token callback
 * @param user_data User data
 * @return Generation result
 */
llamacog_generation * llamacog_generate_with_knowledge(
    llamacog_context * ctx,
    const char * prompt,
    const char * knowledge_query,
    int32_t max_tokens,
    llamacog_token_callback callback,
    void * user_data
);

// --- Chat Interface ---

/**
 * @brief Chat message
 */
typedef struct llamacog_message {
    const char * role;    // "system", "user", "assistant"
    const char * content; // Message content
} llamacog_message;

/**
 * @brief Chat with cognitive enhancement
 * @param ctx LlamaCog context
 * @param messages Array of messages
 * @param n_messages Number of messages
 * @param max_tokens Maximum tokens
 * @param callback Token callback
 * @param user_data User data
 * @return Generation result
 */
llamacog_generation * llamacog_chat(
    llamacog_context * ctx,
    const llamacog_message * messages,
    size_t n_messages,
    int32_t max_tokens,
    llamacog_token_callback callback,
    void * user_data
);

// --- Embedding Operations ---

/**
 * @brief Compute embedding for text
 * @param ctx LlamaCog context
 * @param text Input text
 * @param embedding Output embedding buffer
 * @param size Buffer size (returns actual size)
 * @return 0 on success, -1 on error
 */
int llamacog_embed(
    llamacog_context * ctx,
    const char * text,
    float * embedding,
    size_t * size
);

/**
 * @brief Get embedding dimension
 */
size_t llamacog_embedding_dim(const llamacog_context * ctx);

// --- Reasoning ---

/**
 * @brief Perform inference step
 * @param ctx LlamaCog context
 * @param premises Array of premise handles
 * @param n_premises Number of premises
 * @param conclusion Output conclusion handle
 * @return Confidence of conclusion
 */
float llamacog_infer(
    llamacog_context * ctx,
    const llamacog_handle * premises,
    size_t n_premises,
    llamacog_handle * conclusion
);

/**
 * @brief Explain reasoning for conclusion
 * @param ctx LlamaCog context
 * @param conclusion Conclusion handle
 * @param buffer Output buffer for explanation
 * @param size Buffer size
 * @return Length of explanation
 */
size_t llamacog_explain(
    const llamacog_context * ctx,
    llamacog_handle conclusion,
    char * buffer,
    size_t size
);

// --- Utilities ---

/**
 * @brief Get version string
 */
const char * llamacog_version(void);

/**
 * @brief Get last error message
 */
const char * llamacog_last_error(void);

/**
 * @brief Set log callback
 */
typedef void (*llamacog_log_callback)(int level, const char * msg, void * user_data);
void llamacog_set_log_callback(llamacog_log_callback callback, void * user_data);

#ifdef __cplusplus
}
#endif

// C++ API
#ifdef __cplusplus

#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <optional>

namespace llamacog {

/**
 * @brief Chat message
 */
struct Message {
    std::string role;    // "system", "user", "assistant"
    std::string content;

    Message(std::string r, std::string c) : role(std::move(r)), content(std::move(c)) {}

    static Message system(const std::string& content) { return {"system", content}; }
    static Message user(const std::string& content) { return {"user", content}; }
    static Message assistant(const std::string& content) { return {"assistant", content}; }
};

/**
 * @brief Generation result
 */
struct GenerationResult {
    std::string text;
    std::vector<Handle> atoms;
    std::vector<float> logprobs;
    size_t n_tokens = 0;
};

/**
 * @brief Cognitive model - main interface
 */
class CognitiveModel {
public:
    /**
     * @brief Create model from GGUF file
     */
    CognitiveModel(const std::string& model_path, const Config& config = {});

    /**
     * @brief Create from existing llama context
     */
    CognitiveModel(struct llama_model* model, struct llama_context* lctx, const Config& config = {});

    ~CognitiveModel();

    // Non-copyable, movable
    CognitiveModel(const CognitiveModel&) = delete;
    CognitiveModel& operator=(const CognitiveModel&) = delete;
    CognitiveModel(CognitiveModel&& other) noexcept;
    CognitiveModel& operator=(CognitiveModel&& other) noexcept;

    // --- Knowledge Management ---

    /**
     * @brief Add knowledge in Scheme format
     */
    int addKnowledge(const std::string& scheme);

    /**
     * @brief Load knowledge from file
     */
    int loadKnowledge(const std::string& path);

    /**
     * @brief Save knowledge to file
     */
    bool saveKnowledge(const std::string& path) const;

    /**
     * @brief Add a concept
     */
    Handle addConcept(const std::string& name);

    /**
     * @brief Add inheritance relation
     */
    Handle addInheritance(const std::string& child, const std::string& parent);

    /**
     * @brief Add similarity relation
     */
    Handle addSimilarity(const std::string& a, const std::string& b);

    /**
     * @brief Add fact (evaluation)
     */
    Handle addFact(const std::string& predicate, const std::vector<std::string>& args);

    // --- Generation ---

    /**
     * @brief Generate text
     */
    std::string generate(const std::string& prompt, const GenerateParams& params = {});

    /**
     * @brief Generate with detailed result
     */
    GenerationResult generateDetailed(const std::string& prompt, const GenerateParams& params = {});

    /**
     * @brief Generate with streaming callback
     */
    GenerationResult generate(
        const std::string& prompt,
        const GenerateParams& params,
        std::function<bool(const std::string&)> callback
    );

    /**
     * @brief Generate with knowledge retrieval
     */
    std::string generateWithKnowledge(
        const std::string& prompt,
        const std::string& knowledge_query,
        const GenerateParams& params = {}
    );

    // --- Chat ---

    /**
     * @brief Chat with message history
     */
    std::string chat(const std::vector<Message>& messages, const GenerateParams& params = {});

    /**
     * @brief Chat with streaming
     */
    GenerationResult chat(
        const std::vector<Message>& messages,
        const GenerateParams& params,
        std::function<bool(const std::string&)> callback
    );

    // --- Embeddings ---

    /**
     * @brief Compute text embedding
     */
    EmbeddingValue embed(const std::string& text);

    /**
     * @brief Get embedding dimension
     */
    size_t embeddingDim() const;

    // --- Reasoning ---

    /**
     * @brief Perform inference
     */
    std::pair<Handle, float> infer(const std::vector<Handle>& premises);

    /**
     * @brief Explain reasoning for atom
     */
    std::string explain(Handle atom) const;

    // --- Query ---

    /**
     * @brief Query knowledge base
     */
    std::vector<Handle> query(const std::string& pattern) const;

    /**
     * @brief Find similar concepts
     */
    std::vector<std::pair<Handle, float>> findSimilar(
        const std::string& concept,
        float threshold = 0.7f,
        size_t max_results = 10
    ) const;

    // --- Access Components ---

    AtomSpace& atomspace() { return *atomspace_; }
    const AtomSpace& atomspace() const { return *atomspace_; }

    Bridge& bridge() { return *bridge_; }
    const Bridge& bridge() const { return *bridge_; }

    Knowledge& knowledge() { return *knowledge_; }
    const Knowledge& knowledge() const { return *knowledge_; }

    const Config& config() const { return config_; }

    // Raw llama.cpp access
    struct llama_model* llamaModel() { return model_; }
    struct llama_context* llamaContext() { return lctx_; }

private:
    struct llama_model* model_ = nullptr;
    struct llama_context* lctx_ = nullptr;
    bool owns_llama_ = false;

    std::unique_ptr<AtomSpace> atomspace_;
    std::unique_ptr<Bridge> bridge_;
    std::unique_ptr<Knowledge> knowledge_;
    Config config_;

    void initialize(const Config& config);
};

// --- Global Functions ---

/**
 * @brief Initialize LlamaCog system
 */
void init();

/**
 * @brief Shutdown LlamaCog system
 */
void shutdown();

/**
 * @brief Get version string
 */
std::string version();

/**
 * @brief Get last error
 */
std::string lastError();

/**
 * @brief Set log callback
 */
void setLogCallback(std::function<void(int, const std::string&)> callback);

} // namespace llamacog

#endif // __cplusplus

#endif // LLAMACOG_H
