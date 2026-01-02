/**
 * @file llamacog.cpp
 * @brief Main LlamaCog implementation
 */

#include "llamacog/llamacog.h"
#include "llama.h"
#include "common.h"

#include <sstream>
#include <fstream>
#include <mutex>
#include <atomic>

// Global state
namespace {
    std::atomic<bool> g_initialized{false};
    std::mutex g_error_mutex;
    std::string g_last_error;
    llamacog_log_callback g_log_callback = nullptr;
    void* g_log_user_data = nullptr;

    void setError(const std::string& error) {
        std::lock_guard<std::mutex> lock(g_error_mutex);
        g_last_error = error;
    }

    void log(int level, const char* msg) {
        if (g_log_callback) {
            g_log_callback(level, msg, g_log_user_data);
        }
    }
}

// C API Implementation

extern "C" {

int llamacog_init_system(void) {
    if (g_initialized.exchange(true)) {
        return 0; // Already initialized
    }

    // Initialize llama.cpp backend
    llama_backend_init();

    log(0, "LlamaCog initialized");
    return 0;
}

void llamacog_shutdown_system(void) {
    if (!g_initialized.exchange(false)) {
        return; // Not initialized
    }

    llama_backend_free();
    log(0, "LlamaCog shutdown");
}

llamacog_context* llamacog_create(
    const char* model_path,
    llamacog_params params
) {
    if (!model_path) {
        setError("Model path is required");
        return nullptr;
    }

    // Ensure system is initialized
    if (!g_initialized) {
        llamacog_init_system();
    }

    // Load model
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = params.n_gpu_layers;

    llama_model* model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        setError("Failed to load model");
        return nullptr;
    }

    // Create context
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = params.n_ctx;
    ctx_params.n_batch = params.n_batch;
    ctx_params.n_threads = params.n_threads;

    llama_context* lctx = llama_init_from_model(model, ctx_params);
    if (!lctx) {
        llama_model_free(model);
        setError("Failed to create context");
        return nullptr;
    }

    // Create LlamaCog context
    auto* ctx = llamacog_create_from_llama(model, lctx, params);
    if (!ctx) {
        llama_free(lctx);
        llama_model_free(model);
        return nullptr;
    }

    return ctx;
}

llamacog_context* llamacog_create_from_llama(
    llama_model* model,
    llama_context* lctx,
    llamacog_params params
) {
    if (!model || !lctx) {
        setError("Model and context are required");
        return nullptr;
    }

    auto* ctx = new (std::nothrow) llamacog_context();
    if (!ctx) {
        setError("Memory allocation failed");
        return nullptr;
    }

    ctx->model = model;
    ctx->lctx = lctx;
    ctx->params = params;

    // Create AtomSpace
    if (params.use_atomspace) {
        ctx->atomspace = llamacog_atomspace_create_sized(params.atomspace_size);
        if (!ctx->atomspace) {
            delete ctx;
            setError("Failed to create AtomSpace");
            return nullptr;
        }

        // Create bridge
        ctx->bridge = llamacog_bridge_create(lctx, ctx->atomspace);
        if (!ctx->bridge) {
            llamacog_atomspace_destroy(ctx->atomspace);
            delete ctx;
            setError("Failed to create bridge");
            return nullptr;
        }

        // Create knowledge processor
        ctx->knowledge = llamacog_knowledge_create(ctx->atomspace);
        if (!ctx->knowledge) {
            llamacog_bridge_destroy(ctx->bridge);
            llamacog_atomspace_destroy(ctx->atomspace);
            delete ctx;
            setError("Failed to create knowledge processor");
            return nullptr;
        }

        // Load knowledge file if specified
        if (params.knowledge_file) {
            int loaded = llamacog_load_knowledge(ctx, params.knowledge_file);
            if (loaded < 0) {
                log(1, "Warning: Failed to load knowledge file");
            }
        }
    }

    return ctx;
}

void llamacog_destroy(llamacog_context* ctx) {
    if (!ctx) return;

    if (ctx->knowledge) {
        llamacog_knowledge_destroy(ctx->knowledge);
    }
    if (ctx->bridge) {
        llamacog_bridge_destroy(ctx->bridge);
    }
    if (ctx->atomspace) {
        llamacog_atomspace_destroy(ctx->atomspace);
    }

    // Note: We don't free model/context here as we don't know if we own them
    // Caller should manage llama resources if using llamacog_create_from_llama

    delete ctx;
}

int llamacog_add_knowledge_scm(
    llamacog_context* ctx,
    const char* knowledge
) {
    if (!ctx || !ctx->knowledge || !knowledge) return -1;

    // Parse and count atoms
    int count = 0;
    std::istringstream iss(knowledge);
    std::string line;
    std::string current_expr;
    int paren_depth = 0;

    while (std::getline(iss, line)) {
        for (char c : line) {
            if (c == '(') paren_depth++;
            else if (c == ')') paren_depth--;
            current_expr += c;

            if (paren_depth == 0 && !current_expr.empty()) {
                // Trim whitespace
                size_t start = current_expr.find_first_not_of(" \t\r\n");
                if (start != std::string::npos && current_expr[start] == '(') {
                    llamacog_handle h = llamacog_parse_scheme(ctx->knowledge, current_expr.c_str());
                    if (h != LLAMACOG_INVALID_HANDLE) {
                        count++;
                    }
                }
                current_expr.clear();
            }
        }
        current_expr += '\n';
    }

    return count;
}

int llamacog_load_knowledge(
    llamacog_context* ctx,
    const char* path
) {
    if (!ctx || !ctx->knowledge || !path) return -1;

    std::ifstream file(path);
    if (!file.is_open()) {
        setError("Failed to open knowledge file");
        return -1;
    }

    std::stringstream buffer;
    buffer << file.rdbuf();

    return llamacog_add_knowledge_scm(ctx, buffer.str().c_str());
}

int llamacog_save_knowledge(
    const llamacog_context* ctx,
    const char* path
) {
    if (!ctx || !ctx->atomspace || !path) return -1;
    return llamacog_atomspace_save_scm(ctx->atomspace, path);
}

size_t llamacog_query_knowledge(
    const llamacog_context* ctx,
    const char* query,
    llamacog_handle* results,
    size_t max_results
) {
    if (!ctx || !ctx->atomspace || !query || !results) return 0;

    // Simple query: search by concept name
    llamacog_handle h = llamacog_get_node(ctx->atomspace, LLAMACOG_CONCEPT_NODE, query);
    if (h != LLAMACOG_INVALID_HANDLE && max_results > 0) {
        results[0] = h;

        // Also get related atoms
        size_t count = 1;
        std::vector<llamacog_handle> incoming(max_results);
        size_t n = llamacog_get_incoming(ctx->atomspace, h, incoming.data(), max_results - 1);
        for (size_t i = 0; i < n && count < max_results; ++i) {
            results[count++] = incoming[i];
        }
        return count;
    }
    return 0;
}

void llamacog_generation_free(llamacog_generation* gen) {
    if (!gen) return;

    delete[] gen->text;
    delete[] gen->atoms;
    delete[] gen->logprobs;
    delete gen;
}

llamacog_generation* llamacog_generate(
    llamacog_context* ctx,
    const char* prompt,
    int32_t max_tokens,
    llamacog_token_callback callback,
    void* user_data
) {
    if (!ctx || !ctx->lctx || !prompt) return nullptr;

    auto* gen = new (std::nothrow) llamacog_generation();
    if (!gen) return nullptr;

    memset(gen, 0, sizeof(*gen));

    // Tokenize prompt
    std::vector<llama_token> tokens(strlen(prompt) + 256);
    int n_tokens = llama_tokenize(ctx->model, prompt, strlen(prompt),
                                   tokens.data(), tokens.size(), true, false);
    if (n_tokens < 0) {
        delete gen;
        setError("Failed to tokenize prompt");
        return nullptr;
    }
    tokens.resize(n_tokens);

    // Clear KV cache
    llama_kv_cache_clear(ctx->lctx);

    // Decode prompt
    llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        llama_batch_add(batch, tokens[i], i, {0}, false);
    }
    batch.logits[batch.n_tokens - 1] = true;

    if (llama_decode(ctx->lctx, batch) != 0) {
        llama_batch_free(batch);
        delete gen;
        setError("Failed to decode prompt");
        return nullptr;
    }
    llama_batch_free(batch);

    // Generate tokens
    std::string output;
    std::vector<llamacog_handle> atoms;
    std::vector<float> logprobs;
    int n_cur = tokens.size();
    int n_vocab = llama_n_vocab(ctx->model);

    for (int i = 0; i < max_tokens; ++i) {
        // Get logits and sample
        float* logits = llama_get_logits_ith(ctx->lctx, -1);

        // Simple greedy sampling (real implementation would use samplers)
        llama_token new_token = 0;
        float max_logit = logits[0];
        for (int j = 1; j < n_vocab; ++j) {
            if (logits[j] > max_logit) {
                max_logit = logits[j];
                new_token = j;
            }
        }

        // Check for EOS
        if (llama_token_is_eog(ctx->model, new_token)) {
            break;
        }

        // Get token text
        char token_text[256];
        int len = llama_token_to_piece(ctx->model, new_token, token_text, sizeof(token_text), 0, false);
        if (len > 0) {
            token_text[len] = '\0';
            output += token_text;

            // Callback
            if (callback && !callback(token_text, user_data)) {
                break;
            }
        }

        // Store logprob
        logprobs.push_back(max_logit);

        // Create atom for token if using AtomSpace
        if (ctx->bridge) {
            llamacog_handle h = llamacog_token_to_atom(ctx->bridge, new_token);
            if (h != LLAMACOG_INVALID_HANDLE) {
                atoms.push_back(h);
            }
        }

        // Prepare next batch
        batch = llama_batch_init(1, 0, 1);
        llama_batch_add(batch, new_token, n_cur, {0}, true);

        if (llama_decode(ctx->lctx, batch) != 0) {
            llama_batch_free(batch);
            break;
        }
        llama_batch_free(batch);
        n_cur++;
    }

    // Copy results
    gen->text = new char[output.size() + 1];
    memcpy(gen->text, output.c_str(), output.size() + 1);
    gen->length = output.size();
    gen->n_tokens = logprobs.size();

    if (!atoms.empty()) {
        gen->atoms = new llamacog_handle[atoms.size()];
        memcpy(gen->atoms, atoms.data(), atoms.size() * sizeof(llamacog_handle));
        gen->n_atoms = atoms.size();
    }

    if (!logprobs.empty()) {
        gen->logprobs = new float[logprobs.size()];
        memcpy(gen->logprobs, logprobs.data(), logprobs.size() * sizeof(float));
    }

    return gen;
}

llamacog_generation* llamacog_generate_with_knowledge(
    llamacog_context* ctx,
    const char* prompt,
    const char* knowledge_query,
    int32_t max_tokens,
    llamacog_token_callback callback,
    void* user_data
) {
    if (!ctx || !prompt) return nullptr;

    std::string enhanced_prompt;

    // Retrieve relevant context
    if (ctx->bridge && knowledge_query) {
        std::vector<llamacog_handle> context(ctx->params.max_context_atoms);
        size_t n = llamacog_retrieve_context(
            ctx->bridge,
            knowledge_query,
            strlen(knowledge_query),
            false,
            context.data(),
            context.size(),
            ctx->params.similarity_threshold
        );

        if (n > 0) {
            char context_text[4096];
            llamacog_context_to_text(ctx->bridge, context.data(), n, context_text, sizeof(context_text));
            enhanced_prompt = context_text;
            enhanced_prompt += "\n\n";
        }
    }

    enhanced_prompt += prompt;

    return llamacog_generate(ctx, enhanced_prompt.c_str(), max_tokens, callback, user_data);
}

llamacog_generation* llamacog_chat(
    llamacog_context* ctx,
    const llamacog_message* messages,
    size_t n_messages,
    int32_t max_tokens,
    llamacog_token_callback callback,
    void* user_data
) {
    if (!ctx || !messages) return nullptr;

    // Format messages into prompt
    std::ostringstream prompt;
    for (size_t i = 0; i < n_messages; ++i) {
        if (messages[i].role && messages[i].content) {
            prompt << "<|" << messages[i].role << "|>\n";
            prompt << messages[i].content << "\n";
        }
    }
    prompt << "<|assistant|>\n";

    return llamacog_generate(ctx, prompt.str().c_str(), max_tokens, callback, user_data);
}

int llamacog_embed(
    llamacog_context* ctx,
    const char* text,
    float* embedding,
    size_t* size
) {
    if (!ctx || !ctx->lctx || !text || !size) return -1;

    size_t emb_dim = llama_n_embd(ctx->model);
    if (*size < emb_dim) {
        *size = emb_dim;
        return -1;
    }
    *size = emb_dim;

    // Tokenize
    std::vector<llama_token> tokens(strlen(text) + 64);
    int n_tokens = llama_tokenize(ctx->model, text, strlen(text),
                                   tokens.data(), tokens.size(), true, false);
    if (n_tokens < 0) return -1;
    tokens.resize(n_tokens);

    // Decode
    llama_kv_cache_clear(ctx->lctx);
    llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        llama_batch_add(batch, tokens[i], i, {0}, i == tokens.size() - 1);
    }

    if (llama_decode(ctx->lctx, batch) != 0) {
        llama_batch_free(batch);
        return -1;
    }
    llama_batch_free(batch);

    // Get embedding (from last token's hidden state)
    // Note: This requires a model that supports embeddings
    // For now, return zeros as placeholder
    if (embedding) {
        memset(embedding, 0, emb_dim * sizeof(float));
    }

    return 0;
}

size_t llamacog_embedding_dim(const llamacog_context* ctx) {
    if (!ctx || !ctx->model) return 0;
    return llama_n_embd(ctx->model);
}

float llamacog_infer(
    llamacog_context* ctx,
    const llamacog_handle* premises,
    size_t n_premises,
    llamacog_handle* conclusion
) {
    if (!ctx || !ctx->atomspace || !premises || !conclusion) return 0.0f;

    // Simple inference: if all premises have high truth value, conclusion is likely
    float min_strength = 1.0f;
    float min_confidence = 1.0f;

    for (size_t i = 0; i < n_premises; ++i) {
        llamacog_truth_value tv = llamacog_get_tv(ctx->atomspace, premises[i]);
        if (tv.strength < min_strength) min_strength = tv.strength;
        if (tv.confidence < min_confidence) min_confidence = tv.confidence;
    }

    // Create inference link
    *conclusion = llamacog_create_inference(ctx->bridge, premises, n_premises, premises[0]);

    return min_strength * min_confidence;
}

size_t llamacog_explain(
    const llamacog_context* ctx,
    llamacog_handle conclusion,
    char* buffer,
    size_t size
) {
    if (!ctx || !ctx->bridge || !buffer || size == 0) return 0;

    std::vector<llamacog_handle> trace(16);
    size_t trace_len = llamacog_get_reasoning_trace(ctx->bridge, conclusion, trace.data(), trace.size());

    std::ostringstream ss;
    ss << "Reasoning trace:\n";
    for (size_t i = 0; i < trace_len; ++i) {
        char atom_str[512];
        llamacog_atom_to_string(ctx->atomspace, trace[i], atom_str, sizeof(atom_str));
        ss << (i + 1) << ". " << atom_str << "\n";
    }

    std::string result = ss.str();
    size_t len = result.length();
    if (len < size) {
        memcpy(buffer, result.c_str(), len + 1);
    } else {
        memcpy(buffer, result.c_str(), size - 1);
        buffer[size - 1] = '\0';
    }
    return len;
}

const char* llamacog_version(void) {
    return LLAMACOG_VERSION_STRING;
}

const char* llamacog_last_error(void) {
    std::lock_guard<std::mutex> lock(g_error_mutex);
    return g_last_error.c_str();
}

void llamacog_set_log_callback(llamacog_log_callback callback, void* user_data) {
    g_log_callback = callback;
    g_log_user_data = user_data;
}

} // extern "C"

// C++ API Implementation

namespace llamacog {

void init() {
    llamacog_init_system();
}

void shutdown() {
    llamacog_shutdown_system();
}

std::string version() {
    return LLAMACOG_VERSION_STRING;
}

std::string lastError() {
    return llamacog_last_error();
}

static std::function<void(int, const std::string&)> g_cpp_log_callback;

void setLogCallback(std::function<void(int, const std::string&)> callback) {
    g_cpp_log_callback = std::move(callback);
    if (g_cpp_log_callback) {
        llamacog_set_log_callback(
            [](int level, const char* msg, void*) {
                if (g_cpp_log_callback) {
                    g_cpp_log_callback(level, msg);
                }
            },
            nullptr
        );
    } else {
        llamacog_set_log_callback(nullptr, nullptr);
    }
}

// CognitiveModel implementation

CognitiveModel::CognitiveModel(const std::string& model_path, const Config& config)
    : config_(config) {
    config_.model_path = model_path;

    llamacog_params params = config.toParams();
    params.model_path = model_path.c_str();
    if (!config.knowledge_file.empty()) {
        params.knowledge_file = config.knowledge_file.c_str();
    }

    auto* ctx = llamacog_create(model_path.c_str(), params);
    if (!ctx) {
        throw std::runtime_error("Failed to create LlamaCog context: " + lastError());
    }

    model_ = ctx->model;
    lctx_ = ctx->lctx;
    owns_llama_ = true;

    atomspace_ = std::make_unique<AtomSpace>();
    *atomspace_ = AtomSpace(ctx->atomspace);
    bridge_ = std::make_unique<Bridge>(lctx_, *atomspace_);
    knowledge_ = std::make_unique<Knowledge>(*atomspace_);

    // Don't double-free: context took ownership
    ctx->atomspace = nullptr;
    ctx->bridge = nullptr;
    ctx->knowledge = nullptr;
    delete ctx;
}

CognitiveModel::CognitiveModel(llama_model* model, llama_context* lctx, const Config& config)
    : model_(model), lctx_(lctx), owns_llama_(false), config_(config) {
    initialize(config);
}

void CognitiveModel::initialize(const Config& config) {
    if (config.use_atomspace) {
        atomspace_ = std::make_unique<AtomSpace>(config.atomspace_size);
        bridge_ = std::make_unique<Bridge>(lctx_, *atomspace_);
        knowledge_ = std::make_unique<Knowledge>(*atomspace_);

        if (!config.knowledge_file.empty()) {
            loadKnowledge(config.knowledge_file);
        }
    }
}

CognitiveModel::~CognitiveModel() {
    knowledge_.reset();
    bridge_.reset();
    atomspace_.reset();

    if (owns_llama_) {
        if (lctx_) llama_free(lctx_);
        if (model_) llama_model_free(model_);
    }
}

CognitiveModel::CognitiveModel(CognitiveModel&& other) noexcept
    : model_(other.model_)
    , lctx_(other.lctx_)
    , owns_llama_(other.owns_llama_)
    , atomspace_(std::move(other.atomspace_))
    , bridge_(std::move(other.bridge_))
    , knowledge_(std::move(other.knowledge_))
    , config_(std::move(other.config_)) {
    other.model_ = nullptr;
    other.lctx_ = nullptr;
    other.owns_llama_ = false;
}

CognitiveModel& CognitiveModel::operator=(CognitiveModel&& other) noexcept {
    if (this != &other) {
        knowledge_.reset();
        bridge_.reset();
        atomspace_.reset();
        if (owns_llama_) {
            if (lctx_) llama_free(lctx_);
            if (model_) llama_model_free(model_);
        }

        model_ = other.model_;
        lctx_ = other.lctx_;
        owns_llama_ = other.owns_llama_;
        atomspace_ = std::move(other.atomspace_);
        bridge_ = std::move(other.bridge_);
        knowledge_ = std::move(other.knowledge_);
        config_ = std::move(other.config_);

        other.model_ = nullptr;
        other.lctx_ = nullptr;
        other.owns_llama_ = false;
    }
    return *this;
}

int CognitiveModel::addKnowledge(const std::string& scheme) {
    if (!knowledge_) return -1;
    return knowledge_->parseSchemeFile(scheme); // Note: treats as file path, fix this
}

int CognitiveModel::loadKnowledge(const std::string& path) {
    if (!knowledge_) return -1;
    return knowledge_->parseSchemeFile(path);
}

bool CognitiveModel::saveKnowledge(const std::string& path) const {
    if (!atomspace_) return false;
    return atomspace_->saveToScheme(path);
}

Handle CognitiveModel::addConcept(const std::string& name) {
    if (!atomspace_) return Handle();
    return atomspace_->addConcept(name);
}

Handle CognitiveModel::addInheritance(const std::string& child, const std::string& parent) {
    if (!atomspace_) return Handle();
    auto hc = atomspace_->addConcept(child);
    auto hp = atomspace_->addConcept(parent);
    return atomspace_->addInheritance(hc, hp);
}

Handle CognitiveModel::addSimilarity(const std::string& a, const std::string& b) {
    if (!atomspace_) return Handle();
    auto ha = atomspace_->addConcept(a);
    auto hb = atomspace_->addConcept(b);
    return atomspace_->addSimilarity(ha, hb);
}

Handle CognitiveModel::addFact(const std::string& predicate, const std::vector<std::string>& args) {
    if (!atomspace_ || args.empty()) return Handle();

    auto pred = atomspace_->addPredicate(predicate);
    std::vector<Handle> arg_handles;
    for (const auto& arg : args) {
        arg_handles.push_back(atomspace_->addConcept(arg));
    }
    auto list = atomspace_->addLink(AtomType::ListLink, arg_handles);
    return atomspace_->addEvaluation(pred, list);
}

std::string CognitiveModel::generate(const std::string& prompt, const GenerateParams& params) {
    auto result = generateDetailed(prompt, params);
    return result.text;
}

GenerationResult CognitiveModel::generateDetailed(const std::string& prompt, const GenerateParams& params) {
    GenerationResult result;

    // Build LlamaCog context struct temporarily
    llamacog_context ctx;
    ctx.model = model_;
    ctx.lctx = lctx_;
    ctx.atomspace = atomspace_ ? atomspace_->raw() : nullptr;
    ctx.bridge = bridge_ ? bridge_->raw() : nullptr;
    ctx.knowledge = knowledge_ ? knowledge_->raw() : nullptr;
    ctx.params = config_.toParams();

    auto* gen = llamacog_generate(&ctx, prompt.c_str(), params.max_tokens, nullptr, nullptr);
    if (gen) {
        if (gen->text) result.text = gen->text;
        result.n_tokens = gen->n_tokens;

        for (size_t i = 0; i < gen->n_atoms; ++i) {
            result.atoms.emplace_back(gen->atoms[i]);
        }
        for (size_t i = 0; i < gen->n_tokens; ++i) {
            if (gen->logprobs) result.logprobs.push_back(gen->logprobs[i]);
        }

        llamacog_generation_free(gen);
    }

    return result;
}

GenerationResult CognitiveModel::generate(
    const std::string& prompt,
    const GenerateParams& params,
    std::function<bool(const std::string&)> callback
) {
    GenerationResult result;

    struct CallbackData {
        std::function<bool(const std::string&)>* callback;
        std::string accumulated;
    } data{&callback, ""};

    llamacog_context ctx;
    ctx.model = model_;
    ctx.lctx = lctx_;
    ctx.atomspace = atomspace_ ? atomspace_->raw() : nullptr;
    ctx.bridge = bridge_ ? bridge_->raw() : nullptr;
    ctx.knowledge = knowledge_ ? knowledge_->raw() : nullptr;
    ctx.params = config_.toParams();

    auto* gen = llamacog_generate(
        &ctx,
        prompt.c_str(),
        params.max_tokens,
        [](const char* token, void* user_data) -> bool {
            auto* data = static_cast<CallbackData*>(user_data);
            data->accumulated += token;
            return (*data->callback)(token);
        },
        &data
    );

    if (gen) {
        result.text = data.accumulated;
        result.n_tokens = gen->n_tokens;
        for (size_t i = 0; i < gen->n_atoms; ++i) {
            result.atoms.emplace_back(gen->atoms[i]);
        }
        llamacog_generation_free(gen);
    }

    return result;
}

std::string CognitiveModel::generateWithKnowledge(
    const std::string& prompt,
    const std::string& knowledge_query,
    const GenerateParams& params
) {
    llamacog_context ctx;
    ctx.model = model_;
    ctx.lctx = lctx_;
    ctx.atomspace = atomspace_ ? atomspace_->raw() : nullptr;
    ctx.bridge = bridge_ ? bridge_->raw() : nullptr;
    ctx.knowledge = knowledge_ ? knowledge_->raw() : nullptr;
    ctx.params = config_.toParams();

    auto* gen = llamacog_generate_with_knowledge(
        &ctx, prompt.c_str(), knowledge_query.c_str(), params.max_tokens, nullptr, nullptr
    );

    std::string result;
    if (gen) {
        if (gen->text) result = gen->text;
        llamacog_generation_free(gen);
    }
    return result;
}

std::string CognitiveModel::chat(const std::vector<Message>& messages, const GenerateParams& params) {
    std::vector<llamacog_message> c_messages;
    c_messages.reserve(messages.size());
    for (const auto& msg : messages) {
        c_messages.push_back({msg.role.c_str(), msg.content.c_str()});
    }

    llamacog_context ctx;
    ctx.model = model_;
    ctx.lctx = lctx_;
    ctx.atomspace = atomspace_ ? atomspace_->raw() : nullptr;
    ctx.bridge = bridge_ ? bridge_->raw() : nullptr;
    ctx.knowledge = knowledge_ ? knowledge_->raw() : nullptr;
    ctx.params = config_.toParams();

    auto* gen = llamacog_chat(&ctx, c_messages.data(), c_messages.size(), params.max_tokens, nullptr, nullptr);

    std::string result;
    if (gen) {
        if (gen->text) result = gen->text;
        llamacog_generation_free(gen);
    }
    return result;
}

GenerationResult CognitiveModel::chat(
    const std::vector<Message>& messages,
    const GenerateParams& params,
    std::function<bool(const std::string&)> callback
) {
    // Similar to generate with callback
    (void)messages;
    (void)params;
    (void)callback;
    return {};
}

EmbeddingValue CognitiveModel::embed(const std::string& text) {
    size_t dim = embeddingDim();
    EmbeddingValue result(dim);

    llamacog_context ctx;
    ctx.model = model_;
    ctx.lctx = lctx_;
    ctx.atomspace = nullptr;
    ctx.bridge = nullptr;
    ctx.knowledge = nullptr;
    ctx.params = config_.toParams();

    size_t size = dim;
    llamacog_embed(&ctx, text.c_str(), result.data(), &size);

    return result;
}

size_t CognitiveModel::embeddingDim() const {
    if (!model_) return 0;
    return llama_n_embd(model_);
}

std::pair<Handle, float> CognitiveModel::infer(const std::vector<Handle>& premises) {
    if (!atomspace_ || premises.empty()) return {Handle(), 0.0f};

    std::vector<llamacog_handle> handles;
    for (const auto& h : premises) {
        handles.push_back(static_cast<llamacog_handle>(h));
    }

    llamacog_context ctx;
    ctx.model = model_;
    ctx.lctx = lctx_;
    ctx.atomspace = atomspace_->raw();
    ctx.bridge = bridge_ ? bridge_->raw() : nullptr;
    ctx.knowledge = knowledge_ ? knowledge_->raw() : nullptr;
    ctx.params = config_.toParams();

    llamacog_handle conclusion;
    float confidence = llamacog_infer(&ctx, handles.data(), handles.size(), &conclusion);

    return {Handle(conclusion), confidence};
}

std::string CognitiveModel::explain(Handle atom) const {
    if (!atomspace_ || !bridge_) return "";

    char buffer[4096];
    llamacog_context ctx;
    ctx.model = model_;
    ctx.lctx = lctx_;
    ctx.atomspace = atomspace_->raw();
    ctx.bridge = bridge_->raw();
    ctx.knowledge = knowledge_ ? knowledge_->raw() : nullptr;

    llamacog_explain(&ctx, static_cast<llamacog_handle>(atom), buffer, sizeof(buffer));
    return buffer;
}

std::vector<Handle> CognitiveModel::query(const std::string& pattern) const {
    if (!atomspace_) return {};

    std::vector<llamacog_handle> handles(100);
    llamacog_context ctx;
    ctx.atomspace = atomspace_->raw();

    size_t count = llamacog_query_knowledge(&ctx, pattern.c_str(), handles.data(), handles.size());

    std::vector<Handle> result;
    for (size_t i = 0; i < count; ++i) {
        result.emplace_back(handles[i]);
    }
    return result;
}

std::vector<std::pair<Handle, float>> CognitiveModel::findSimilar(
    const std::string& concept,
    float threshold,
    size_t max_results
) const {
    if (!bridge_) return {};

    auto contexts = bridge_->retrieveContext(concept, max_results, threshold);
    std::vector<std::pair<Handle, float>> result;
    for (const auto& h : contexts) {
        result.emplace_back(h, 1.0f); // Similarity score would need to be returned
    }
    return result;
}

} // namespace llamacog
