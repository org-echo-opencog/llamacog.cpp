/**
 * @file bridge.cpp
 * @brief Bridge layer connecting llama.cpp with AtomSpace
 */

#include "llamacog/bridge.h"
#include "llama.h"

#include <unordered_map>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <cmath>

// Internal bridge structure
struct llamacog_bridge {
    llama_context* lctx;
    llamacog_atomspace* atomspace;

    // Token to handle mapping
    std::unordered_map<int32_t, llamacog_handle> token_to_atom;
    std::unordered_map<llamacog_handle, int32_t> atom_to_token;

    // Text to concept mapping cache
    std::unordered_map<std::string, llamacog_handle> text_to_concept;

    // Embedding dimension (cached)
    size_t embedding_dim = 0;

    // Temporary buffer for embeddings
    std::vector<float> embed_buffer;
};

// C API Implementation

extern "C" {

llamacog_bridge* llamacog_bridge_create(
    llama_context* lctx,
    llamacog_atomspace* as
) {
    if (!lctx || !as) return nullptr;

    auto* bridge = new (std::nothrow) llamacog_bridge();
    if (!bridge) return nullptr;

    bridge->lctx = lctx;
    bridge->atomspace = as;

    // Get embedding dimension from model
    const llama_model* model = llama_get_model(lctx);
    if (model) {
        bridge->embedding_dim = llama_n_embd(model);
        bridge->embed_buffer.resize(bridge->embedding_dim);
    }

    return bridge;
}

void llamacog_bridge_destroy(llamacog_bridge* bridge) {
    delete bridge;
}

llamacog_handle llamacog_token_to_atom(
    llamacog_bridge* bridge,
    int32_t token
) {
    if (!bridge) return LLAMACOG_INVALID_HANDLE;

    // Check cache first
    auto it = bridge->token_to_atom.find(token);
    if (it != bridge->token_to_atom.end()) {
        return it->second;
    }

    // Get token text from model
    const llama_model* model = llama_get_model(bridge->lctx);
    if (!model) return LLAMACOG_INVALID_HANDLE;

    char token_text[256];
    int len = llama_token_to_piece(model, token, token_text, sizeof(token_text), 0, false);
    if (len < 0) {
        // Handle special tokens
        snprintf(token_text, sizeof(token_text), "<token_%d>", token);
    } else {
        token_text[len] = '\0';
    }

    // Create token node
    llamacog_handle handle = llamacog_add_node(
        bridge->atomspace,
        LLAMACOG_TOKEN_NODE,
        token_text
    );

    if (handle != LLAMACOG_INVALID_HANDLE) {
        bridge->token_to_atom[token] = handle;
        bridge->atom_to_token[handle] = token;
    }

    return handle;
}

int32_t llamacog_atom_to_token(
    const llamacog_bridge* bridge,
    llamacog_handle handle
) {
    if (!bridge || handle == LLAMACOG_INVALID_HANDLE) return -1;

    auto it = bridge->atom_to_token.find(handle);
    if (it != bridge->atom_to_token.end()) {
        return it->second;
    }
    return -1;
}

llamacog_handle llamacog_tokens_to_sentence(
    llamacog_bridge* bridge,
    const int32_t* tokens,
    size_t n_tokens
) {
    if (!bridge || !tokens || n_tokens == 0) return LLAMACOG_INVALID_HANDLE;

    // Convert each token to an atom
    std::vector<llamacog_handle> token_atoms;
    token_atoms.reserve(n_tokens);

    for (size_t i = 0; i < n_tokens; ++i) {
        llamacog_handle h = llamacog_token_to_atom(bridge, tokens[i]);
        if (h != LLAMACOG_INVALID_HANDLE) {
            token_atoms.push_back(h);
        }
    }

    if (token_atoms.empty()) return LLAMACOG_INVALID_HANDLE;

    // Create sentence link
    return llamacog_add_link(
        bridge->atomspace,
        LLAMACOG_SENTENCE_LINK,
        token_atoms.data(),
        token_atoms.size()
    );
}

llamacog_handle llamacog_text_to_concept(
    llamacog_bridge* bridge,
    const char* text
) {
    if (!bridge || !text) return LLAMACOG_INVALID_HANDLE;

    // Check cache
    std::string key(text);
    auto it = bridge->text_to_concept.find(key);
    if (it != bridge->text_to_concept.end()) {
        return it->second;
    }

    // Create concept node
    llamacog_handle handle = llamacog_add_node(
        bridge->atomspace,
        LLAMACOG_CONCEPT_NODE,
        text
    );

    if (handle != LLAMACOG_INVALID_HANDLE) {
        bridge->text_to_concept[key] = handle;
    }

    return handle;
}

int llamacog_compute_token_embedding(
    llamacog_bridge* bridge,
    int32_t token
) {
    if (!bridge || bridge->embedding_dim == 0) return -1;

    // Get or create token atom
    llamacog_handle handle = llamacog_token_to_atom(bridge, token);
    if (handle == LLAMACOG_INVALID_HANDLE) return -1;

    // Get token embedding from model
    const llama_model* model = llama_get_model(bridge->lctx);
    if (!model) return -1;

    // Get embedding for this token
    // Note: This is a simplified version - full implementation would
    // need to run inference to get contextual embeddings
    const float* embed_table = nullptr; // Would get from model internals

    // For now, we can use the model's vocabulary embedding if available
    // This requires access to llama internals which may not be public API

    // Placeholder: set zero embedding
    std::vector<float> embedding(bridge->embedding_dim, 0.0f);
    llamacog_set_embedding(bridge->atomspace, handle, embedding.data(), embedding.size());

    return 0;
}

int llamacog_compute_text_embedding(
    llamacog_bridge* bridge,
    const char* text,
    llamacog_handle* handle
) {
    if (!bridge || !text || !handle) return -1;

    // Create or get concept node
    *handle = llamacog_text_to_concept(bridge, text);
    if (*handle == LLAMACOG_INVALID_HANDLE) return -1;

    // Tokenize text
    const llama_model* model = llama_get_model(bridge->lctx);
    if (!model) return -1;

    std::vector<llama_token> tokens(strlen(text) + 8);
    int n_tokens = llama_tokenize(model, text, strlen(text), tokens.data(), tokens.size(), true, false);
    if (n_tokens < 0) return -1;
    tokens.resize(n_tokens);

    // For a proper embedding, we'd need to:
    // 1. Clear the KV cache
    // 2. Run decode on the tokens
    // 3. Extract the pooled embedding

    // Simplified version: average token embeddings
    // This is a placeholder - real implementation needs inference
    std::vector<float> embedding(bridge->embedding_dim, 0.0f);

    // Store embedding
    llamacog_set_embedding(bridge->atomspace, *handle, embedding.data(), embedding.size());

    return 0;
}

int llamacog_sync_embeddings(
    llamacog_bridge* bridge,
    const int32_t* tokens,
    size_t n_tokens
) {
    if (!bridge || !tokens) return 0;

    int synced = 0;
    for (size_t i = 0; i < n_tokens; ++i) {
        if (llamacog_compute_token_embedding(bridge, tokens[i]) == 0) {
            synced++;
        }
    }
    return synced;
}

size_t llamacog_retrieve_context(
    llamacog_bridge* bridge,
    const void* query,
    size_t query_len,
    bool is_embedding,
    llamacog_handle* context,
    size_t max_atoms,
    float threshold
) {
    if (!bridge || !query || !context) return 0;

    std::vector<llamacog_handle> results;

    if (is_embedding) {
        // Query by embedding similarity
        const float* emb = static_cast<const float*>(query);

        struct Context {
            std::vector<std::pair<llamacog_handle, float>> matches;
            const llamacog_atomspace* as;
            const float* query_emb;
            size_t query_size;
        } ctx;

        ctx.as = bridge->atomspace;
        ctx.query_emb = emb;
        ctx.query_size = query_len;

        llamacog_find_similar(
            bridge->atomspace,
            emb,
            query_len,
            threshold,
            [](llamacog_handle h, void* data) {
                auto* ctx = static_cast<Context*>(data);

                size_t size;
                const float* atom_emb = llamacog_get_embedding(ctx->as, h, &size);
                if (!atom_emb || size != ctx->query_size) return true;

                // Compute similarity
                float dot = 0, na = 0, nb = 0;
                for (size_t i = 0; i < size; ++i) {
                    dot += ctx->query_emb[i] * atom_emb[i];
                    na += ctx->query_emb[i] * ctx->query_emb[i];
                    nb += atom_emb[i] * atom_emb[i];
                }
                float sim = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0;
                ctx->matches.emplace_back(h, sim);
                return true;
            },
            &ctx
        );

        // Sort by similarity and take top results
        std::sort(ctx.matches.begin(), ctx.matches.end(),
            [](const auto& a, const auto& b) { return a.second > b.second; });

        for (size_t i = 0; i < std::min(ctx.matches.size(), max_atoms); ++i) {
            results.push_back(ctx.matches[i].first);
        }
    } else {
        // Query by text - compute embedding first
        const char* text = static_cast<const char*>(query);
        llamacog_handle text_handle;

        if (llamacog_compute_text_embedding(bridge, text, &text_handle) == 0) {
            size_t emb_size;
            const float* emb = llamacog_get_embedding(bridge->atomspace, text_handle, &emb_size);
            if (emb && emb_size > 0) {
                return llamacog_retrieve_context(bridge, emb, emb_size, true, context, max_atoms, threshold);
            }
        }

        // Fallback: search by name matching
        llamacog_handle concept = llamacog_get_node(bridge->atomspace, LLAMACOG_CONCEPT_NODE, text);
        if (concept != LLAMACOG_INVALID_HANDLE) {
            results.push_back(concept);

            // Also get connected atoms
            std::vector<llamacog_handle> incoming(32);
            size_t n = llamacog_get_incoming(bridge->atomspace, concept, incoming.data(), 32);
            for (size_t i = 0; i < n && results.size() < max_atoms; ++i) {
                results.push_back(incoming[i]);
            }
        }
    }

    // Copy results
    size_t count = std::min(results.size(), max_atoms);
    for (size_t i = 0; i < count; ++i) {
        context[i] = results[i];
    }
    return count;
}

size_t llamacog_context_to_text(
    const llamacog_bridge* bridge,
    const llamacog_handle* context,
    size_t n_atoms,
    char* buffer,
    size_t buffer_size
) {
    if (!bridge || !context || !buffer || buffer_size == 0) return 0;

    std::ostringstream ss;
    ss << "Relevant knowledge:\n";

    for (size_t i = 0; i < n_atoms; ++i) {
        char atom_str[1024];
        size_t len = llamacog_atom_to_string(bridge->atomspace, context[i], atom_str, sizeof(atom_str));
        if (len > 0) {
            ss << "- " << atom_str << "\n";
        }
    }

    std::string result = ss.str();
    size_t len = result.length();
    if (len < buffer_size) {
        memcpy(buffer, result.c_str(), len + 1);
    } else {
        memcpy(buffer, result.c_str(), buffer_size - 1);
        buffer[buffer_size - 1] = '\0';
    }
    return len;
}

void llamacog_propagate_attention(
    llamacog_bridge* bridge,
    const int32_t* tokens,
    const float* attention,
    size_t n_tokens
) {
    if (!bridge || !tokens || !attention) return;

    // attention is n_tokens x n_tokens matrix
    // Propagate attention weights to atoms

    for (size_t i = 0; i < n_tokens; ++i) {
        llamacog_handle h = llamacog_token_to_atom(bridge, tokens[i]);
        if (h == LLAMACOG_INVALID_HANDLE) continue;

        // Sum attention received by this token
        float total_attention = 0.0f;
        for (size_t j = 0; j < n_tokens; ++j) {
            total_attention += attention[j * n_tokens + i];
        }

        // Convert to STI (scale to int16 range)
        int16_t sti = static_cast<int16_t>(std::clamp(total_attention * 1000.0f, -32768.0f, 32767.0f));
        llamacog_stimulate(bridge->atomspace, h, sti);
    }
}

void llamacog_decay_attention(
    llamacog_bridge* bridge,
    float decay_factor
) {
    if (!bridge || decay_factor <= 0.0f || decay_factor >= 1.0f) return;

    // Get all atoms and decay their STI
    struct Context {
        llamacog_atomspace* as;
        float decay;
    } ctx{bridge->atomspace, decay_factor};

    // Iterate all atoms (simplified - would need type-agnostic iteration)
    llamacog_get_attentional_focus(
        bridge->atomspace,
        INT16_MIN,  // All atoms
        [](llamacog_handle h, void* data) {
            auto* ctx = static_cast<Context*>(data);
            llamacog_attention_value av = llamacog_get_av(ctx->as, h);
            av.sti = static_cast<int16_t>(av.sti * ctx->decay);
            llamacog_set_av(ctx->as, h, av);
            return true;
        },
        &ctx
    );
}

llamacog_handle llamacog_add_triple(
    llamacog_bridge* bridge,
    const char* subject,
    const char* predicate,
    const char* object
) {
    if (!bridge || !subject || !predicate || !object) return LLAMACOG_INVALID_HANDLE;

    // Create nodes
    llamacog_handle subj = llamacog_text_to_concept(bridge, subject);
    llamacog_handle pred = llamacog_add_node(bridge->atomspace, LLAMACOG_PREDICATE_NODE, predicate);
    llamacog_handle obj = llamacog_text_to_concept(bridge, object);

    if (subj == LLAMACOG_INVALID_HANDLE ||
        pred == LLAMACOG_INVALID_HANDLE ||
        obj == LLAMACOG_INVALID_HANDLE) {
        return LLAMACOG_INVALID_HANDLE;
    }

    // Create list of arguments
    llamacog_handle args[] = {subj, obj};
    llamacog_handle list = llamacog_add_link(bridge->atomspace, LLAMACOG_LIST_LINK, args, 2);
    if (list == LLAMACOG_INVALID_HANDLE) return LLAMACOG_INVALID_HANDLE;

    // Create evaluation link
    llamacog_handle eval_args[] = {pred, list};
    return llamacog_add_link(bridge->atomspace, LLAMACOG_EVALUATION_LINK, eval_args, 2);
}

int llamacog_add_knowledge(
    llamacog_bridge* bridge,
    const char* text,
    const char* format
) {
    if (!bridge || !text) return -1;

    // TODO: Implement different format parsers
    // For now, just handle simple scheme-like expressions

    if (!format || strcmp(format, "scm") == 0 || strcmp(format, "scheme") == 0) {
        // Parse Scheme - would delegate to knowledge parser
        return 0;
    } else if (strcmp(format, "triples") == 0) {
        // Parse tab-separated triples
        std::istringstream iss(text);
        std::string line;
        int count = 0;

        while (std::getline(iss, line)) {
            // Parse "subject\tpredicate\tobject"
            size_t tab1 = line.find('\t');
            size_t tab2 = line.find('\t', tab1 + 1);
            if (tab1 != std::string::npos && tab2 != std::string::npos) {
                std::string subj = line.substr(0, tab1);
                std::string pred = line.substr(tab1 + 1, tab2 - tab1 - 1);
                std::string obj = line.substr(tab2 + 1);

                if (llamacog_add_triple(bridge, subj.c_str(), pred.c_str(), obj.c_str()) != LLAMACOG_INVALID_HANDLE) {
                    count++;
                }
            }
        }
        return count;
    }

    return -1;
}

size_t llamacog_extract_knowledge(
    llamacog_bridge* bridge,
    const char* text,
    llamacog_handle* atoms,
    size_t max_atoms
) {
    if (!bridge || !text || !atoms) return 0;

    // TODO: Implement knowledge extraction using the LLM
    // This would:
    // 1. Prompt the model to extract entities and relations
    // 2. Parse the output
    // 3. Create atoms

    // Placeholder: create a concept for the text
    llamacog_handle h = llamacog_text_to_concept(bridge, text);
    if (h != LLAMACOG_INVALID_HANDLE && max_atoms > 0) {
        atoms[0] = h;
        return 1;
    }
    return 0;
}

llamacog_handle llamacog_create_inference(
    llamacog_bridge* bridge,
    const llamacog_handle* premises,
    size_t n_premises,
    llamacog_handle conclusion
) {
    if (!bridge || !premises || n_premises == 0 || conclusion == LLAMACOG_INVALID_HANDLE) {
        return LLAMACOG_INVALID_HANDLE;
    }

    // Create list of premises
    llamacog_handle premise_list = llamacog_add_link(
        bridge->atomspace,
        LLAMACOG_LIST_LINK,
        premises,
        n_premises
    );
    if (premise_list == LLAMACOG_INVALID_HANDLE) return LLAMACOG_INVALID_HANDLE;

    // Create inference link: (InferenceLink (ListLink premises...) conclusion)
    llamacog_handle args[] = {premise_list, conclusion};
    return llamacog_add_link(bridge->atomspace, LLAMACOG_INFERENCE_LINK, args, 2);
}

size_t llamacog_get_reasoning_trace(
    const llamacog_bridge* bridge,
    llamacog_handle handle,
    llamacog_handle* trace,
    size_t max_depth
) {
    if (!bridge || handle == LLAMACOG_INVALID_HANDLE || !trace || max_depth == 0) return 0;

    std::vector<llamacog_handle> result;
    std::vector<llamacog_handle> stack;
    stack.push_back(handle);

    while (!stack.empty() && result.size() < max_depth) {
        llamacog_handle current = stack.back();
        stack.pop_back();

        // Check if this is an inference link conclusion
        std::vector<llamacog_handle> incoming(32);
        size_t n = llamacog_get_incoming(bridge->atomspace, current, incoming.data(), 32);

        for (size_t i = 0; i < n; ++i) {
            if (llamacog_get_type(bridge->atomspace, incoming[i]) == LLAMACOG_INFERENCE_LINK) {
                result.push_back(incoming[i]);

                // Get premises and add to stack
                std::vector<llamacog_handle> outgoing(2);
                if (llamacog_get_outgoing(bridge->atomspace, incoming[i], outgoing.data(), 2) == 2) {
                    // outgoing[0] is premise list
                    std::vector<llamacog_handle> premises(16);
                    size_t n_premises = llamacog_get_outgoing(bridge->atomspace, outgoing[0], premises.data(), 16);
                    for (size_t j = 0; j < n_premises; ++j) {
                        stack.push_back(premises[j]);
                    }
                }
            }
        }
    }

    // Copy to output
    size_t count = std::min(result.size(), max_depth);
    for (size_t i = 0; i < count; ++i) {
        trace[i] = result[i];
    }
    return count;
}

} // extern "C"

// C++ API Implementation

namespace llamacog {

Bridge::Bridge(llama_context* lctx, AtomSpace& atomspace)
    : bridge_(llamacog_bridge_create(lctx, atomspace.raw()))
    , atomspace_(atomspace) {}

Bridge::~Bridge() {
    llamacog_bridge_destroy(bridge_);
}

Handle Bridge::tokenToAtom(int32_t token) {
    return Handle(llamacog_token_to_atom(bridge_, token));
}

int32_t Bridge::atomToToken(Handle h) const {
    return llamacog_atom_to_token(bridge_, static_cast<llamacog_handle>(h));
}

Handle Bridge::tokensToSentence(const std::vector<int32_t>& tokens) {
    return Handle(llamacog_tokens_to_sentence(bridge_, tokens.data(), tokens.size()));
}

Handle Bridge::textToConcept(const std::string& text) {
    return Handle(llamacog_text_to_concept(bridge_, text.c_str()));
}

bool Bridge::computeTokenEmbedding(int32_t token) {
    return llamacog_compute_token_embedding(bridge_, token) == 0;
}

std::optional<Handle> Bridge::computeTextEmbedding(const std::string& text) {
    llamacog_handle h;
    if (llamacog_compute_text_embedding(bridge_, text.c_str(), &h) == 0) {
        return Handle(h);
    }
    return std::nullopt;
}

int Bridge::syncEmbeddings(const std::vector<int32_t>& tokens) {
    return llamacog_sync_embeddings(bridge_, tokens.data(), tokens.size());
}

std::vector<Handle> Bridge::retrieveContext(
    const std::string& query,
    size_t max_atoms,
    float threshold
) {
    std::vector<llamacog_handle> handles(max_atoms);
    size_t count = llamacog_retrieve_context(
        bridge_,
        query.c_str(),
        0,
        false,
        handles.data(),
        max_atoms,
        threshold
    );

    std::vector<Handle> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        result.emplace_back(handles[i]);
    }
    return result;
}

std::vector<Handle> Bridge::retrieveContext(
    const EmbeddingValue& query_embedding,
    size_t max_atoms,
    float threshold
) {
    std::vector<llamacog_handle> handles(max_atoms);
    size_t count = llamacog_retrieve_context(
        bridge_,
        query_embedding.data(),
        query_embedding.size(),
        true,
        handles.data(),
        max_atoms,
        threshold
    );

    std::vector<Handle> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        result.emplace_back(handles[i]);
    }
    return result;
}

std::string Bridge::contextToText(const std::vector<Handle>& context) const {
    std::vector<llamacog_handle> handles;
    handles.reserve(context.size());
    for (const auto& h : context) {
        handles.push_back(static_cast<llamacog_handle>(h));
    }

    std::vector<char> buffer(8192);
    size_t len = llamacog_context_to_text(bridge_, handles.data(), handles.size(),
                                           buffer.data(), buffer.size());
    return std::string(buffer.data(), std::min(len, buffer.size() - 1));
}

void Bridge::propagateAttention(
    const std::vector<int32_t>& tokens,
    const std::vector<float>& attention
) {
    llamacog_propagate_attention(bridge_, tokens.data(), attention.data(), tokens.size());
}

void Bridge::decayAttention(float decay_factor) {
    llamacog_decay_attention(bridge_, decay_factor);
}

Handle Bridge::addTriple(
    const std::string& subject,
    const std::string& predicate,
    const std::string& object
) {
    return Handle(llamacog_add_triple(bridge_, subject.c_str(), predicate.c_str(), object.c_str()));
}

int Bridge::addKnowledge(const std::string& text, const std::string& format) {
    return llamacog_add_knowledge(bridge_, text.c_str(), format.c_str());
}

std::vector<Handle> Bridge::extractKnowledge(const std::string& text) {
    std::vector<llamacog_handle> handles(100);
    size_t count = llamacog_extract_knowledge(bridge_, text.c_str(), handles.data(), handles.size());

    std::vector<Handle> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        result.emplace_back(handles[i]);
    }
    return result;
}

Handle Bridge::createInference(
    const std::vector<Handle>& premises,
    Handle conclusion
) {
    std::vector<llamacog_handle> handles;
    handles.reserve(premises.size());
    for (const auto& h : premises) {
        handles.push_back(static_cast<llamacog_handle>(h));
    }
    return Handle(llamacog_create_inference(bridge_, handles.data(), handles.size(),
                                             static_cast<llamacog_handle>(conclusion)));
}

std::vector<Handle> Bridge::getReasoningTrace(Handle h, size_t max_depth) const {
    std::vector<llamacog_handle> handles(max_depth);
    size_t count = llamacog_get_reasoning_trace(bridge_, static_cast<llamacog_handle>(h),
                                                  handles.data(), max_depth);

    std::vector<Handle> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        result.emplace_back(handles[i]);
    }
    return result;
}

} // namespace llamacog
