/**
 * @file atomspace.cpp
 * @brief Lightweight AtomSpace implementation for LlamaCog
 *
 * This is a standalone implementation that doesn't require the full
 * OpenCog AtomSpace library. It provides core functionality for
 * knowledge representation and cognitive operations.
 */

#include "llamacog/atomspace.h"

#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>
#include <mutex>
#include <shared_mutex>
#include <algorithm>
#include <sstream>
#include <fstream>
#include <cstring>
#include <cmath>

namespace {

// Internal atom representation
struct AtomData {
    llamacog_atom_type type;
    std::string name;                    // For nodes
    std::vector<llamacog_handle> outgoing; // For links
    std::unordered_set<llamacog_handle> incoming;

    llamacog_truth_value tv = {1.0f, 0.0f, 0};
    llamacog_attention_value av = {0, 0, 0};

    // Embedding storage
    std::vector<float> embedding;

    bool isNode() const { return type < 100; }
    bool isLink() const { return type >= 100; }
};

// Hash for outgoing set lookup
struct OutgoingHash {
    size_t operator()(const std::pair<llamacog_atom_type, std::vector<llamacog_handle>>& p) const {
        size_t h = std::hash<int>{}(p.first);
        for (auto handle : p.second) {
            h ^= std::hash<uint64_t>{}(handle) + 0x9e3779b9 + (h << 6) + (h >> 2);
        }
        return h;
    }
};

} // anonymous namespace

// Internal AtomSpace structure
struct llamacog_atomspace {
    mutable std::shared_mutex mutex;

    // Atom storage
    std::vector<AtomData> atoms;
    llamacog_handle next_handle = 1;

    // Index: (type, name) -> handle for nodes
    std::unordered_map<std::pair<llamacog_atom_type, std::string>, llamacog_handle,
        std::hash<std::pair<llamacog_atom_type, std::string>>> node_index;

    // Index: (type, outgoing) -> handle for links
    std::unordered_map<std::pair<llamacog_atom_type, std::vector<llamacog_handle>>,
        llamacog_handle, OutgoingHash> link_index;

    // Type index
    std::unordered_map<llamacog_atom_type, std::unordered_set<llamacog_handle>> type_index;
};

// Hash for pair<type, string>
namespace std {
template<>
struct hash<std::pair<llamacog_atom_type, std::string>> {
    size_t operator()(const std::pair<llamacog_atom_type, std::string>& p) const {
        return std::hash<int>{}(p.first) ^ (std::hash<std::string>{}(p.second) << 1);
    }
};
}

// C API Implementation

extern "C" {

llamacog_atomspace* llamacog_atomspace_create(void) {
    return llamacog_atomspace_create_sized(10000);
}

llamacog_atomspace* llamacog_atomspace_create_sized(size_t size_hint) {
    auto* as = new (std::nothrow) llamacog_atomspace();
    if (as) {
        as->atoms.reserve(size_hint);
    }
    return as;
}

void llamacog_atomspace_destroy(llamacog_atomspace* as) {
    delete as;
}

size_t llamacog_atomspace_size(const llamacog_atomspace* as) {
    if (!as) return 0;
    std::shared_lock lock(as->mutex);
    return as->atoms.size();
}

void llamacog_atomspace_clear(llamacog_atomspace* as) {
    if (!as) return;
    std::unique_lock lock(as->mutex);
    as->atoms.clear();
    as->node_index.clear();
    as->link_index.clear();
    as->type_index.clear();
    as->next_handle = 1;
}

llamacog_handle llamacog_add_node(
    llamacog_atomspace* as,
    llamacog_atom_type type,
    const char* name
) {
    if (!as || !name) return LLAMACOG_INVALID_HANDLE;

    std::unique_lock lock(as->mutex);

    // Check if already exists
    auto key = std::make_pair(type, std::string(name));
    auto it = as->node_index.find(key);
    if (it != as->node_index.end()) {
        return it->second;
    }

    // Create new node
    llamacog_handle handle = as->next_handle++;

    AtomData atom;
    atom.type = type;
    atom.name = name;

    as->atoms.push_back(std::move(atom));
    as->node_index[key] = handle;
    as->type_index[type].insert(handle);

    return handle;
}

llamacog_handle llamacog_get_node(
    const llamacog_atomspace* as,
    llamacog_atom_type type,
    const char* name
) {
    if (!as || !name) return LLAMACOG_INVALID_HANDLE;

    std::shared_lock lock(as->mutex);

    auto key = std::make_pair(type, std::string(name));
    auto it = as->node_index.find(key);
    if (it != as->node_index.end()) {
        return it->second;
    }
    return LLAMACOG_INVALID_HANDLE;
}

llamacog_handle llamacog_add_link(
    llamacog_atomspace* as,
    llamacog_atom_type type,
    const llamacog_handle* outgoing,
    size_t arity
) {
    if (!as || (arity > 0 && !outgoing)) return LLAMACOG_INVALID_HANDLE;

    std::unique_lock lock(as->mutex);

    // Build outgoing vector
    std::vector<llamacog_handle> out_vec(outgoing, outgoing + arity);

    // Validate all outgoing handles
    for (auto h : out_vec) {
        if (h == LLAMACOG_INVALID_HANDLE || h > as->atoms.size()) {
            return LLAMACOG_INVALID_HANDLE;
        }
    }

    // Check if already exists
    auto key = std::make_pair(type, out_vec);
    auto it = as->link_index.find(key);
    if (it != as->link_index.end()) {
        return it->second;
    }

    // Create new link
    llamacog_handle handle = as->next_handle++;

    AtomData atom;
    atom.type = type;
    atom.outgoing = std::move(out_vec);

    // Update incoming sets
    for (auto h : atom.outgoing) {
        size_t idx = h - 1;
        if (idx < as->atoms.size()) {
            as->atoms[idx].incoming.insert(handle);
        }
    }

    as->atoms.push_back(std::move(atom));
    as->link_index[key] = handle;
    as->type_index[type].insert(handle);

    return handle;
}

llamacog_handle llamacog_get_link(
    const llamacog_atomspace* as,
    llamacog_atom_type type,
    const llamacog_handle* outgoing,
    size_t arity
) {
    if (!as || (arity > 0 && !outgoing)) return LLAMACOG_INVALID_HANDLE;

    std::shared_lock lock(as->mutex);

    std::vector<llamacog_handle> out_vec(outgoing, outgoing + arity);
    auto key = std::make_pair(type, out_vec);
    auto it = as->link_index.find(key);
    if (it != as->link_index.end()) {
        return it->second;
    }
    return LLAMACOG_INVALID_HANDLE;
}

llamacog_atom_type llamacog_get_type(
    const llamacog_atomspace* as,
    llamacog_handle handle
) {
    if (!as || handle == LLAMACOG_INVALID_HANDLE) {
        return LLAMACOG_ATOM_NODE;
    }

    std::shared_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) {
        return LLAMACOG_ATOM_NODE;
    }
    return as->atoms[idx].type;
}

const char* llamacog_get_name(
    const llamacog_atomspace* as,
    llamacog_handle handle
) {
    if (!as || handle == LLAMACOG_INVALID_HANDLE) return nullptr;

    std::shared_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) return nullptr;

    const auto& atom = as->atoms[idx];
    if (!atom.isNode()) return nullptr;

    return atom.name.c_str();
}

size_t llamacog_get_outgoing(
    const llamacog_atomspace* as,
    llamacog_handle handle,
    llamacog_handle* outgoing,
    size_t max_arity
) {
    if (!as || handle == LLAMACOG_INVALID_HANDLE) return 0;

    std::shared_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) return 0;

    const auto& atom = as->atoms[idx];
    if (!atom.isLink()) return 0;

    size_t arity = atom.outgoing.size();
    if (outgoing) {
        size_t copy_count = std::min(arity, max_arity);
        std::copy_n(atom.outgoing.begin(), copy_count, outgoing);
    }
    return arity;
}

size_t llamacog_get_incoming(
    const llamacog_atomspace* as,
    llamacog_handle handle,
    llamacog_handle* incoming,
    size_t max_count
) {
    if (!as || handle == LLAMACOG_INVALID_HANDLE) return 0;

    std::shared_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) return 0;

    const auto& inc_set = as->atoms[idx].incoming;
    size_t count = inc_set.size();

    if (incoming) {
        size_t i = 0;
        for (auto h : inc_set) {
            if (i >= max_count) break;
            incoming[i++] = h;
        }
    }
    return count;
}

void llamacog_set_tv(
    llamacog_atomspace* as,
    llamacog_handle handle,
    llamacog_truth_value tv
) {
    if (!as || handle == LLAMACOG_INVALID_HANDLE) return;

    std::unique_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) return;

    as->atoms[idx].tv = tv;
}

llamacog_truth_value llamacog_get_tv(
    const llamacog_atomspace* as,
    llamacog_handle handle
) {
    llamacog_truth_value default_tv = {1.0f, 0.0f, 0};
    if (!as || handle == LLAMACOG_INVALID_HANDLE) return default_tv;

    std::shared_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) return default_tv;

    return as->atoms[idx].tv;
}

void llamacog_set_av(
    llamacog_atomspace* as,
    llamacog_handle handle,
    llamacog_attention_value av
) {
    if (!as || handle == LLAMACOG_INVALID_HANDLE) return;

    std::unique_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) return;

    as->atoms[idx].av = av;
}

llamacog_attention_value llamacog_get_av(
    const llamacog_atomspace* as,
    llamacog_handle handle
) {
    llamacog_attention_value default_av = {0, 0, 0};
    if (!as || handle == LLAMACOG_INVALID_HANDLE) return default_av;

    std::shared_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) return default_av;

    return as->atoms[idx].av;
}

void llamacog_stimulate(
    llamacog_atomspace* as,
    llamacog_handle handle,
    int16_t stimulus
) {
    if (!as || handle == LLAMACOG_INVALID_HANDLE) return;

    std::unique_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) return;

    int32_t new_sti = static_cast<int32_t>(as->atoms[idx].av.sti) + stimulus;
    new_sti = std::clamp(new_sti, static_cast<int32_t>(INT16_MIN), static_cast<int32_t>(INT16_MAX));
    as->atoms[idx].av.sti = static_cast<int16_t>(new_sti);
}

void llamacog_set_embedding(
    llamacog_atomspace* as,
    llamacog_handle handle,
    const float* data,
    size_t size
) {
    if (!as || handle == LLAMACOG_INVALID_HANDLE || !data || size == 0) return;

    std::unique_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) return;

    as->atoms[idx].embedding.assign(data, data + size);
}

const float* llamacog_get_embedding(
    const llamacog_atomspace* as,
    llamacog_handle handle,
    size_t* size
) {
    if (!as || handle == LLAMACOG_INVALID_HANDLE) {
        if (size) *size = 0;
        return nullptr;
    }

    std::shared_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) {
        if (size) *size = 0;
        return nullptr;
    }

    const auto& emb = as->atoms[idx].embedding;
    if (emb.empty()) {
        if (size) *size = 0;
        return nullptr;
    }

    if (size) *size = emb.size();
    return emb.data();
}

void llamacog_get_atoms_by_type(
    const llamacog_atomspace* as,
    llamacog_atom_type type,
    bool subclasses,
    llamacog_atom_callback callback,
    void* user_data
) {
    if (!as || !callback) return;

    std::shared_lock lock(as->mutex);

    auto it = as->type_index.find(type);
    if (it != as->type_index.end()) {
        for (auto handle : it->second) {
            if (!callback(handle, user_data)) break;
        }
    }

    // TODO: Handle subclasses if needed
    (void)subclasses;
}

void llamacog_get_attentional_focus(
    const llamacog_atomspace* as,
    int16_t threshold,
    llamacog_atom_callback callback,
    void* user_data
) {
    if (!as || !callback) return;

    std::shared_lock lock(as->mutex);

    for (size_t i = 0; i < as->atoms.size(); ++i) {
        if (as->atoms[i].av.sti >= threshold) {
            if (!callback(static_cast<llamacog_handle>(i + 1), user_data)) {
                break;
            }
        }
    }
}

void llamacog_find_similar(
    const llamacog_atomspace* as,
    const float* embedding,
    size_t size,
    float threshold,
    llamacog_atom_callback callback,
    void* user_data
) {
    if (!as || !embedding || size == 0 || !callback) return;

    std::shared_lock lock(as->mutex);

    for (size_t i = 0; i < as->atoms.size(); ++i) {
        const auto& atom_emb = as->atoms[i].embedding;
        if (atom_emb.size() != size) continue;

        // Compute cosine similarity
        float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
        for (size_t j = 0; j < size; ++j) {
            dot += embedding[j] * atom_emb[j];
            norm_a += embedding[j] * embedding[j];
            norm_b += atom_emb[j] * atom_emb[j];
        }

        if (norm_a > 0 && norm_b > 0) {
            float sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
            if (sim >= threshold) {
                if (!callback(static_cast<llamacog_handle>(i + 1), user_data)) {
                    break;
                }
            }
        }
    }
}

int llamacog_atomspace_save_scm(
    const llamacog_atomspace* as,
    const char* path
) {
    if (!as || !path) return -1;

    std::ofstream file(path);
    if (!file.is_open()) return -1;

    std::shared_lock lock(as->mutex);

    // Write each atom
    for (size_t i = 0; i < as->atoms.size(); ++i) {
        char buffer[4096];
        size_t len = llamacog_atom_to_string(as, static_cast<llamacog_handle>(i + 1), buffer, sizeof(buffer));
        if (len > 0) {
            file << buffer << "\n";
        }
    }

    return 0;
}

int llamacog_atomspace_load_scm(
    llamacog_atomspace* as,
    const char* path
) {
    // TODO: Implement Scheme parser
    (void)as;
    (void)path;
    return -1;
}

size_t llamacog_atom_to_string(
    const llamacog_atomspace* as,
    llamacog_handle handle,
    char* buffer,
    size_t size
) {
    if (!as || handle == LLAMACOG_INVALID_HANDLE || !buffer || size == 0) return 0;

    std::shared_lock lock(as->mutex);
    size_t idx = handle - 1;
    if (idx >= as->atoms.size()) return 0;

    const auto& atom = as->atoms[idx];
    std::ostringstream ss;

    const char* type_name = llamacog::atomTypeName(static_cast<llamacog::AtomType>(atom.type));

    if (atom.isNode()) {
        ss << "(" << type_name << " \"" << atom.name << "\")";
    } else {
        ss << "(" << type_name;
        for (auto h : atom.outgoing) {
            char sub_buf[1024];
            llamacog_atom_to_string(as, h, sub_buf, sizeof(sub_buf));
            ss << " " << sub_buf;
        }
        ss << ")";
    }

    std::string result = ss.str();
    size_t len = result.length();
    if (len < size) {
        std::memcpy(buffer, result.c_str(), len + 1);
    } else {
        std::memcpy(buffer, result.c_str(), size - 1);
        buffer[size - 1] = '\0';
    }
    return len;
}

} // extern "C"

// C++ API Implementation

namespace llamacog {

AtomSpace::AtomSpace() : as_(llamacog_atomspace_create()) {}

AtomSpace::AtomSpace(size_t size_hint) : as_(llamacog_atomspace_create_sized(size_hint)) {}

AtomSpace::~AtomSpace() {
    llamacog_atomspace_destroy(as_);
}

AtomSpace::AtomSpace(AtomSpace&& other) noexcept : as_(other.as_) {
    other.as_ = nullptr;
}

AtomSpace& AtomSpace::operator=(AtomSpace&& other) noexcept {
    if (this != &other) {
        llamacog_atomspace_destroy(as_);
        as_ = other.as_;
        other.as_ = nullptr;
    }
    return *this;
}

size_t AtomSpace::size() const {
    return llamacog_atomspace_size(as_);
}

void AtomSpace::clear() {
    llamacog_atomspace_clear(as_);
}

Handle AtomSpace::addNode(AtomType type, const std::string& name) {
    return Handle(llamacog_add_node(as_, static_cast<llamacog_atom_type>(type), name.c_str()));
}

std::optional<Handle> AtomSpace::getNode(AtomType type, const std::string& name) const {
    auto h = llamacog_get_node(as_, static_cast<llamacog_atom_type>(type), name.c_str());
    if (h == LLAMACOG_INVALID_HANDLE) return std::nullopt;
    return Handle(h);
}

Handle AtomSpace::addLink(AtomType type, const std::vector<Handle>& outgoing) {
    std::vector<llamacog_handle> handles;
    handles.reserve(outgoing.size());
    for (const auto& h : outgoing) {
        handles.push_back(static_cast<llamacog_handle>(h));
    }
    return Handle(llamacog_add_link(as_, static_cast<llamacog_atom_type>(type),
                                     handles.data(), handles.size()));
}

Handle AtomSpace::addLink(AtomType type, std::initializer_list<Handle> outgoing) {
    return addLink(type, std::vector<Handle>(outgoing));
}

std::optional<Handle> AtomSpace::getLink(AtomType type, const std::vector<Handle>& outgoing) const {
    std::vector<llamacog_handle> handles;
    handles.reserve(outgoing.size());
    for (const auto& h : outgoing) {
        handles.push_back(static_cast<llamacog_handle>(h));
    }
    auto h = llamacog_get_link(as_, static_cast<llamacog_atom_type>(type),
                                handles.data(), handles.size());
    if (h == LLAMACOG_INVALID_HANDLE) return std::nullopt;
    return Handle(h);
}

AtomType AtomSpace::getType(Handle h) const {
    return static_cast<AtomType>(llamacog_get_type(as_, static_cast<llamacog_handle>(h)));
}

std::string AtomSpace::getName(Handle h) const {
    const char* name = llamacog_get_name(as_, static_cast<llamacog_handle>(h));
    return name ? std::string(name) : "";
}

std::vector<Handle> AtomSpace::getOutgoing(Handle h) const {
    size_t arity = llamacog_get_outgoing(as_, static_cast<llamacog_handle>(h), nullptr, 0);
    if (arity == 0) return {};

    std::vector<llamacog_handle> handles(arity);
    llamacog_get_outgoing(as_, static_cast<llamacog_handle>(h), handles.data(), arity);

    std::vector<Handle> result;
    result.reserve(arity);
    for (auto hh : handles) {
        result.emplace_back(hh);
    }
    return result;
}

std::vector<Handle> AtomSpace::getIncoming(Handle h) const {
    size_t count = llamacog_get_incoming(as_, static_cast<llamacog_handle>(h), nullptr, 0);
    if (count == 0) return {};

    std::vector<llamacog_handle> handles(count);
    llamacog_get_incoming(as_, static_cast<llamacog_handle>(h), handles.data(), count);

    std::vector<Handle> result;
    result.reserve(count);
    for (auto hh : handles) {
        result.emplace_back(hh);
    }
    return result;
}

size_t AtomSpace::getArity(Handle h) const {
    return llamacog_get_outgoing(as_, static_cast<llamacog_handle>(h), nullptr, 0);
}

void AtomSpace::setTV(Handle h, const TruthValue& tv) {
    llamacog_set_tv(as_, static_cast<llamacog_handle>(h), static_cast<llamacog_truth_value>(tv));
}

TruthValue AtomSpace::getTV(Handle h) const {
    return TruthValue(llamacog_get_tv(as_, static_cast<llamacog_handle>(h)));
}

void AtomSpace::setAV(Handle h, const AttentionValue& av) {
    llamacog_set_av(as_, static_cast<llamacog_handle>(h), static_cast<llamacog_attention_value>(av));
}

AttentionValue AtomSpace::getAV(Handle h) const {
    return AttentionValue(llamacog_get_av(as_, static_cast<llamacog_handle>(h)));
}

void AtomSpace::stimulate(Handle h, int16_t stimulus) {
    llamacog_stimulate(as_, static_cast<llamacog_handle>(h), stimulus);
}

void AtomSpace::setEmbedding(Handle h, const EmbeddingValue& embedding) {
    llamacog_set_embedding(as_, static_cast<llamacog_handle>(h), embedding.data(), embedding.size());
}

void AtomSpace::setEmbedding(Handle h, const float* data, size_t size) {
    llamacog_set_embedding(as_, static_cast<llamacog_handle>(h), data, size);
}

std::optional<EmbeddingValue> AtomSpace::getEmbedding(Handle h) const {
    size_t size;
    const float* data = llamacog_get_embedding(as_, static_cast<llamacog_handle>(h), &size);
    if (!data || size == 0) return std::nullopt;
    return EmbeddingValue(data, size);
}

std::vector<Handle> AtomSpace::getAtomsByType(AtomType type, bool subclasses) const {
    std::vector<Handle> result;
    llamacog_get_atoms_by_type(
        as_,
        static_cast<llamacog_atom_type>(type),
        subclasses,
        [](llamacog_handle h, void* data) {
            auto* vec = static_cast<std::vector<Handle>*>(data);
            vec->emplace_back(h);
            return true;
        },
        &result
    );
    return result;
}

std::vector<Handle> AtomSpace::getAttentionalFocus(int16_t threshold) const {
    std::vector<Handle> result;
    llamacog_get_attentional_focus(
        as_,
        threshold,
        [](llamacog_handle h, void* data) {
            auto* vec = static_cast<std::vector<Handle>*>(data);
            vec->emplace_back(h);
            return true;
        },
        &result
    );
    return result;
}

std::vector<std::pair<Handle, float>> AtomSpace::findSimilar(
    const EmbeddingValue& embedding,
    float threshold,
    size_t max_results
) const {
    struct Context {
        std::vector<std::pair<Handle, float>> results;
        const llamacog_atomspace* as;
        const EmbeddingValue* query;
        float threshold;
        size_t max_results;
    };

    Context ctx;
    ctx.as = as_;
    ctx.query = &embedding;
    ctx.threshold = threshold;
    ctx.max_results = max_results;

    llamacog_find_similar(
        as_,
        embedding.data(),
        embedding.size(),
        threshold,
        [](llamacog_handle h, void* data) {
            auto* ctx = static_cast<Context*>(data);
            if (ctx->results.size() >= ctx->max_results) return false;

            // Compute similarity
            size_t size;
            const float* emb = llamacog_get_embedding(ctx->as, h, &size);
            if (emb && size == ctx->query->size()) {
                float dot = 0, na = 0, nb = 0;
                for (size_t i = 0; i < size; ++i) {
                    dot += emb[i] * (*ctx->query)[i];
                    na += emb[i] * emb[i];
                    nb += (*ctx->query)[i] * (*ctx->query)[i];
                }
                float sim = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0;
                ctx->results.emplace_back(Handle(h), sim);
            }
            return true;
        },
        &ctx
    );

    // Sort by similarity
    std::sort(ctx.results.begin(), ctx.results.end(),
        [](const auto& a, const auto& b) { return a.second > b.second; });

    return ctx.results;
}

void AtomSpace::forEach(AtomType type, std::function<bool(Handle)> callback, bool subclasses) const {
    struct Context {
        std::function<bool(Handle)>* callback;
    };
    Context ctx{&callback};

    llamacog_get_atoms_by_type(
        as_,
        static_cast<llamacog_atom_type>(type),
        subclasses,
        [](llamacog_handle h, void* data) {
            auto* ctx = static_cast<Context*>(data);
            return (*ctx->callback)(Handle(h));
        },
        &ctx
    );
}

bool AtomSpace::saveToScheme(const std::string& path) const {
    return llamacog_atomspace_save_scm(as_, path.c_str()) == 0;
}

int AtomSpace::loadFromScheme(const std::string& path) {
    return llamacog_atomspace_load_scm(as_, path.c_str());
}

std::string AtomSpace::atomToString(Handle h) const {
    char buffer[4096];
    size_t len = llamacog_atom_to_string(as_, static_cast<llamacog_handle>(h), buffer, sizeof(buffer));
    return std::string(buffer, len);
}

} // namespace llamacog
