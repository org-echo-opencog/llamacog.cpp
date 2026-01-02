/**
 * @file atomspace.h
 * @brief AtomSpace integration for LlamaCog
 *
 * Provides a lightweight AtomSpace implementation that can work standalone
 * or integrate with the full OpenCog AtomSpace when available.
 */

#ifndef LLAMACOG_ATOMSPACE_H
#define LLAMACOG_ATOMSPACE_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Create a new AtomSpace
 * @return Pointer to AtomSpace, or NULL on failure
 */
llamacog_atomspace * llamacog_atomspace_create(void);

/**
 * @brief Create AtomSpace with size hint
 * @param size_hint Expected number of atoms
 * @return Pointer to AtomSpace, or NULL on failure
 */
llamacog_atomspace * llamacog_atomspace_create_sized(size_t size_hint);

/**
 * @brief Destroy AtomSpace and free all memory
 */
void llamacog_atomspace_destroy(llamacog_atomspace * as);

/**
 * @brief Get number of atoms in AtomSpace
 */
size_t llamacog_atomspace_size(const llamacog_atomspace * as);

/**
 * @brief Clear all atoms from AtomSpace
 */
void llamacog_atomspace_clear(llamacog_atomspace * as);

// --- Node operations ---

/**
 * @brief Add a node to AtomSpace
 * @param as AtomSpace
 * @param type Node type
 * @param name Node name
 * @return Handle to node, or INVALID_HANDLE on failure
 */
llamacog_handle llamacog_add_node(
    llamacog_atomspace * as,
    llamacog_atom_type type,
    const char * name
);

/**
 * @brief Get node by type and name
 * @return Handle if found, INVALID_HANDLE otherwise
 */
llamacog_handle llamacog_get_node(
    const llamacog_atomspace * as,
    llamacog_atom_type type,
    const char * name
);

// --- Link operations ---

/**
 * @brief Add a link to AtomSpace
 * @param as AtomSpace
 * @param type Link type
 * @param outgoing Array of outgoing atom handles
 * @param arity Number of outgoing atoms
 * @return Handle to link, or INVALID_HANDLE on failure
 */
llamacog_handle llamacog_add_link(
    llamacog_atomspace * as,
    llamacog_atom_type type,
    const llamacog_handle * outgoing,
    size_t arity
);

/**
 * @brief Get link by type and outgoing set
 * @return Handle if found, INVALID_HANDLE otherwise
 */
llamacog_handle llamacog_get_link(
    const llamacog_atomspace * as,
    llamacog_atom_type type,
    const llamacog_handle * outgoing,
    size_t arity
);

// --- Atom properties ---

/**
 * @brief Get atom type
 */
llamacog_atom_type llamacog_get_type(
    const llamacog_atomspace * as,
    llamacog_handle handle
);

/**
 * @brief Get node name (returns NULL for links)
 */
const char * llamacog_get_name(
    const llamacog_atomspace * as,
    llamacog_handle handle
);

/**
 * @brief Get outgoing set of a link
 * @param as AtomSpace
 * @param handle Link handle
 * @param outgoing Buffer to store handles (can be NULL to get arity)
 * @param max_arity Maximum handles to store
 * @return Actual arity of link, or 0 if not a link
 */
size_t llamacog_get_outgoing(
    const llamacog_atomspace * as,
    llamacog_handle handle,
    llamacog_handle * outgoing,
    size_t max_arity
);

/**
 * @brief Get incoming set (links pointing to this atom)
 * @param as AtomSpace
 * @param handle Atom handle
 * @param incoming Buffer to store handles
 * @param max_count Maximum handles to store
 * @return Number of incoming links
 */
size_t llamacog_get_incoming(
    const llamacog_atomspace * as,
    llamacog_handle handle,
    llamacog_handle * incoming,
    size_t max_count
);

// --- Truth Values ---

/**
 * @brief Set truth value for atom
 */
void llamacog_set_tv(
    llamacog_atomspace * as,
    llamacog_handle handle,
    llamacog_truth_value tv
);

/**
 * @brief Get truth value for atom
 */
llamacog_truth_value llamacog_get_tv(
    const llamacog_atomspace * as,
    llamacog_handle handle
);

// --- Attention Values ---

/**
 * @brief Set attention value for atom
 */
void llamacog_set_av(
    llamacog_atomspace * as,
    llamacog_handle handle,
    llamacog_attention_value av
);

/**
 * @brief Get attention value for atom
 */
llamacog_attention_value llamacog_get_av(
    const llamacog_atomspace * as,
    llamacog_handle handle
);

/**
 * @brief Stimulate atom (increase STI)
 */
void llamacog_stimulate(
    llamacog_atomspace * as,
    llamacog_handle handle,
    int16_t stimulus
);

// --- Embedding Values ---

/**
 * @brief Set embedding value for atom
 */
void llamacog_set_embedding(
    llamacog_atomspace * as,
    llamacog_handle handle,
    const float * data,
    size_t size
);

/**
 * @brief Get embedding value for atom
 * @return Pointer to embedding data, or NULL if not set
 */
const float * llamacog_get_embedding(
    const llamacog_atomspace * as,
    llamacog_handle handle,
    size_t * size
);

// --- Querying ---

/**
 * @brief Find atoms by type
 * @param as AtomSpace
 * @param type Atom type to find
 * @param subclasses Include subclasses of type
 * @param callback Called for each matching atom
 * @param user_data Passed to callback
 */
void llamacog_get_atoms_by_type(
    const llamacog_atomspace * as,
    llamacog_atom_type type,
    bool subclasses,
    llamacog_atom_callback callback,
    void * user_data
);

/**
 * @brief Find atoms in attentional focus (STI above threshold)
 */
void llamacog_get_attentional_focus(
    const llamacog_atomspace * as,
    int16_t threshold,
    llamacog_atom_callback callback,
    void * user_data
);

/**
 * @brief Find similar atoms by embedding (cosine similarity)
 * @param as AtomSpace
 * @param embedding Query embedding
 * @param size Embedding size
 * @param threshold Minimum similarity [0,1]
 * @param callback Called for each matching atom
 * @param user_data Passed to callback
 */
void llamacog_find_similar(
    const llamacog_atomspace * as,
    const float * embedding,
    size_t size,
    float threshold,
    llamacog_atom_callback callback,
    void * user_data
);

// --- Serialization ---

/**
 * @brief Export AtomSpace to Scheme format
 * @param as AtomSpace
 * @param path File path
 * @return 0 on success, -1 on failure
 */
int llamacog_atomspace_save_scm(
    const llamacog_atomspace * as,
    const char * path
);

/**
 * @brief Import AtomSpace from Scheme format
 * @param as AtomSpace
 * @param path File path
 * @return Number of atoms loaded, or -1 on failure
 */
int llamacog_atomspace_load_scm(
    llamacog_atomspace * as,
    const char * path
);

/**
 * @brief Convert atom to string representation
 * @param as AtomSpace
 * @param handle Atom handle
 * @param buffer Output buffer
 * @param size Buffer size
 * @return Length of string (may exceed size if truncated)
 */
size_t llamacog_atom_to_string(
    const llamacog_atomspace * as,
    llamacog_handle handle,
    char * buffer,
    size_t size
);

#ifdef __cplusplus
}
#endif

// C++ API
#ifdef __cplusplus

#include <string>
#include <vector>
#include <optional>
#include <functional>

namespace llamacog {

// Forward declarations
class Atom;
class Node;
class Link;

/**
 * @brief Handle wrapper with type safety
 */
class Handle {
public:
    Handle() : handle_(LLAMACOG_INVALID_HANDLE) {}
    explicit Handle(llamacog_handle h) : handle_(h) {}

    bool isValid() const { return handle_ != LLAMACOG_INVALID_HANDLE; }
    explicit operator bool() const { return isValid(); }
    operator llamacog_handle() const { return handle_; }

    bool operator==(const Handle& other) const { return handle_ == other.handle_; }
    bool operator!=(const Handle& other) const { return handle_ != other.handle_; }
    bool operator<(const Handle& other) const { return handle_ < other.handle_; }

    size_t hash() const { return std::hash<uint64_t>{}(handle_); }

private:
    llamacog_handle handle_;
};

/**
 * @brief AtomSpace - knowledge graph for cognitive reasoning
 */
class AtomSpace {
public:
    AtomSpace();
    explicit AtomSpace(size_t size_hint);
    ~AtomSpace();

    // Non-copyable, movable
    AtomSpace(const AtomSpace&) = delete;
    AtomSpace& operator=(const AtomSpace&) = delete;
    AtomSpace(AtomSpace&& other) noexcept;
    AtomSpace& operator=(AtomSpace&& other) noexcept;

    // Size and state
    size_t size() const;
    bool empty() const { return size() == 0; }
    void clear();

    // --- Node operations ---

    /**
     * @brief Add or get a node
     */
    Handle addNode(AtomType type, const std::string& name);

    /**
     * @brief Get existing node (doesn't create)
     */
    std::optional<Handle> getNode(AtomType type, const std::string& name) const;

    // Convenience methods for common node types
    Handle addConcept(const std::string& name) {
        return addNode(AtomType::ConceptNode, name);
    }
    Handle addPredicate(const std::string& name) {
        return addNode(AtomType::PredicateNode, name);
    }
    Handle addToken(const std::string& token) {
        return addNode(AtomType::TokenNode, token);
    }

    // --- Link operations ---

    /**
     * @brief Add or get a link
     */
    Handle addLink(AtomType type, const std::vector<Handle>& outgoing);
    Handle addLink(AtomType type, std::initializer_list<Handle> outgoing);

    /**
     * @brief Get existing link (doesn't create)
     */
    std::optional<Handle> getLink(AtomType type, const std::vector<Handle>& outgoing) const;

    // Convenience methods for common link types
    Handle addInheritance(Handle child, Handle parent) {
        return addLink(AtomType::InheritanceLink, {child, parent});
    }
    Handle addSimilarity(Handle a, Handle b) {
        return addLink(AtomType::SimilarityLink, {a, b});
    }
    Handle addEvaluation(Handle predicate, Handle arguments) {
        return addLink(AtomType::EvaluationLink, {predicate, arguments});
    }
    Handle addList(std::initializer_list<Handle> items) {
        return addLink(AtomType::ListLink, items);
    }

    // --- Atom properties ---

    AtomType getType(Handle h) const;
    std::string getName(Handle h) const;
    std::vector<Handle> getOutgoing(Handle h) const;
    std::vector<Handle> getIncoming(Handle h) const;
    size_t getArity(Handle h) const;

    bool isNode(Handle h) const { return llamacog::isNode(getType(h)); }
    bool isLink(Handle h) const { return llamacog::isLink(getType(h)); }

    // --- Truth Values ---

    void setTV(Handle h, const TruthValue& tv);
    TruthValue getTV(Handle h) const;

    // --- Attention Values ---

    void setAV(Handle h, const AttentionValue& av);
    AttentionValue getAV(Handle h) const;
    void stimulate(Handle h, int16_t stimulus);

    // --- Embeddings ---

    void setEmbedding(Handle h, const EmbeddingValue& embedding);
    void setEmbedding(Handle h, const float* data, size_t size);
    std::optional<EmbeddingValue> getEmbedding(Handle h) const;

    // --- Querying ---

    /**
     * @brief Get all atoms of a given type
     */
    std::vector<Handle> getAtomsByType(AtomType type, bool subclasses = false) const;

    /**
     * @brief Get atoms in attentional focus
     */
    std::vector<Handle> getAttentionalFocus(int16_t threshold = 0) const;

    /**
     * @brief Find atoms with similar embeddings
     */
    std::vector<std::pair<Handle, float>> findSimilar(
        const EmbeddingValue& embedding,
        float threshold = 0.7f,
        size_t max_results = 10
    ) const;

    /**
     * @brief Iterate over atoms with callback
     */
    void forEach(AtomType type, std::function<bool(Handle)> callback, bool subclasses = false) const;

    // --- Serialization ---

    bool saveToScheme(const std::string& path) const;
    int loadFromScheme(const std::string& path);

    /**
     * @brief Convert atom to string representation
     */
    std::string atomToString(Handle h) const;

    // Access underlying C struct
    llamacog_atomspace* raw() { return as_; }
    const llamacog_atomspace* raw() const { return as_; }

private:
    llamacog_atomspace* as_;
};

} // namespace llamacog

// Hash support for Handle
namespace std {
template<>
struct hash<llamacog::Handle> {
    size_t operator()(const llamacog::Handle& h) const {
        return h.hash();
    }
};
}

#endif // __cplusplus

#endif // LLAMACOG_ATOMSPACE_H
