/**
 * @file knowledge.h
 * @brief Knowledge representation and conversion for LlamaCog
 *
 * Provides utilities for:
 * - Converting between LLM text and AtomSpace representations
 * - Knowledge extraction from natural language
 * - Scheme parser for OpenCog-compatible knowledge files
 */

#ifndef LLAMACOG_KNOWLEDGE_H
#define LLAMACOG_KNOWLEDGE_H

#include "types.h"
#include "atomspace.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Knowledge parser/converter instance
 */
typedef struct llamacog_knowledge llamacog_knowledge;

/**
 * @brief Create knowledge processor
 * @param as AtomSpace to store knowledge
 * @return Knowledge processor, or NULL on failure
 */
llamacog_knowledge * llamacog_knowledge_create(llamacog_atomspace * as);

/**
 * @brief Destroy knowledge processor
 */
void llamacog_knowledge_destroy(llamacog_knowledge * kn);

// --- Scheme Parser ---

/**
 * @brief Parse Scheme expression and add to AtomSpace
 * @param kn Knowledge processor
 * @param scheme Scheme expression string
 * @return Handle to created atom, or INVALID_HANDLE on error
 */
llamacog_handle llamacog_parse_scheme(
    llamacog_knowledge * kn,
    const char * scheme
);

/**
 * @brief Parse Scheme file and add to AtomSpace
 * @param kn Knowledge processor
 * @param path File path
 * @return Number of atoms created, or -1 on error
 */
int llamacog_parse_scheme_file(
    llamacog_knowledge * kn,
    const char * path
);

/**
 * @brief Convert atom to Scheme expression
 * @param kn Knowledge processor
 * @param handle Atom handle
 * @param buffer Output buffer
 * @param size Buffer size
 * @return Length of Scheme expression
 */
size_t llamacog_to_scheme(
    const llamacog_knowledge * kn,
    llamacog_handle handle,
    char * buffer,
    size_t size
);

// --- Triple Parser ---

/**
 * @brief Parse triple (subject, predicate, object) and add to AtomSpace
 * @param kn Knowledge processor
 * @param subject Subject text
 * @param predicate Predicate text
 * @param object Object text
 * @return Handle to EvaluationLink
 */
llamacog_handle llamacog_parse_triple(
    llamacog_knowledge * kn,
    const char * subject,
    const char * predicate,
    const char * object
);

/**
 * @brief Parse triples from TSV/CSV format
 * @param kn Knowledge processor
 * @param text Tab or comma separated triples
 * @param delimiter Delimiter character
 * @return Number of triples parsed
 */
int llamacog_parse_triples(
    llamacog_knowledge * kn,
    const char * text,
    char delimiter
);

// --- Natural Language Processing ---

/**
 * @brief Extract entities from text
 * @param kn Knowledge processor
 * @param text Input text
 * @param entities Output buffer for entity handles
 * @param max_entities Maximum entities
 * @return Number of entities extracted
 */
size_t llamacog_extract_entities(
    llamacog_knowledge * kn,
    const char * text,
    llamacog_handle * entities,
    size_t max_entities
);

/**
 * @brief Extract relations from text
 * @param kn Knowledge processor
 * @param text Input text
 * @param relations Output buffer for relation handles
 * @param max_relations Maximum relations
 * @return Number of relations extracted
 */
size_t llamacog_extract_relations(
    llamacog_knowledge * kn,
    const char * text,
    llamacog_handle * relations,
    size_t max_relations
);

// --- Sentence Structure ---

/**
 * @brief Parse sentence into linguistic atoms
 * @param kn Knowledge processor
 * @param sentence Sentence text
 * @return Handle to SentenceLink
 */
llamacog_handle llamacog_parse_sentence(
    llamacog_knowledge * kn,
    const char * sentence
);

/**
 * @brief Convert sentence atoms back to text
 * @param kn Knowledge processor
 * @param sentence SentenceLink handle
 * @param buffer Output buffer
 * @param size Buffer size
 * @return Length of text
 */
size_t llamacog_sentence_to_text(
    const llamacog_knowledge * kn,
    llamacog_handle sentence,
    char * buffer,
    size_t size
);

// --- Semantic Frame Extraction ---

/**
 * @brief Semantic frame structure
 */
typedef struct llamacog_frame {
    const char * frame_type;      // Frame type (e.g., "Causation", "Motion")
    llamacog_handle frame_atom;    // Frame atom in AtomSpace
    size_t n_roles;               // Number of roles
    const char ** role_names;     // Role names
    llamacog_handle * role_atoms; // Atoms filling each role
} llamacog_frame;

/**
 * @brief Extract semantic frames from text
 * @param kn Knowledge processor
 * @param text Input text
 * @param frames Output buffer for frames
 * @param max_frames Maximum frames
 * @return Number of frames extracted
 */
size_t llamacog_extract_frames(
    llamacog_knowledge * kn,
    const char * text,
    llamacog_frame * frames,
    size_t max_frames
);

/**
 * @brief Free frame structures
 */
void llamacog_free_frames(llamacog_frame * frames, size_t n_frames);

#ifdef __cplusplus
}
#endif

// C++ API
#ifdef __cplusplus

#include <string>
#include <vector>
#include <unordered_map>

namespace llamacog {

/**
 * @brief Triple representation
 */
struct Triple {
    std::string subject;
    std::string predicate;
    std::string object;
    TruthValue tv;

    Triple(std::string s, std::string p, std::string o)
        : subject(std::move(s)), predicate(std::move(p)), object(std::move(o)) {}
};

/**
 * @brief Semantic frame
 */
struct Frame {
    std::string type;
    Handle atom;
    std::unordered_map<std::string, Handle> roles;
};

/**
 * @brief Entity with metadata
 */
struct Entity {
    std::string text;
    std::string type;  // PERSON, ORG, LOC, etc.
    Handle atom;
    int start_pos;
    int end_pos;
};

/**
 * @brief Knowledge processor
 */
class Knowledge {
public:
    explicit Knowledge(AtomSpace& atomspace);
    ~Knowledge();

    // Non-copyable
    Knowledge(const Knowledge&) = delete;
    Knowledge& operator=(const Knowledge&) = delete;

    // --- Scheme Operations ---

    /**
     * @brief Parse Scheme expression
     */
    Handle parseScheme(const std::string& scheme);

    /**
     * @brief Parse Scheme file
     */
    int parseSchemeFile(const std::string& path);

    /**
     * @brief Convert atom to Scheme
     */
    std::string toScheme(Handle h) const;

    // --- Triple Operations ---

    /**
     * @brief Add triple to AtomSpace
     */
    Handle addTriple(const Triple& triple);
    Handle addTriple(const std::string& subject,
                     const std::string& predicate,
                     const std::string& object);

    /**
     * @brief Parse triples from text
     */
    std::vector<Handle> parseTriples(const std::string& text, char delimiter = '\t');

    // --- Natural Language Processing ---

    /**
     * @brief Extract named entities from text
     */
    std::vector<Entity> extractEntities(const std::string& text);

    /**
     * @brief Extract relations as triples
     */
    std::vector<Triple> extractRelations(const std::string& text);

    /**
     * @brief Extract semantic frames
     */
    std::vector<Frame> extractFrames(const std::string& text);

    // --- Sentence Operations ---

    /**
     * @brief Parse sentence into atoms
     */
    Handle parseSentence(const std::string& sentence);

    /**
     * @brief Convert sentence atoms to text
     */
    std::string sentenceToText(Handle sentence) const;

    // --- Query Helpers ---

    /**
     * @brief Find all triples matching pattern
     * @param subject Subject pattern (empty = wildcard)
     * @param predicate Predicate pattern (empty = wildcard)
     * @param object Object pattern (empty = wildcard)
     */
    std::vector<Triple> findTriples(
        const std::string& subject = "",
        const std::string& predicate = "",
        const std::string& object = ""
    ) const;

    /**
     * @brief Get all predicates for subject
     */
    std::vector<std::pair<std::string, std::string>> getPredicates(
        const std::string& subject
    ) const;

    /**
     * @brief Check if relation exists
     */
    bool hasRelation(
        const std::string& subject,
        const std::string& predicate,
        const std::string& object
    ) const;

    // Access underlying C struct
    llamacog_knowledge* raw() { return kn_; }
    const llamacog_knowledge* raw() const { return kn_; }

private:
    llamacog_knowledge* kn_;
    AtomSpace& atomspace_;
};

// --- Utility Functions ---

/**
 * @brief Parse Scheme atom type
 */
AtomType parseAtomType(const std::string& name);

/**
 * @brief Get Scheme name for atom type
 */
std::string atomTypeToScheme(AtomType type);

/**
 * @brief Escape string for Scheme output
 */
std::string escapeScheme(const std::string& str);

/**
 * @brief Unescape Scheme string
 */
std::string unescapeScheme(const std::string& str);

} // namespace llamacog

#endif // __cplusplus

#endif // LLAMACOG_KNOWLEDGE_H
