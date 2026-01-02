/**
 * @file knowledge.cpp
 * @brief Knowledge representation and parsing for LlamaCog
 */

#include "llamacog/knowledge.h"

#include <sstream>
#include <fstream>
#include <cctype>
#include <algorithm>
#include <stack>
#include <regex>

// Internal knowledge processor structure
struct llamacog_knowledge {
    llamacog_atomspace* atomspace;
};

// Simple Scheme-like parser
namespace {

struct Token {
    enum Type { LPAREN, RPAREN, STRING, SYMBOL, NUMBER, END };
    Type type;
    std::string value;
};

class Tokenizer {
public:
    explicit Tokenizer(const std::string& input) : input_(input), pos_(0) {}

    Token next() {
        skipWhitespace();

        if (pos_ >= input_.size()) {
            return {Token::END, ""};
        }

        char c = input_[pos_];

        if (c == '(') {
            pos_++;
            return {Token::LPAREN, "("};
        }
        if (c == ')') {
            pos_++;
            return {Token::RPAREN, ")"};
        }
        if (c == '"') {
            return readString();
        }
        if (std::isdigit(c) || (c == '-' && pos_ + 1 < input_.size() && std::isdigit(input_[pos_ + 1]))) {
            return readNumber();
        }
        return readSymbol();
    }

    bool hasMore() const { return pos_ < input_.size(); }

private:
    void skipWhitespace() {
        while (pos_ < input_.size()) {
            char c = input_[pos_];
            if (std::isspace(c)) {
                pos_++;
            } else if (c == ';') {
                // Skip comment to end of line
                while (pos_ < input_.size() && input_[pos_] != '\n') {
                    pos_++;
                }
            } else {
                break;
            }
        }
    }

    Token readString() {
        pos_++; // Skip opening quote
        std::string value;
        while (pos_ < input_.size() && input_[pos_] != '"') {
            if (input_[pos_] == '\\' && pos_ + 1 < input_.size()) {
                pos_++;
                char c = input_[pos_];
                if (c == 'n') value += '\n';
                else if (c == 't') value += '\t';
                else if (c == '\\') value += '\\';
                else if (c == '"') value += '"';
                else value += c;
            } else {
                value += input_[pos_];
            }
            pos_++;
        }
        if (pos_ < input_.size()) pos_++; // Skip closing quote
        return {Token::STRING, value};
    }

    Token readNumber() {
        std::string value;
        if (input_[pos_] == '-') {
            value += input_[pos_++];
        }
        while (pos_ < input_.size() && (std::isdigit(input_[pos_]) || input_[pos_] == '.')) {
            value += input_[pos_++];
        }
        return {Token::NUMBER, value};
    }

    Token readSymbol() {
        std::string value;
        while (pos_ < input_.size()) {
            char c = input_[pos_];
            if (std::isspace(c) || c == '(' || c == ')' || c == '"') break;
            value += c;
            pos_++;
        }
        return {Token::SYMBOL, value};
    }

    std::string input_;
    size_t pos_;
};

// Parse atom type from symbol
llamacog_atom_type parseAtomType(const std::string& name) {
    static const std::unordered_map<std::string, llamacog_atom_type> types = {
        {"ConceptNode", LLAMACOG_CONCEPT_NODE},
        {"Concept", LLAMACOG_CONCEPT_NODE},
        {"PredicateNode", LLAMACOG_PREDICATE_NODE},
        {"Predicate", LLAMACOG_PREDICATE_NODE},
        {"VariableNode", LLAMACOG_VARIABLE_NODE},
        {"Variable", LLAMACOG_VARIABLE_NODE},
        {"NumberNode", LLAMACOG_NUMBER_NODE},
        {"Number", LLAMACOG_NUMBER_NODE},
        {"AnchorNode", LLAMACOG_ANCHOR_NODE},
        {"Anchor", LLAMACOG_ANCHOR_NODE},
        {"SchemaNode", LLAMACOG_SCHEMA_NODE},
        {"Schema", LLAMACOG_SCHEMA_NODE},
        {"TokenNode", LLAMACOG_TOKEN_NODE},
        {"Token", LLAMACOG_TOKEN_NODE},
        {"EmbeddingNode", LLAMACOG_EMBEDDING_NODE},
        {"Embedding", LLAMACOG_EMBEDDING_NODE},
        {"PromptNode", LLAMACOG_PROMPT_NODE},
        {"Prompt", LLAMACOG_PROMPT_NODE},
        {"ResponseNode", LLAMACOG_RESPONSE_NODE},
        {"Response", LLAMACOG_RESPONSE_NODE},

        {"InheritanceLink", LLAMACOG_INHERITANCE_LINK},
        {"Inheritance", LLAMACOG_INHERITANCE_LINK},
        {"SimilarityLink", LLAMACOG_SIMILARITY_LINK},
        {"Similarity", LLAMACOG_SIMILARITY_LINK},
        {"EvaluationLink", LLAMACOG_EVALUATION_LINK},
        {"Evaluation", LLAMACOG_EVALUATION_LINK},
        {"ListLink", LLAMACOG_LIST_LINK},
        {"List", LLAMACOG_LIST_LINK},
        {"SetLink", LLAMACOG_SET_LINK},
        {"Set", LLAMACOG_SET_LINK},
        {"ContextLink", LLAMACOG_CONTEXT_LINK},
        {"Context", LLAMACOG_CONTEXT_LINK},
        {"ReferenceLink", LLAMACOG_REFERENCE_LINK},
        {"Reference", LLAMACOG_REFERENCE_LINK},
        {"SentenceLink", LLAMACOG_SENTENCE_LINK},
        {"Sentence", LLAMACOG_SENTENCE_LINK},
        {"AttentionLink", LLAMACOG_ATTENTION_LINK},
        {"Attention", LLAMACOG_ATTENTION_LINK},
        {"InferenceLink", LLAMACOG_INFERENCE_LINK},
        {"Inference", LLAMACOG_INFERENCE_LINK},
        {"MemoryLink", LLAMACOG_MEMORY_LINK},
        {"Memory", LLAMACOG_MEMORY_LINK},
        {"ReasoningLink", LLAMACOG_REASONING_LINK},
        {"Reasoning", LLAMACOG_REASONING_LINK},
        {"SequentialLink", LLAMACOG_SEQUENTIAL_LINK},
        {"Sequential", LLAMACOG_SEQUENTIAL_LINK},
        {"BindLink", LLAMACOG_BIND_LINK},
        {"Bind", LLAMACOG_BIND_LINK},
    };

    auto it = types.find(name);
    if (it != types.end()) {
        return it->second;
    }
    return LLAMACOG_CONCEPT_NODE; // Default
}

bool isNodeType(llamacog_atom_type type) {
    return type < 100;
}

// Recursive parser
class SchemeParser {
public:
    SchemeParser(llamacog_atomspace* as, const std::string& input)
        : as_(as), tokenizer_(input) {}

    llamacog_handle parse() {
        Token tok = tokenizer_.next();
        if (tok.type == Token::END) {
            return LLAMACOG_INVALID_HANDLE;
        }
        return parseExpr(tok);
    }

private:
    llamacog_handle parseExpr(Token tok) {
        if (tok.type == Token::LPAREN) {
            return parseList();
        }
        return LLAMACOG_INVALID_HANDLE;
    }

    llamacog_handle parseList() {
        Token type_tok = tokenizer_.next();
        if (type_tok.type != Token::SYMBOL) {
            skipToCloseParen();
            return LLAMACOG_INVALID_HANDLE;
        }

        llamacog_atom_type type = parseAtomType(type_tok.value);

        if (isNodeType(type)) {
            // Parse node: (TypeNode "name")
            Token name_tok = tokenizer_.next();
            if (name_tok.type != Token::STRING) {
                skipToCloseParen();
                return LLAMACOG_INVALID_HANDLE;
            }

            Token close = tokenizer_.next();
            if (close.type != Token::RPAREN) {
                // Might have TV or other annotations - skip them
                skipToCloseParen();
            }

            return llamacog_add_node(as_, type, name_tok.value.c_str());
        } else {
            // Parse link: (TypeLink atom1 atom2 ...)
            std::vector<llamacog_handle> outgoing;

            while (true) {
                Token tok = tokenizer_.next();
                if (tok.type == Token::RPAREN) break;
                if (tok.type == Token::END) break;

                llamacog_handle h = parseExpr(tok);
                if (h != LLAMACOG_INVALID_HANDLE) {
                    outgoing.push_back(h);
                }
            }

            if (outgoing.empty()) {
                return LLAMACOG_INVALID_HANDLE;
            }

            return llamacog_add_link(as_, type, outgoing.data(), outgoing.size());
        }
    }

    void skipToCloseParen() {
        int depth = 1;
        while (depth > 0) {
            Token tok = tokenizer_.next();
            if (tok.type == Token::LPAREN) depth++;
            else if (tok.type == Token::RPAREN) depth--;
            else if (tok.type == Token::END) break;
        }
    }

    llamacog_atomspace* as_;
    Tokenizer tokenizer_;
};

} // anonymous namespace

// C API Implementation

extern "C" {

llamacog_knowledge* llamacog_knowledge_create(llamacog_atomspace* as) {
    if (!as) return nullptr;

    auto* kn = new (std::nothrow) llamacog_knowledge();
    if (kn) {
        kn->atomspace = as;
    }
    return kn;
}

void llamacog_knowledge_destroy(llamacog_knowledge* kn) {
    delete kn;
}

llamacog_handle llamacog_parse_scheme(
    llamacog_knowledge* kn,
    const char* scheme
) {
    if (!kn || !scheme) return LLAMACOG_INVALID_HANDLE;

    SchemeParser parser(kn->atomspace, scheme);
    return parser.parse();
}

int llamacog_parse_scheme_file(
    llamacog_knowledge* kn,
    const char* path
) {
    if (!kn || !path) return -1;

    std::ifstream file(path);
    if (!file.is_open()) return -1;

    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();

    int count = 0;
    Tokenizer tokenizer(content);

    while (tokenizer.hasMore()) {
        SchemeParser parser(kn->atomspace, content.substr(0)); // Need position tracking
        llamacog_handle h = parser.parse();
        if (h != LLAMACOG_INVALID_HANDLE) {
            count++;
        }
        // Note: This is simplified - proper implementation would track position
        break; // For now, just parse one expression
    }

    return count;
}

size_t llamacog_to_scheme(
    const llamacog_knowledge* kn,
    llamacog_handle handle,
    char* buffer,
    size_t size
) {
    if (!kn || handle == LLAMACOG_INVALID_HANDLE || !buffer || size == 0) return 0;
    return llamacog_atom_to_string(kn->atomspace, handle, buffer, size);
}

llamacog_handle llamacog_parse_triple(
    llamacog_knowledge* kn,
    const char* subject,
    const char* predicate,
    const char* object
) {
    if (!kn || !subject || !predicate || !object) return LLAMACOG_INVALID_HANDLE;

    // Create nodes
    llamacog_handle subj = llamacog_add_node(kn->atomspace, LLAMACOG_CONCEPT_NODE, subject);
    llamacog_handle pred = llamacog_add_node(kn->atomspace, LLAMACOG_PREDICATE_NODE, predicate);
    llamacog_handle obj = llamacog_add_node(kn->atomspace, LLAMACOG_CONCEPT_NODE, object);

    if (subj == LLAMACOG_INVALID_HANDLE ||
        pred == LLAMACOG_INVALID_HANDLE ||
        obj == LLAMACOG_INVALID_HANDLE) {
        return LLAMACOG_INVALID_HANDLE;
    }

    // Create (EvaluationLink (Predicate pred) (ListLink subj obj))
    llamacog_handle list_args[] = {subj, obj};
    llamacog_handle list = llamacog_add_link(kn->atomspace, LLAMACOG_LIST_LINK, list_args, 2);
    if (list == LLAMACOG_INVALID_HANDLE) return LLAMACOG_INVALID_HANDLE;

    llamacog_handle eval_args[] = {pred, list};
    return llamacog_add_link(kn->atomspace, LLAMACOG_EVALUATION_LINK, eval_args, 2);
}

int llamacog_parse_triples(
    llamacog_knowledge* kn,
    const char* text,
    char delimiter
) {
    if (!kn || !text) return 0;

    std::istringstream iss(text);
    std::string line;
    int count = 0;

    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;

        size_t pos1 = line.find(delimiter);
        if (pos1 == std::string::npos) continue;

        size_t pos2 = line.find(delimiter, pos1 + 1);
        if (pos2 == std::string::npos) continue;

        std::string subj = line.substr(0, pos1);
        std::string pred = line.substr(pos1 + 1, pos2 - pos1 - 1);
        std::string obj = line.substr(pos2 + 1);

        // Trim whitespace
        auto trim = [](std::string& s) {
            s.erase(0, s.find_first_not_of(" \t\r\n"));
            s.erase(s.find_last_not_of(" \t\r\n") + 1);
        };
        trim(subj);
        trim(pred);
        trim(obj);

        if (!subj.empty() && !pred.empty() && !obj.empty()) {
            if (llamacog_parse_triple(kn, subj.c_str(), pred.c_str(), obj.c_str()) != LLAMACOG_INVALID_HANDLE) {
                count++;
            }
        }
    }

    return count;
}

size_t llamacog_extract_entities(
    llamacog_knowledge* kn,
    const char* text,
    llamacog_handle* entities,
    size_t max_entities
) {
    if (!kn || !text || !entities) return 0;

    // Simple entity extraction: split on whitespace and punctuation
    // Real implementation would use NER model
    std::vector<llamacog_handle> result;
    std::string input(text);

    // Simple word tokenization
    std::regex word_regex(R"(\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b)");
    auto words_begin = std::sregex_iterator(input.begin(), input.end(), word_regex);
    auto words_end = std::sregex_iterator();

    for (auto it = words_begin; it != words_end && result.size() < max_entities; ++it) {
        std::string word = it->str();
        llamacog_handle h = llamacog_add_node(kn->atomspace, LLAMACOG_CONCEPT_NODE, word.c_str());
        if (h != LLAMACOG_INVALID_HANDLE) {
            result.push_back(h);
        }
    }

    size_t count = std::min(result.size(), max_entities);
    for (size_t i = 0; i < count; ++i) {
        entities[i] = result[i];
    }
    return count;
}

size_t llamacog_extract_relations(
    llamacog_knowledge* kn,
    const char* text,
    llamacog_handle* relations,
    size_t max_relations
) {
    if (!kn || !text || !relations) return 0;

    // Simple pattern-based relation extraction
    // Real implementation would use dependency parsing or RE model
    std::vector<llamacog_handle> result;
    std::string input(text);

    // Pattern: "X is a Y" -> (Inheritance X Y)
    std::regex is_a_pattern(R"((\w+)\s+is\s+(?:a|an)\s+(\w+))");
    auto matches_begin = std::sregex_iterator(input.begin(), input.end(), is_a_pattern);
    auto matches_end = std::sregex_iterator();

    for (auto it = matches_begin; it != matches_end && result.size() < max_relations; ++it) {
        std::string subj = (*it)[1].str();
        std::string obj = (*it)[2].str();

        llamacog_handle h_subj = llamacog_add_node(kn->atomspace, LLAMACOG_CONCEPT_NODE, subj.c_str());
        llamacog_handle h_obj = llamacog_add_node(kn->atomspace, LLAMACOG_CONCEPT_NODE, obj.c_str());

        if (h_subj != LLAMACOG_INVALID_HANDLE && h_obj != LLAMACOG_INVALID_HANDLE) {
            llamacog_handle args[] = {h_subj, h_obj};
            llamacog_handle link = llamacog_add_link(kn->atomspace, LLAMACOG_INHERITANCE_LINK, args, 2);
            if (link != LLAMACOG_INVALID_HANDLE) {
                result.push_back(link);
            }
        }
    }

    size_t count = std::min(result.size(), max_relations);
    for (size_t i = 0; i < count; ++i) {
        relations[i] = result[i];
    }
    return count;
}

llamacog_handle llamacog_parse_sentence(
    llamacog_knowledge* kn,
    const char* sentence
) {
    if (!kn || !sentence) return LLAMACOG_INVALID_HANDLE;

    // Simple word tokenization for sentence structure
    std::vector<llamacog_handle> words;
    std::istringstream iss(sentence);
    std::string word;

    while (iss >> word) {
        // Remove punctuation
        word.erase(std::remove_if(word.begin(), word.end(),
            [](char c) { return std::ispunct(c); }), word.end());

        if (!word.empty()) {
            llamacog_handle h = llamacog_add_node(kn->atomspace, LLAMACOG_CONCEPT_NODE, word.c_str());
            if (h != LLAMACOG_INVALID_HANDLE) {
                words.push_back(h);
            }
        }
    }

    if (words.empty()) return LLAMACOG_INVALID_HANDLE;

    return llamacog_add_link(kn->atomspace, LLAMACOG_SENTENCE_LINK, words.data(), words.size());
}

size_t llamacog_sentence_to_text(
    const llamacog_knowledge* kn,
    llamacog_handle sentence,
    char* buffer,
    size_t size
) {
    if (!kn || sentence == LLAMACOG_INVALID_HANDLE || !buffer || size == 0) return 0;

    // Get outgoing atoms (words)
    std::vector<llamacog_handle> words(64);
    size_t n_words = llamacog_get_outgoing(kn->atomspace, sentence, words.data(), words.size());

    std::ostringstream ss;
    for (size_t i = 0; i < n_words; ++i) {
        if (i > 0) ss << " ";
        const char* name = llamacog_get_name(kn->atomspace, words[i]);
        if (name) ss << name;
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

size_t llamacog_extract_frames(
    llamacog_knowledge* kn,
    const char* text,
    llamacog_frame* frames,
    size_t max_frames
) {
    // Placeholder - semantic frame extraction requires more sophisticated NLP
    (void)kn;
    (void)text;
    (void)frames;
    (void)max_frames;
    return 0;
}

void llamacog_free_frames(llamacog_frame* frames, size_t n_frames) {
    (void)frames;
    (void)n_frames;
    // Frames use internal strings, nothing to free in current implementation
}

} // extern "C"

// C++ API Implementation

namespace llamacog {

Knowledge::Knowledge(AtomSpace& atomspace)
    : kn_(llamacog_knowledge_create(atomspace.raw()))
    , atomspace_(atomspace) {}

Knowledge::~Knowledge() {
    llamacog_knowledge_destroy(kn_);
}

Handle Knowledge::parseScheme(const std::string& scheme) {
    return Handle(llamacog_parse_scheme(kn_, scheme.c_str()));
}

int Knowledge::parseSchemeFile(const std::string& path) {
    return llamacog_parse_scheme_file(kn_, path.c_str());
}

std::string Knowledge::toScheme(Handle h) const {
    char buffer[4096];
    size_t len = llamacog_to_scheme(kn_, static_cast<llamacog_handle>(h), buffer, sizeof(buffer));
    return std::string(buffer, len);
}

Handle Knowledge::addTriple(const Triple& triple) {
    return addTriple(triple.subject, triple.predicate, triple.object);
}

Handle Knowledge::addTriple(
    const std::string& subject,
    const std::string& predicate,
    const std::string& object
) {
    return Handle(llamacog_parse_triple(kn_, subject.c_str(), predicate.c_str(), object.c_str()));
}

std::vector<Handle> Knowledge::parseTriples(const std::string& text, char delimiter) {
    std::vector<Handle> result;
    // Parse and collect handles
    // Note: Current C API doesn't return individual handles, so we approximate
    int count = llamacog_parse_triples(kn_, text.c_str(), delimiter);
    (void)count;
    return result;
}

std::vector<Entity> Knowledge::extractEntities(const std::string& text) {
    std::vector<llamacog_handle> handles(100);
    size_t count = llamacog_extract_entities(kn_, text.c_str(), handles.data(), handles.size());

    std::vector<Entity> result;
    result.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        Entity entity;
        entity.atom = Handle(handles[i]);
        const char* name = llamacog_get_name(atomspace_.raw(), handles[i]);
        if (name) entity.text = name;
        entity.type = "CONCEPT";
        result.push_back(std::move(entity));
    }

    return result;
}

std::vector<Triple> Knowledge::extractRelations(const std::string& text) {
    std::vector<llamacog_handle> handles(100);
    size_t count = llamacog_extract_relations(kn_, text.c_str(), handles.data(), handles.size());

    std::vector<Triple> result;
    // Would need to extract triple info from the handles
    (void)count;
    return result;
}

std::vector<Frame> Knowledge::extractFrames(const std::string& text) {
    std::vector<llamacog_frame> c_frames(32);
    size_t count = llamacog_extract_frames(kn_, text.c_str(), c_frames.data(), c_frames.size());

    std::vector<Frame> result;
    result.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        Frame frame;
        if (c_frames[i].frame_type) frame.type = c_frames[i].frame_type;
        frame.atom = Handle(c_frames[i].frame_atom);
        for (size_t j = 0; j < c_frames[i].n_roles; ++j) {
            frame.roles[c_frames[i].role_names[j]] = Handle(c_frames[i].role_atoms[j]);
        }
        result.push_back(std::move(frame));
    }

    llamacog_free_frames(c_frames.data(), count);
    return result;
}

Handle Knowledge::parseSentence(const std::string& sentence) {
    return Handle(llamacog_parse_sentence(kn_, sentence.c_str()));
}

std::string Knowledge::sentenceToText(Handle sentence) const {
    char buffer[4096];
    size_t len = llamacog_sentence_to_text(kn_, static_cast<llamacog_handle>(sentence),
                                            buffer, sizeof(buffer));
    return std::string(buffer, len);
}

std::vector<Triple> Knowledge::findTriples(
    const std::string& subject,
    const std::string& predicate,
    const std::string& object
) const {
    // TODO: Implement pattern matching query
    (void)subject;
    (void)predicate;
    (void)object;
    return {};
}

std::vector<std::pair<std::string, std::string>> Knowledge::getPredicates(
    const std::string& subject
) const {
    // TODO: Implement
    (void)subject;
    return {};
}

bool Knowledge::hasRelation(
    const std::string& subject,
    const std::string& predicate,
    const std::string& object
) const {
    // Check if this specific relation exists
    auto h_subj = atomspace_.getNode(AtomType::ConceptNode, subject);
    auto h_pred = atomspace_.getNode(AtomType::PredicateNode, predicate);
    auto h_obj = atomspace_.getNode(AtomType::ConceptNode, object);

    if (!h_subj || !h_pred || !h_obj) return false;

    // Check for EvaluationLink
    auto list = atomspace_.getLink(AtomType::ListLink, {*h_subj, *h_obj});
    if (!list) return false;

    auto eval = atomspace_.getLink(AtomType::EvaluationLink, {*h_pred, *list});
    return eval.has_value();
}

// Utility functions

AtomType parseAtomType(const std::string& name) {
    return static_cast<AtomType>(::parseAtomType(name));
}

std::string atomTypeToScheme(AtomType type) {
    return atomTypeName(type);
}

std::string escapeScheme(const std::string& str) {
    std::string result;
    result.reserve(str.size() + 10);
    for (char c : str) {
        if (c == '"') result += "\\\"";
        else if (c == '\\') result += "\\\\";
        else if (c == '\n') result += "\\n";
        else if (c == '\t') result += "\\t";
        else result += c;
    }
    return result;
}

std::string unescapeScheme(const std::string& str) {
    std::string result;
    result.reserve(str.size());
    for (size_t i = 0; i < str.size(); ++i) {
        if (str[i] == '\\' && i + 1 < str.size()) {
            char c = str[++i];
            if (c == 'n') result += '\n';
            else if (c == 't') result += '\t';
            else if (c == '\\') result += '\\';
            else if (c == '"') result += '"';
            else result += c;
        } else {
            result += str[i];
        }
    }
    return result;
}

} // namespace llamacog
