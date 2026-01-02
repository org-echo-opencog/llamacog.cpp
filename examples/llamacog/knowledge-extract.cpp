/**
 * @file knowledge-extract.cpp
 * @brief Example: Extract knowledge from text using LLM
 *
 * This example demonstrates how to use LlamaCog to extract
 * structured knowledge (entities and relations) from natural
 * language text and store them in AtomSpace.
 *
 * Usage:
 *   ./llamacog-extract -m model.gguf [-f input.txt]
 */

#include "llamacog/llamacog.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>

void printUsage(const char* program) {
    std::cerr << "Usage: " << program << " -m <model.gguf> [options]\n"
              << "\nOptions:\n"
              << "  -m, --model <path>    Path to GGUF model file (required)\n"
              << "  -f, --file <path>     Input text file to process\n"
              << "  -o, --output <path>   Output knowledge file (.scm)\n"
              << "  -h, --help            Show this help\n"
              << "\nExample:\n"
              << "  " << program << " -m llama-7b.gguf -f article.txt -o knowledge.scm\n";
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string input_file;
    std::string output_file;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        }
        if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        }
        else if ((arg == "-f" || arg == "--file") && i + 1 < argc) {
            input_file = argv[++i];
        }
        else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            output_file = argv[++i];
        }
    }

    if (model_path.empty()) {
        std::cerr << "Error: Model path is required\n\n";
        printUsage(argv[0]);
        return 1;
    }

    llamacog::init();

    try {
        // Configure model
        llamacog::Config config;
        config.model_path = model_path;
        config.n_ctx = 4096;
        config.use_atomspace = true;

        std::cout << "Loading model: " << model_path << "\n";
        llamacog::CognitiveModel model(model_path, config);
        std::cout << "Model loaded.\n\n";

        // Get input text
        std::string text;
        if (!input_file.empty()) {
            std::ifstream file(input_file);
            if (!file.is_open()) {
                std::cerr << "Error: Cannot open input file: " << input_file << "\n";
                return 1;
            }
            std::stringstream buffer;
            buffer << file.rdbuf();
            text = buffer.str();
            std::cout << "Read " << text.size() << " characters from " << input_file << "\n";
        } else {
            // Use example text
            text = R"(
Paris is the capital of France. France is a country in Europe.
The Eiffel Tower is located in Paris and was built in 1889.
Albert Einstein was a physicist who developed the theory of relativity.
Einstein was born in Germany but later became a US citizen.
The moon orbits around the Earth, and the Earth orbits around the Sun.
)";
            std::cout << "Using example text for demonstration.\n";
        }

        std::cout << "\n=== Extracting Knowledge ===\n\n";
        std::cout << "Input text:\n" << text << "\n\n";

        // Extract entities
        std::cout << "Extracting entities...\n";
        auto entities = model.knowledge().extractEntities(text);
        std::cout << "Found " << entities.size() << " entities:\n";
        for (const auto& entity : entities) {
            std::cout << "  - " << entity.text << " (" << entity.type << ")\n";
        }

        // Extract relations using pattern matching
        std::cout << "\nExtracting relations...\n";
        auto relations = model.knowledge().extractRelations(text);
        std::cout << "Found " << relations.size() << " relations\n";

        // Use the LLM to extract more structured knowledge
        std::cout << "\nUsing LLM for knowledge extraction...\n";

        std::string extraction_prompt = R"(Extract knowledge triples from the following text.
For each fact, output it in the format: subject|predicate|object

Text:
)" + text + R"(

Knowledge triples:)";

        llamacog::GenerateParams params;
        params.max_tokens = 512;
        params.temperature = 0.3f; // Lower temperature for factual extraction

        std::string response = model.generate(extraction_prompt, params);
        std::cout << "\nLLM extracted:\n" << response << "\n\n";

        // Parse the LLM output and add to AtomSpace
        std::istringstream iss(response);
        std::string line;
        int added = 0;

        while (std::getline(iss, line)) {
            // Skip empty lines
            if (line.empty() || line[0] == '\n') continue;

            // Parse "subject|predicate|object" format
            size_t pos1 = line.find('|');
            if (pos1 == std::string::npos) continue;

            size_t pos2 = line.find('|', pos1 + 1);
            if (pos2 == std::string::npos) continue;

            std::string subject = line.substr(0, pos1);
            std::string predicate = line.substr(pos1 + 1, pos2 - pos1 - 1);
            std::string object = line.substr(pos2 + 1);

            // Trim whitespace
            auto trim = [](std::string& s) {
                s.erase(0, s.find_first_not_of(" \t"));
                s.erase(s.find_last_not_of(" \t") + 1);
            };
            trim(subject);
            trim(predicate);
            trim(object);

            if (!subject.empty() && !predicate.empty() && !object.empty()) {
                auto h = model.knowledge().addTriple(subject, predicate, object);
                if (h.isValid()) {
                    std::cout << "Added: (" << subject << ") --[" << predicate << "]--> (" << object << ")\n";
                    added++;
                }
            }
        }

        std::cout << "\nAdded " << added << " triples to AtomSpace\n";

        // Show final knowledge base
        std::cout << "\n=== Final Knowledge Base ===\n";
        std::cout << "Total atoms: " << model.atomspace().size() << "\n\n";

        // Show all concept nodes
        auto concepts = model.atomspace().getAtomsByType(llamacog::AtomType::ConceptNode);
        std::cout << "Concepts (" << concepts.size() << "):\n";
        for (const auto& h : concepts) {
            std::cout << "  " << model.atomspace().getName(h) << "\n";
        }

        // Show all evaluation links (facts)
        auto evaluations = model.atomspace().getAtomsByType(llamacog::AtomType::EvaluationLink);
        std::cout << "\nFacts (" << evaluations.size() << "):\n";
        for (const auto& h : evaluations) {
            std::cout << "  " << model.atomspace().atomToString(h) << "\n";
        }

        // Save to file if specified
        if (!output_file.empty()) {
            if (model.saveKnowledge(output_file)) {
                std::cout << "\nKnowledge saved to: " << output_file << "\n";
            } else {
                std::cerr << "\nFailed to save knowledge to: " << output_file << "\n";
            }
        }

        // Demo: Query the knowledge base
        std::cout << "\n=== Knowledge Query Demo ===\n";

        std::string query_subject = "Paris";
        std::cout << "Querying for: " << query_subject << "\n";

        auto results = model.query(query_subject);
        std::cout << "Found " << results.size() << " related atoms:\n";
        for (const auto& h : results) {
            std::cout << "  " << model.atomspace().atomToString(h) << "\n";
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        llamacog::shutdown();
        return 1;
    }

    llamacog::shutdown();
    return 0;
}
