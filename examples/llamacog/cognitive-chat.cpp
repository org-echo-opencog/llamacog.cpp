/**
 * @file cognitive-chat.cpp
 * @brief Example: Cognitive chat with knowledge grounding
 *
 * This example demonstrates how to use LlamaCog for knowledge-grounded
 * conversations, where the LLM's responses are informed by a knowledge
 * graph stored in AtomSpace.
 *
 * Usage:
 *   ./llamacog-chat -m model.gguf [-k knowledge.scm]
 */

#include "llamacog/llamacog.h"

#include <iostream>
#include <string>
#include <vector>
#include <cstring>

void printUsage(const char* program) {
    std::cerr << "Usage: " << program << " -m <model.gguf> [options]\n"
              << "\nOptions:\n"
              << "  -m, --model <path>      Path to GGUF model file (required)\n"
              << "  -k, --knowledge <path>  Path to knowledge file (.scm)\n"
              << "  -c, --ctx <n>           Context size (default: 4096)\n"
              << "  -t, --threads <n>       Number of threads (default: 4)\n"
              << "  -ngl, --n-gpu-layers <n> GPU layers to offload (default: 0)\n"
              << "  --temp <f>              Temperature (default: 0.7)\n"
              << "  -h, --help              Show this help\n"
              << "\nExample:\n"
              << "  " << program << " -m llama-7b.gguf -k animals.scm\n";
}

int main(int argc, char** argv) {
    // Parse arguments
    std::string model_path;
    std::string knowledge_path;
    int n_ctx = 4096;
    int n_threads = 4;
    int n_gpu_layers = 0;
    float temperature = 0.7f;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        }
        if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        }
        else if ((arg == "-k" || arg == "--knowledge") && i + 1 < argc) {
            knowledge_path = argv[++i];
        }
        else if ((arg == "-c" || arg == "--ctx") && i + 1 < argc) {
            n_ctx = std::stoi(argv[++i]);
        }
        else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            n_threads = std::stoi(argv[++i]);
        }
        else if ((arg == "-ngl" || arg == "--n-gpu-layers") && i + 1 < argc) {
            n_gpu_layers = std::stoi(argv[++i]);
        }
        else if (arg == "--temp" && i + 1 < argc) {
            temperature = std::stof(argv[++i]);
        }
    }

    if (model_path.empty()) {
        std::cerr << "Error: Model path is required\n\n";
        printUsage(argv[0]);
        return 1;
    }

    // Initialize LlamaCog
    std::cout << "Initializing LlamaCog " << llamacog::version() << "...\n";
    llamacog::init();

    try {
        // Configure the model
        llamacog::Config config;
        config.model_path = model_path;
        config.n_ctx = n_ctx;
        config.n_threads = n_threads;
        config.n_gpu_layers = n_gpu_layers;
        config.temperature = temperature;
        config.use_atomspace = true;
        config.knowledge_file = knowledge_path;

        std::cout << "Loading model: " << model_path << "\n";
        llamacog::CognitiveModel model(model_path, config);

        std::cout << "Model loaded successfully.\n";
        std::cout << "AtomSpace size: " << model.atomspace().size() << " atoms\n";

        // Add some example knowledge if no file provided
        if (knowledge_path.empty()) {
            std::cout << "Adding example knowledge...\n";

            // Add taxonomic knowledge
            model.addInheritance("cat", "animal");
            model.addInheritance("dog", "animal");
            model.addInheritance("animal", "living-thing");
            model.addInheritance("mammal", "animal");
            model.addInheritance("cat", "mammal");
            model.addInheritance("dog", "mammal");

            // Add facts
            model.addFact("has-legs", {"cat", "4"});
            model.addFact("has-legs", {"dog", "4"});
            model.addFact("says", {"cat", "meow"});
            model.addFact("says", {"dog", "bark"});
            model.addFact("eats", {"cat", "fish"});
            model.addFact("eats", {"dog", "meat"});

            // Add similarity
            model.addSimilarity("cat", "dog");

            std::cout << "Added " << model.atomspace().size() << " atoms\n";
        }

        // Chat loop
        std::cout << "\n=== LlamaCog Cognitive Chat ===\n";
        std::cout << "Type 'quit' to exit, 'atoms' to show knowledge base,\n";
        std::cout << "'add <scheme>' to add knowledge.\n\n";

        std::vector<llamacog::Message> history;

        // Add system message
        history.push_back(llamacog::Message::system(
            "You are a helpful assistant with access to a knowledge base. "
            "Use the provided knowledge to give accurate, grounded answers."
        ));

        while (true) {
            std::cout << "You: ";
            std::string input;
            std::getline(std::cin, input);

            if (input.empty()) continue;

            if (input == "quit" || input == "exit") {
                break;
            }

            if (input == "atoms") {
                std::cout << "\n=== Knowledge Base ===\n";

                // Show concepts
                auto concepts = model.atomspace().getAtomsByType(llamacog::AtomType::ConceptNode);
                std::cout << "Concepts (" << concepts.size() << "):\n";
                for (const auto& h : concepts) {
                    std::cout << "  " << model.atomspace().atomToString(h) << "\n";
                }

                // Show inheritance links
                auto inheritances = model.atomspace().getAtomsByType(llamacog::AtomType::InheritanceLink);
                std::cout << "\nInheritance (" << inheritances.size() << "):\n";
                for (const auto& h : inheritances) {
                    std::cout << "  " << model.atomspace().atomToString(h) << "\n";
                }

                // Show evaluations
                auto evaluations = model.atomspace().getAtomsByType(llamacog::AtomType::EvaluationLink);
                std::cout << "\nFacts (" << evaluations.size() << "):\n";
                for (const auto& h : evaluations) {
                    std::cout << "  " << model.atomspace().atomToString(h) << "\n";
                }

                std::cout << "\nTotal: " << model.atomspace().size() << " atoms\n\n";
                continue;
            }

            if (input.substr(0, 4) == "add ") {
                std::string scheme = input.substr(4);
                auto h = model.knowledge().parseScheme(scheme);
                if (h.isValid()) {
                    std::cout << "Added: " << model.atomspace().atomToString(h) << "\n";
                } else {
                    std::cout << "Failed to parse: " << scheme << "\n";
                }
                continue;
            }

            // Add user message
            history.push_back(llamacog::Message::user(input));

            // Generate response with knowledge grounding
            std::cout << "Assistant: " << std::flush;

            llamacog::GenerateParams params;
            params.max_tokens = 256;
            params.temperature = temperature;
            params.use_knowledge = true;

            std::string response;

            // Try to generate with knowledge first
            auto relevant = model.bridge().retrieveContext(input, 5, 0.5f);
            if (!relevant.empty()) {
                std::string context = model.bridge().contextToText(relevant);
                std::cout << "[Using " << relevant.size() << " relevant atoms]\n";

                // Augment the prompt with context
                std::string augmented_input = context + "\n\nUser question: " + input;
                auto temp_history = history;
                temp_history.back().content = augmented_input;

                response = model.chat(temp_history, params);
            } else {
                response = model.chat(history, params);
            }

            std::cout << response << "\n\n";

            // Add assistant response to history
            history.push_back(llamacog::Message::assistant(response));

            // Keep history manageable
            while (history.size() > 20) {
                history.erase(history.begin() + 1); // Keep system message
            }
        }

        std::cout << "Goodbye!\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        llamacog::shutdown();
        return 1;
    }

    llamacog::shutdown();
    return 0;
}
