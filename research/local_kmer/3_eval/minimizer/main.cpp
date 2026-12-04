#include "sha256.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Rank {
    std::array<std::uint8_t, 32> digest;
    std::string word;
};

static bool less_rank(const Rank& left, const Rank& right) {
    return left.digest < right.digest ||
           (left.digest == right.digest && left.word < right.word);
}

static int read_window(const std::string& path) {
    std::ifstream input(path);
    std::string text((std::istreambuf_iterator<char>(input)), {});
    const auto colon = text.find(':');
    if (!input || colon == std::string::npos)
        throw std::runtime_error("cannot parse config window");
    return std::stoi(text.substr(colon + 1));
}

static std::vector<int> select_minimizers(const std::string& sequence, int window) {
    constexpr int k = 21;
    std::vector<int> selected;
    if (sequence.size() < k) return selected;

    const int occurrence_count = static_cast<int>(sequence.size()) - k + 1;
    std::vector<Rank> ranks;
    ranks.reserve(occurrence_count);
    for (int start = 0; start < occurrence_count; ++start) {
        std::string word = sequence.substr(start, k);
        ranks.push_back({sha256(word), std::move(word)});
    }

    std::vector<bool> selected_membership(occurrence_count, false);
    if (occurrence_count < window) {
        // This case is still a well-defined boundary-aware local call: use the
        // one clipped window containing all complete occurrences.
        int minimum = 0;
        for (int offset = 1; offset < occurrence_count; ++offset)
            if (less_rank(ranks[offset], ranks[minimum])) minimum = offset;
        selected_membership[minimum] = true;
    } else {
        for (int window_start = 0; window_start + window <= occurrence_count; ++window_start) {
            int minimum = window_start;
            for (int offset = 1; offset < window; ++offset) {
                const int candidate = window_start + offset;
                // Exact equal ranks retain the leftmost occurrence.
                if (less_rank(ranks[candidate], ranks[minimum])) minimum = candidate;
            }
            selected_membership[minimum] = true;
        }
    }
    for (int start = 0; start < occurrence_count; ++start)
        if (selected_membership[start]) selected.push_back(start);
    return selected;
}

int main(int argc, char** argv) {
    try {
        std::string input_path, output_path, config_path;
        for (int i = 1; i + 1 < argc; i += 2) {
            const std::string flag = argv[i];
            if (flag == "--input") input_path = argv[i + 1];
            else if (flag == "--output") output_path = argv[i + 1];
            else if (flag == "--config") config_path = argv[i + 1];
            else throw std::runtime_error("unknown argument");
        }
        if (input_path.empty() || output_path.empty() || config_path.empty())
            throw std::runtime_error("missing arguments");
        const int window = read_window(config_path);
        // A window of at most 21 k-mers needs at most 20 flanking bases.
        if (window < 1 || window > 21) throw std::runtime_error("window must be in [1,21]");

        std::ifstream input(input_path);
        std::ofstream output(output_path);
        if (!input || !output) throw std::runtime_error("cannot open input/output");
        std::string sequence;
        while (std::getline(input, sequence)) {
            if (sequence.empty()) throw std::runtime_error("empty input sequence");
            const auto selected = select_minimizers(sequence, window);
            for (std::size_t i = 0; i < selected.size(); ++i) {
                if (i) output << ' ';
                output << selected[i];
            }
            output << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
