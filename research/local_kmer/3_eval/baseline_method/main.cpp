#include "sha256.h"

#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Rank { std::array<std::uint8_t,32> digest; std::string word; };

static int read_s(const std::string& path) {
    std::ifstream in(path);
    std::string text((std::istreambuf_iterator<char>(in)), {});
    auto colon = text.find(':');
    if (!in || colon == std::string::npos) throw std::runtime_error("cannot parse config s");
    return std::stoi(text.substr(colon + 1));
}

static std::vector<int> select_syncmers(const std::string& sequence, int s) {
    constexpr int k = 21;
    std::vector<int> selected;
    if (sequence.size() < k) return selected;
    std::vector<Rank> ranks;
    ranks.reserve(sequence.size() - s + 1);
    for (std::size_t i=0; i+s<=sequence.size(); ++i) {
        std::string word = sequence.substr(i, s);
        ranks.push_back({sha256(word), std::move(word)});
    }
    const int last = k - s;
    for (std::size_t start=0; start+k<=sequence.size(); ++start) {
        int minimum = 0;
        for (int offset=1; offset<=last; ++offset) {
            const Rank& candidate = ranks[start+offset];
            const Rank& current = ranks[start+minimum];
            if (candidate.digest < current.digest ||
                (candidate.digest == current.digest && candidate.word < current.word)) minimum = offset;
            // Exact equal ranks do not replace the earlier occurrence.
        }
        if (minimum == 0 || minimum == last) selected.push_back(static_cast<int>(start));
    }
    return selected;
}

int main(int argc, char** argv) {
    try {
        std::string input, output, config;
        for (int i=1; i+1<argc; i+=2) {
            std::string flag=argv[i];
            if(flag=="--input") input=argv[i+1]; else if(flag=="--output") output=argv[i+1];
            else if(flag=="--config") config=argv[i+1]; else throw std::runtime_error("unknown argument");
        }
        if(input.empty() || output.empty() || config.empty()) throw std::runtime_error("missing arguments");
        int s=read_s(config);
        if(s<7 || s>19 || s%2==0) throw std::runtime_error("invalid s");
        std::ifstream in(input); std::ofstream out(output);
        if(!in || !out) throw std::runtime_error("cannot open input/output");
        std::string sequence;
        while(std::getline(in, sequence)) {
            if(sequence.empty()) throw std::runtime_error("empty input sequence");
            auto selected=select_syncmers(sequence,s);
            for(std::size_t i=0;i<selected.size();++i) { if(i) out << ' '; out << selected[i]; }
            out << '\n';
        }
    } catch(const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
