#pragma once

#include <parallel_hashmap/phmap.h>
#include <string>
#include <vector>

class DictionaryBuilder {
    std::string dict_path_;
    std::string file_path_;

   public:
    using Triples = phmap::flat_hash_map<uint, std::vector<std::pair<uint, uint>>>;

    DictionaryBuilder(const std::string& dict_path, const std::string& file_path)
        : dict_path_(dict_path), file_path_(file_path) {}

    // Assign temporary IDs during the scan, then remap PSO to the three final ID ranges.
    void Build(Triples& pso);
};
