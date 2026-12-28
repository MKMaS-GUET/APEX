#ifndef INDEX_BUILDER_HPP
#define INDEX_BUILDER_HPP

#include <parallel_hashmap/btree.h>
#include <parallel_hashmap/phmap.h>

#include <filesystem>
#include <future>
#include <iostream>
#include <mutex>
#include <queue>
#include <string>
#include <vector>

#include "dictionary/dictionary.hpp"
#include "index/daas.hpp"
#include "index/new_predicate_index.hpp"
#include "index/predicate_index.hpp"

namespace fs = std::filesystem;

/**
 * @class IndexBuilder
 * @brief A class for building RDF data indexes and dictionaries.
 *
 * The IndexBuilder class provides methods to build characteristic sets, entity sets,
 * and manage RDF data indexing. It supports multiple permutations (e.g., SPO, OPS)
 * and includes options for compressing predicate indexes and converting them to DAA.
 */

class IndexBuilder {
    /**
     * @enum Permutation
     * @brief Enum representing the supported RDF triple permutations.
     *
     * The permutations define the order of RDF triple components:
     * - kSPO: Subject-Predicate-Object
     * - kOPS: Object-Predicate-Subject
     */
    enum class Permutation { kSPO, kOPS };

    // Path to the RDF data file.
    std::string data_file_;
    // Path to the database index file.
    std::string db_index_path_;
    // Path to the database dictionary file.
    std::string db_dictionary_path_;
    // Path to the Subject-Predicate-Object (SPO) index file.
    std::string spo_index_path_;
    // Path to the Object-Predicate-Subject (OPS) index file.
    std::string ops_index_path_;
    // Name of the database.
    std::string db_name_;

    // Dictionary
    Dictionary dict_;

    // p_id -> (s_id, o_id).
    std::shared_ptr<hash_map<uint, std::vector<std::pair<uint, uint>>>> pso_;

    void BuildCharacteristicSet(DAAs::Rows& rows, std::vector<uint>& ids, Permutation permutation);
    DAAs::Rows BuildEntitySets(PredicateIndex& predicate_index, Permutation permutation);

   public:
    /**
     * @brief Constructs an IndexBuilder object.
     * @param db_name The name of the database.
     * @param data_file The path to the RDF data file.
     */
    IndexBuilder(std::string db_name, std::string data_file, std::string archive_dir = "./DB_DATA_ARCHIVE");

    /**
     * @brief Builds the RDF indexes and dictionaries.
     * @return True if the build process is successful, false otherwise.
     */
    bool Build();
};

#endif