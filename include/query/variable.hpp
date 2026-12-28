#ifndef VARIABLE_HPP
#define VARIABLE_HPP

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "index/index_retriever.hpp"

using Term = SPARQLParser::Term;

using Position = Term::Position;

struct Variable {
    std::string variable;

    Position position;

    uint triple_constant_id;

    Position triple_constant_pos;

    std::span<uint> pre_retrieve;

    int total_set_size;

    Variable* connection;

    bool is_none;

    bool is_single;

    int var_id;

    // Only the general multi-binding path needs an index-list cache.
    void PrepareCache();
    void SetDomain(std::unique_ptr<std::vector<uint>> values);

    Variable();

    Variable(std::string variable, Position position, std::vector<uint>* pre_retrieve);

    Variable(std::string variable,
             Position position,
             uint triple_constant_id,
             Position triple_constant_pos,
             std::shared_ptr<IndexRetriever> index);

    std::vector<uint>* Retrieve(uint key);
    void RetrieveUncached(uint key, std::vector<uint>& result);

    std::span<uint> PreRetrieve();

   private:
    using CachedList = std::unique_ptr<std::vector<uint>>;
    using Cache = phmap::parallel_flat_hash_map<uint, CachedList, phmap::Hash<uint>, std::equal_to<uint>,
                                               std::allocator<std::pair<const uint, CachedList>>, 6, std::mutex>;
    std::unique_ptr<Cache> cache_;
    std::shared_ptr<IndexRetriever> index_;
    std::unique_ptr<std::vector<uint>> owned_pre_retrieve_;
};

#endif