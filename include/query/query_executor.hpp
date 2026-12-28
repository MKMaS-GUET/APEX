#ifndef QUERY_EXECUTOR_HPP
#define QUERY_EXECUTOR_HPP

#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include "parser/sparql_parser.hpp"
#include "sub_query_executor.hpp"
#include "utils/uds_service.hpp"

class QueryExecutor {
    uint max_threads_;
    bool is_cycle_;

    std::shared_ptr<IndexRetriever> index_;

    std::vector<std::vector<SPARQLParser::TriplePattern>> sub_queries_;

    SPARQLParser parser_;
    std::vector<SubQueryExecutor*> executors_;

    double gen_plan_cost_;

    bool zero_result_;

    bool IsCycleGraph(const phmap::flat_hash_map<std::string, std::vector<std::string>>& adj_list);

   public:
    struct ResultStreamStats {
        uint64_t row_count = 0;
        uint64_t returned_row_count = 0;
        uint64_t non_empty_cells = 0;
        uint64_t total_chars = 0;
        bool truncated = false;
    };

    QueryExecutor(std::shared_ptr<IndexRetriever> index, SPARQLParser parser, uint max_threads);

    ~QueryExecutor();

    void Query(RedundancyMode mode = RedundancyMode::SourceAndBloom, TraversalStats* stats = nullptr);

    // The benchmark validates full bindings before projection or Cartesian products.
    SubQueryExecutor* SingleComponent() const {
        return sub_queries_.size() == 1 && executors_.size() == 1 ? executors_.front() : nullptr;
    }

    void Train(UDSService& service);

    void Test(UDSService& service);

    uint64_t PrintResult(bool print);

    ResultStreamStats StreamResultRows(
        const std::function<void(const std::vector<std::string>&)>& on_row,
        uint64_t max_rows = std::numeric_limits<uint64_t>::max());

    std::vector<std::vector<std::string>> ResultRows();

    double preprocess_cost();

    double execute_cost();

    double build_group_cost();

    double gen_result_cost();

    double gen_plan_cost();
};

#endif
