#ifndef SUB_QUERY_EXECUTOR_HPP
#define SUB_QUERY_EXECUTOR_HPP

#include <chrono>
#include <list>
#include <span>
#include <string>
#include <vector>

#include "index/index_retriever.hpp"
#include "result_generator.hpp"
#include "variable_group.hpp"

using Position = SPARQLParser::Term::Position;

// VI-C ablation modes. The normal executor enables both optimizations.
enum class RedundancyMode { FullTraversal, DependencySource, SourceAndBloom };

struct TraversalStats {
    uint64_t bindings = 0;
    uint64_t candidate_values = 0;
    uint64_t filters = 0;
    std::atomic<uint64_t> rejected{0};
};

class SubQueryExecutor {
    RedundancyMode mode_ = RedundancyMode::SourceAndBloom;
    TraversalStats* stats_ = nullptr;

   private:
    uint max_threads_ = 32;
    bool is_cycle_ = false;
    bool bounded_edge_ = false;
    bool zero_result_ = false;
    uint variable_id_ = 0;

    std::shared_ptr<IndexRetriever> index_;
    PreProcessor pre_processor_;

    std::vector<std::pair<std::string, std::vector<Variable*>>> plan_;
    std::vector<std::string> variable_order_;
    phmap::flat_hash_set<std::string> remaining_variables_;

    std::vector<ResultMap> result_map_;
    std::vector<std::vector<std::pair<uint, uint>>> result_relation_;
    ResultGenerator* result_generator_ = nullptr;

    uint64_t result_limit_ = UINT64_MAX;
    size_t batch_size_ = 0;
    std::pair<size_t, size_t> first_variable_range_{0, 0};
    size_t first_variable_result_len_ = SIZE_MAX;

    bool ordering_complete_ = false;
    bool use_order_generator_ = false;

    std::chrono::duration<double, std::milli> execute_cost_{0};
    std::chrono::duration<double, std::milli> build_group_cost_{0};

    long CPG_value_size = 0;
    long CPG_total_size = 0;

    void UpdateStatus(std::string variable, uint64_t result_len);

    uint64_t FirstVariableJoin(const std::vector<Variable*>& vars, ResultMap& result);
    uint64_t ParallelJoin(const std::vector<Variable*>& vars,
                          const std::vector<VariableGroup*>& groups, ResultMap& result);

    std::vector<VariableGroup::Group> GetVariableGroup();

    std::vector<VariableGroup*> GetResultRelationAndVariableGroup(std::vector<Variable*>& vars);

   public:
    SubQueryExecutor() = default;

    SubQueryExecutor(std::shared_ptr<IndexRetriever> index,
                     const std::vector<SPARQLParser::TriplePattern>& triple_partterns,
                     bool is_cycle,
                     uint64_t limit,
                     bool use_order_generator,
                     uint max_threads);

    ~SubQueryExecutor();

    std::string NextVarieble();

    std::string ResolveNextVariable(const std::string& requested);

    uint64_t ProcessNextVariable(std::string variable);

    void PostProcess();

    void Reset();

    void Query(RedundancyMode mode = RedundancyMode::SourceAndBloom, TraversalStats* stats = nullptr);

    std::pair<ResultGenerator::iterator, ResultGenerator::iterator> ResultsIter();

    bool UpdateFirstVariableRange();

    uint64_t ResultSize();

    double preprocess_cost();

    double execute_cost();

    double build_group_cost();

    double gen_result_cost();

    std::string query_graph();

    std::vector<std::string> variable_order();

    std::vector<std::pair<uint, Position>> MappingVariable(const std::vector<std::string>& variables);

    std::vector<ResultMap>& result_map();

    std::vector<std::vector<std::pair<uint, uint>>>& result_relation();

    bool query_end();

    bool ordering_complete();

    void CPGSize();
};

#endif  // QUERY_EXECUTOR_HPP
