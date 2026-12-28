#include <atomic>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <unordered_map>

#include "query/sub_query_executor.hpp"
#include "utils/disjoint_set_union.hpp"
#include "utils/join_list.hpp"
#include "utils/leapfrog_join.hpp"
#include "utils/query_parallel.hpp"

SubQueryExecutor::SubQueryExecutor(std::shared_ptr<IndexRetriever> index,
                                   const std::vector<SPARQLParser::TriplePattern>& triple_partterns,
                                   bool is_cycle,
                                   uint64_t limit,
                                   bool use_order_generator,
                                   uint max_threads)
    : max_threads_(max_threads),
      is_cycle_(is_cycle),
      index_(index),
      pre_processor_(index, triple_partterns, use_order_generator, max_threads, limit) {
    zero_result_ = false;
    ordering_complete_ = false;
    use_order_generator_ = use_order_generator;
    variable_id_ = 0;
    first_variable_result_len_ = SIZE_MAX;
    result_generator_ = nullptr;
    remaining_variables_ = pre_processor_.variables();
    execute_cost_ = std::chrono::duration<double, std::milli>(0);
    build_group_cost_ = std::chrono::duration<double, std::milli>(0);
    first_variable_range_ = {0, 0};

    CPG_value_size = 0;
    CPG_total_size = 0;

    if (!limit || pre_processor_.zero_result()) {
        zero_result_ = true;
        return;
    }

    result_limit_ = limit;
    // A component consisting of (?s p ?o) has no further join or filter.
    // Every neighbor is a complete binding, in either dynamic variable order.
    bounded_edge_ = limit != UINT64_MAX && triple_partterns.size() == 1 &&
                    remaining_variables_.size() == 2 && !triple_partterns.front().predicate.IsVariable();

    result_map_ = std::vector<ResultMap>(pre_processor_.VariableCount());
    result_relation_ = std::vector<std::vector<std::pair<uint, uint>>>();
    for (uint i = 0; i < remaining_variables_.size(); i++)
        result_relation_.push_back(std::vector<std::pair<uint, uint>>());
}

std::string SubQueryExecutor::NextVarieble() {
    if (remaining_variables_.empty())
        return "";

    phmap::flat_hash_map<std::string, uint> degrees;
    std::vector<std::string> candidate_variable;

    for (const auto& v : remaining_variables_) {
        auto vars = pre_processor_.VarsOf(v);

        uint neighbor = 0;
        for (auto& var : *vars) {
            if (var.is_none)
                neighbor++;
        }

        if ((variable_order_.empty() && vars->size() > 1) || neighbor) {
            candidate_variable.push_back(v);
            degrees[v] = vars->size();
        }
    }

    if (candidate_variable.empty())
        candidate_variable = std::vector<std::string>(remaining_variables_.begin(), remaining_variables_.end());

    // dynamic greedy order
    std::sort(candidate_variable.begin(), candidate_variable.end(), [&](const std::string& a, const std::string& b) {
        if (degrees[a] != degrees[b])
            return degrees[a] < degrees[b];
        return pre_processor_.est_size(a) > pre_processor_.est_size(b);
    });

    return candidate_variable.back();
}

std::string SubQueryExecutor::ResolveNextVariable(const std::string& requested) {
    if (remaining_variables_.empty())
        return "";
    if (!requested.empty() && requested != "none" && requested != "None" &&
        remaining_variables_.contains(requested)) {
        if (variable_id_ == 0)
            return requested;
        auto* vars = pre_processor_.VarsOf(requested);
        if (vars) {
            for (const auto& var : *vars) {
                if (var.is_none)
                    return requested;
            }
        }
    }
    return NextVarieble();
}

uint64_t SubQueryExecutor::ParallelJoin(const std::vector<Variable*>& vars,
                                        const std::vector<VariableGroup*>& groups,
                                        ResultMap& result) {
    if (groups.empty())
        return 0;

    size_t largest = 0, width = 0;
    const VariableGroup* unary = nullptr;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (!groups[i]->size())
            return 0;
        if (groups[i]->size() > groups[largest]->size())
            largest = i;
        for (uint slot : groups[i]->key_offsets) {
            if (slot) {
                ++width;
                unary = groups[i];
            }
        }
    }
    if (!width)
        throw std::logic_error("CPG requires a connected variable prefix");

    // A constant group contains one placeholder. Prefer the actual
    // dependency on ties, so a singleton can use the uncached path too.
    if (width == 1 && !unary->Domain().empty()) {
        largest = std::find(groups.begin(), groups.end(), unary) - groups.begin();
    } else {
        for (auto* var : vars)
            if (var->is_none)
                var->PrepareCache();
    }

    const size_t rows = groups[largest]->size();
    const size_t workers = query_parallel::Workers(max_threads_, rows, 64);
    // A single source domain is distinct by construction. Full-prefix
    // traversal can repeat the same key and must use synchronized insertion.
    std::span<const uint> root, domain;
    if (width == 1) {
        if (unary->source == 0)
            root = unary->Domain();
        else
            domain = unary->Domain();
    }
    result.Prepare(width, workers, rows, root, first_variable_range_.first, domain);

    struct Totals {
        uint64_t values = 0;
        size_t entries = 0;
    };
    std::vector<Totals> totals(workers);
    const size_t chunk = workers == 1 ? rows :
        std::max<size_t>(4, query_parallel::DivideUp(rows, 32 * workers));
    std::atomic<size_t> next{0};
    query_parallel::Run(workers, [&](size_t tid) {
        Totals local;
        std::vector<uint> key(width), decoded, intersection;
        JoinList lists;
        std::vector<VariableGroup::iterator> it(groups.size()), ends(groups.size());
        auto insert = [&](std::span<const uint> values, size_t ordinal) {
            if (values.empty())
                return;
            // Every successful source binding supports its value, including
            // duplicate keys. Count each stored list only once for the selector.
            for (size_t i = 0; i < groups.size(); ++i)
                if (groups[i]->support)
                    groups[i]->support->Insert((*it[i])[groups[i]->source_column]);
            if (result.Insert(key, values, tid, ordinal)) {
                local.values += values.size();
                ++local.entries;
            }
        };

        // VI-B. Dynamically claim disjoint slices of the largest group.
        while (true) {
            const size_t begin = next.fetch_add(chunk, std::memory_order_relaxed);
            if (begin >= rows)
                break;
            const size_t end = std::min(rows, begin + chunk);
            for (size_t i = 0; i < groups.size(); ++i) {
                it[i] = groups[i]->begin();
                ends[i] = groups[i]->end();
            }
            const auto first = groups[largest]->begin() + begin;
            it[largest] = first;
            ends[largest] = groups[largest]->begin() + end;
            if (width == 1 && groups[largest] == unary && !unary->Domain().empty()) {
                auto* dependency = vars[unary->var_offsets.front()];
                if (bounded_edge_) {
                    // Each worker may stop only after it alone has supplied
                    // enough complete bindings. No shared counter or race.
                    for (auto& row = it[largest]; row != ends[largest]; ++row) {
                        key[0] = (*row)[0];
                        const auto remaining = result_limit_ - local.values;
                        const auto pid = dependency->triple_constant_id;
                        if (dependency->position == Position::kObject)
                            index_->GetBySP(key[0], pid, decoded, 1, remaining);
                        else
                            index_->GetByOP(key[0], pid, decoded, 1, remaining);
                        insert(decoded, row.ordinal());
                        if (local.values >= result_limit_)
                            break;
                    }
                    if (local.values >= result_limit_)
                        break;
                    continue;
                }
                for (auto& row = it[largest]; row != ends[largest]; ++row) {
                    key[0] = (*row)[0];
                    dependency->RetrieveUncached(key[0], decoded);
                    if (decoded.empty())
                        continue;
                    if (vars.size() == 1) {
                        insert(decoded, row.ordinal());
                        continue;
                    }
                    lists.Reset();
                    lists.AddList(decoded);
                    for (auto* var : vars)
                        if (var != dependency)
                            lists.AddList(var->pre_retrieve);
                    LeapfrogJoin(lists, intersection);
                    insert(intersection, row.ordinal());
                }
                continue;
            }
            while (true) {
                lists.Reset();
                size_t ordinal = 0;
                for (size_t i = 0; i < groups.size(); ++i) {
                    const auto& group = *groups[i];
                    auto row = *it[i];
                    for (size_t j = 0; j < group.var_offsets.size(); ++j) {
                        auto* var = vars[group.var_offsets[j]];
                        const auto slot = group.key_offsets[j];
                        if (slot) {
                            const uint bound = row[group.var_result_offset[j]];
                            key[slot - 1] = bound;
                            if (width == 1)
                                ordinal = it[i].ordinal();
                            lists.AddList(var->Retrieve(bound));
                        } else {
                            lists.AddList(var->pre_retrieve);
                        }
                    }
                }
                LeapfrogJoin(lists, intersection);
                insert(intersection, ordinal);
                size_t i = groups.size();
                while (i && ++it[i - 1] == ends[i - 1]) {
                    --i;
                    it[i] = i == largest ? first : groups[i]->begin();
                }
                if (!i)
                    break;
            }
        }
        totals[tid] = local;
    });
    Totals total;
    for (const auto& part : totals) {
        total.values += part.values;
        total.entries += part.entries;
    }
    result.Finalize(total.entries);
    return total.values;
}

uint64_t SubQueryExecutor::FirstVariableJoin(const std::vector<Variable*>& vars, ResultMap& result) {
    if (vars.size() == 1) {
        result.BorrowRoot(vars.front()->pre_retrieve);
        return result.Root().size();
    }
    std::vector<std::span<uint>> lists;
    lists.reserve(vars.size());
    for (auto* var : vars)
        lists.push_back(var->pre_retrieve);
    result.SetRoot(ParallelLeapfrogJoin(lists, max_threads_));
    return result.Root().size();
}

std::vector<VariableGroup::Group> SubQueryExecutor::GetVariableGroup() {
    std::vector<std::vector<uint>> var_dependencies;
    if (plan_.empty())
        return {};

    uint cur_id = variable_id_;
    auto cur_vars = plan_[variable_id_].second;

    var_dependencies.reserve(cur_vars.size());

    for (const auto& var : cur_vars) {
        std::vector<uint> dependencies;
        std::vector<char> visited(plan_.size(), 0);

        std::function<void(uint)> dfs = [&](uint cur_id) {
            if (visited[cur_id])
                return;
            visited[cur_id] = 1;
            dependencies.push_back(cur_id);

            for (const auto& upper_var : plan_[cur_id].second) {
                if (upper_var->connection) {
                    int next = upper_var->connection->var_id;
                    if (next != -1) {
                        uint next_id = static_cast<uint>(next);
                        if (next_id < cur_id)
                            dfs(next_id);
                    }
                }
            }
        };

        if (var->is_none) {
            uint parent_id = static_cast<uint>(var->connection->var_id);

            if (parent_id < cur_id)
                dfs(parent_id);
        }
        var_dependencies.push_back(std::move(dependencies));
    }

    const uint n = var_dependencies.size();
    if (n == 0)
        return {};

    DSU dsu(n);
    // 祖先层 id -> 首次出现该层的 var 下标
    std::unordered_map<uint, uint> layer_owner;
    layer_owner.reserve(n * 2);

    for (uint i = 0; i < n; ++i) {
        for (uint layer : var_dependencies[i]) {
            auto it = layer_owner.find(layer);
            if (it == layer_owner.end())
                layer_owner.emplace(layer, i);
            else
                dsu.Unite(i, it->second);
        }
    }

    // 根 -> 组
    std::unordered_map<int, std::vector<uint>> comp;
    comp.reserve(n);
    for (uint i = 0; i < n; ++i)
        comp[dsu.Find(i)].push_back(i);

    std::vector<VariableGroup::Group> result;
    result.reserve(comp.size());

    for (auto& [_, var_offsets] : comp) {
        VariableGroup::Group group;
        std::sort(var_offsets.begin(), var_offsets.end());
        group.var_offsets = var_offsets;
        for (uint offset : var_offsets)
            group.dependencies.push_back(var_dependencies[offset]);
        result.push_back(group);
    }

    return result;
}

std::vector<VariableGroup*> SubQueryExecutor::GetResultRelationAndVariableGroup(std::vector<Variable*>& vars) {
    std::vector<VariableGroup::Group> var_idx_group = GetVariableGroup();

    uint none_cnt = 0;
    std::vector<uint> key_offsets_map;
    for (auto var : vars) {
        if (var->is_none) {
            if (!ordering_complete_)
                result_relation_[var->connection->var_id].emplace_back(variable_id_, none_cnt);
            none_cnt++;
            key_offsets_map.push_back(none_cnt);
        } else {
            key_offsets_map.push_back(0);
        }
    }
    for (auto& group : var_idx_group) {
        std::vector<uint> key_offsets;
        for (uint v : group.var_offsets)
            key_offsets.push_back(key_offsets_map[v]);
        group.key_offsets = key_offsets;
    }

    auto begin = std::chrono::high_resolution_clock::now();
    std::vector<VariableGroup*> variable_groups;
    for (auto& group : var_idx_group) {
        bool full = mode_ == RedundancyMode::FullTraversal && variable_id_ > 1 &&
                    !group.dependencies.front().empty();
        if (full || group.var_offsets.size() > 1) {
            variable_groups.push_back(new VariableGroup(result_map_, first_variable_range_, result_relation_,
                                                         group, max_threads_, full ? variable_id_ : 0));
        } else if (group.dependencies.front().empty()) {
            variable_groups.push_back(new VariableGroup(group));
        } else {
            const uint parent = group.dependencies.front().front();
            if (parent == 0)
                variable_groups.push_back(new VariableGroup(result_map_[0], first_variable_range_, group, max_threads_));
            else
                variable_groups.push_back(new VariableGroup(result_map_[parent], group));
        }
        auto& bindings = *variable_groups.back();
        if (bindings.source < 0 || !bindings.size())
            continue;
        if (stats_)
            stats_->bindings += bindings.size();
        if (mode_ == RedundancyMode::SourceAndBloom && plan_[bindings.source].second.size() > 1) {
            bindings.support = std::make_unique<SourceFilter>(bindings.size(), stats_ ? &stats_->rejected : nullptr);
            if (stats_)
                ++stats_->filters;
        }
    }
    auto end = std::chrono::high_resolution_clock::now();
    build_group_cost_ += end - begin;

    return variable_groups;
}

void SubQueryExecutor::UpdateStatus(std::string variable, uint64_t result_len) {
    zero_result_ = result_len ? false : true;

    if (variable_id_ == 0) {
        first_variable_result_len_ = result_len;
        batch_size_ = first_variable_result_len_ > result_limit_ ? result_limit_ : first_variable_result_len_;
        if (remaining_variables_.size() != 1) {
            if (result_limit_ != UINT64_MAX) {
                batch_size_ /= 10;
                if (is_cycle_ && first_variable_result_len_ > 2000000)
                    batch_size_ = first_variable_result_len_ / 100;

                if (batch_size_ < 10) {
                    batch_size_ = first_variable_result_len_ / 5;
                    if (batch_size_ < 3)
                        batch_size_ = first_variable_result_len_;
                }
            } else {
                // if (first_variable_result_len_ > 1000000)
                //     batch_size_ /= 2;
            }
        }
        // Every root of an isolated binary predicate has at least one
        // neighbor. Never inflate a tiny component limit to a large batch.
        if (bounded_edge_)
            batch_size_ = std::min<uint64_t>(batch_size_, result_limit_);
        first_variable_range_ = {0, batch_size_};
    }

    if (variable_id_ == pre_processor_.VariableCount() - 1)
        ordering_complete_ = true;

    pre_processor_.UpdateQueryGraph(variable, result_len);

    variable_id_++;
    remaining_variables_.erase(variable);
}

uint64_t SubQueryExecutor::ProcessNextVariable(std::string variable) {
    auto begin = std::chrono::high_resolution_clock::now();

    std::vector<Variable*> next_vars;
    if (!ordering_complete_) {
        variable = ResolveNextVariable(variable);
        if (variable.empty()) {
            zero_result_ = true;
            return 0;
        }
        variable_order_.push_back(variable);

        for (auto& var : *pre_processor_.VarsOf(variable))
            next_vars.push_back(&var);
        plan_.push_back({variable, next_vars});
        for (auto& var : plan_.back().second)
            var->var_id = variable_id_;
        for (auto* var : next_vars) {
            if (var->connection && var->connection->var_id == -1)
                var->connection->is_none = true;
            if (!var->is_none)
                var->PreRetrieve();
        }
    } else {
        if (variable_id_ >= plan_.size()) {
            zero_result_ = true;
            return 0;
        }
        next_vars = plan_[variable_id_].second;
    }

    uint64_t result_len;
    if (variable_id_ == 0) {
        result_len = FirstVariableJoin(next_vars, result_map_[0]);
    } else {
        auto variable_groups = GetResultRelationAndVariableGroup(next_vars);
        result_len = ParallelJoin(next_vars, variable_groups, result_map_[variable_id_]);
        for (auto* group : variable_groups) {
            if (group->support)
                result_map_[group->source].Publish(std::move(group->support));
            delete group;
        }
    }
    if (stats_)
        stats_->candidate_values += result_len;
    UpdateStatus(variable, result_len);

    auto end = std::chrono::high_resolution_clock::now();
    execute_cost_ += end - begin;
    return result_len;
}

bool SubQueryExecutor::UpdateFirstVariableRange() {
    // Only the root survives batch changes. Its previous filter describes
    // the old slice and must not eliminate candidates from the next slice.
    if (!result_map_.empty())
        result_map_[0].Publish(nullptr);
    const size_t start = first_variable_range_.second;
    if (start >= first_variable_result_len_)
        return true;
    const size_t remaining = first_variable_result_len_ - start;
    if (result_generator_ && result_limit_ != UINT64_MAX) {
        const uint64_t emitted = result_generator_->ResultsSize();
        if (emitted >= result_limit_)
            return true;
        // Output rows and root positions are different units. Bound the
        // factor by remaining demand and guarantee strictly positive progress.
        const double factor = 0.8 + double(result_limit_ - emitted) / result_limit_;
        batch_size_ = std::max<size_t>(1, size_t(batch_size_ * factor));
    }
    first_variable_range_ = {start, start + std::min(remaining, batch_size_)};
    return false;
}

void SubQueryExecutor::Reset() {
    if (!ordering_complete_) {
        if (!result_map_.empty())
            result_map_[0].Publish(nullptr);
        for (size_t i = 1; i < result_map_.size(); ++i)
            result_map_[i].clear();
        if (plan_.empty()) {
            variable_id_ = 0;
            zero_result_ = false;
            return;
        }
        variable_id_ = 1;
        zero_result_ = false;

        if (variable_order_.size() > 1) {
            remaining_variables_.insert(variable_order_.begin() + 1, variable_order_.end());
            variable_order_.erase(variable_order_.begin() + 1, variable_order_.end());
        }
        for (uint v_id = 1; v_id < plan_.size(); v_id++) {
            for (auto& var : plan_[v_id].second) {
                var->var_id = -1;
                if (var->connection && var->connection->is_none == true)
                    var->connection->is_none = false;
            }
        }
        if (plan_.size() > 1)
            plan_.erase(plan_.begin() + 1, plan_.end());
        for (auto& rel : result_relation_)
            rel.clear();

        // A failed batch can leave the dynamic planner with stale estimates
        // and variables marked as visited. Only the root survives the reset.
        pre_processor_.ResetQueryGraph();
    }
}

void SubQueryExecutor::Query(RedundancyMode mode, TraversalStats* stats) {
    mode_ = mode;
    stats_ = stats;
    if (zero_result_)
        return;

    while (!ordering_complete()) {
        if (UpdateFirstVariableRange())
            break;

        while (!query_end()) {
            std::string next_variable = NextVarieble();

            ProcessNextVariable(next_variable);
        }
        Reset();
    }
    PostProcess();
}

void SubQueryExecutor::PostProcess() {
    if (!ordering_complete_ || result_map_.empty())
        return;
    result_generator_ = new ResultGenerator(result_relation_, result_limit_, max_threads_);
    if (result_generator_->Update(result_map_, first_variable_range_))
        return;
    while (true) {
        variable_id_ = 1;
        zero_result_ = false;
        if (UpdateFirstVariableRange())
            break;

        auto begin = std::chrono::high_resolution_clock::now();
        for (size_t i = 1; i < result_map_.size(); ++i)
            result_map_[i].clear();
        execute_cost_ += std::chrono::high_resolution_clock::now() - begin;

        for (uint id = 1; id < variable_order_.size(); id++) {
            ProcessNextVariable(variable_order_[id]);
            if (zero_result_)
                break;
        }
        if (variable_id_ == variable_order_.size())
            if (result_generator_->Update(result_map_, first_variable_range_))
                break;
    }
}

std::pair<ResultGenerator::iterator, ResultGenerator::iterator> SubQueryExecutor::ResultsIter() {
    return {result_generator_->begin(), result_generator_->end()};
}

uint64_t SubQueryExecutor::ResultSize() {
    if (result_generator_)
        return result_generator_->ResultsSize();
    return 0;
}

void SubQueryExecutor::CPGSize() {
    // Approximate memory usage for result_map_ keys and values.
    uint64_t value_mem_bytes = 0;
    uint64_t total_mem_bytes = 0;

    for (const auto& map : result_map_) {
        total_mem_bytes += map.StorageBytes();
        map.ForEachList([&](const auto& list) { value_mem_bytes += list.size() * sizeof(uint); });
    }

    CPG_value_size = std::max<long>(CPG_value_size, value_mem_bytes);
    CPG_total_size = std::max<long>(CPG_total_size, total_mem_bytes);

    std::cout << "[Query] result_map_ value memory: " << value_mem_bytes << " bytes ("
              << value_mem_bytes / 1024.0 / 1024.0 << " MB)" << std::endl;
    std::cout << "[Query] result_map_ total memory: " << total_mem_bytes << " bytes ("
              << total_mem_bytes / 1024.0 / 1024.0 << " MB)" << std::endl;
}

SubQueryExecutor::~SubQueryExecutor() {
    delete result_generator_;
}

double SubQueryExecutor::preprocess_cost() {
    return pre_processor_.process_cost();
}

double SubQueryExecutor::execute_cost() {
    return execute_cost_.count();
}

double SubQueryExecutor::build_group_cost() {
    return build_group_cost_.count();
}

double SubQueryExecutor::gen_result_cost() {
    if (!result_generator_)
        return 0;
    return result_generator_->gen_cost();
}

std::string SubQueryExecutor::query_graph() {
    return pre_processor_.query_graph();
}

std::vector<std::string> SubQueryExecutor::variable_order() {
    return variable_order_;
}

std::vector<std::pair<uint, Position>> SubQueryExecutor::MappingVariable(const std::vector<std::string>& variables) {
    return pre_processor_.MappingVariable(variables);
}

std::vector<ResultMap>& SubQueryExecutor::result_map() {
    return result_map_;
}

std::vector<std::vector<std::pair<uint, uint>>>& SubQueryExecutor::result_relation() {
    return result_relation_;
}

bool SubQueryExecutor::query_end() {
    return zero_result_ || ordering_complete_;
}

bool SubQueryExecutor::ordering_complete() {
    return ordering_complete_;
}
