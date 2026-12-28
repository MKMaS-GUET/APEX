#include <parallel_hashmap/phmap.h>
#include <queue>

#include "query/query_executor.hpp"

QueryExecutor::QueryExecutor(std::shared_ptr<IndexRetriever> index, SPARQLParser parser, uint max_threads)
    : max_threads_(max_threads), index_(index), parser_(parser) {
    zero_result_ = false;
    gen_plan_cost_ = 0;

    phmap::flat_hash_map<std::string, std::vector<std::string>> adjacency_list_ud;

    auto add_edge = [&](const std::string& var1, const std::string& var2) {
        if (var1 == var2) {
            adjacency_list_ud.try_emplace(var1);
            return;
        }
        adjacency_list_ud[var1].emplace_back(var2);
        adjacency_list_ud[var2].emplace_back(var1);
    };

    for (const auto& triple_pattern : parser.TriplePatterns()) {
        const auto& s = triple_pattern.subject;
        const auto& p = triple_pattern.predicate;
        const auto& o = triple_pattern.object;

        if (triple_pattern.variable_cnt == 1) {
            if (s.IsVariable())
                adjacency_list_ud.try_emplace(s.value);
            if (p.IsVariable())
                adjacency_list_ud.try_emplace(p.value);
            if (o.IsVariable())
                adjacency_list_ud.try_emplace(o.value);
        } else if (triple_pattern.variable_cnt == 2) {
            if (s.IsVariable() && p.IsVariable() && !o.IsVariable())
                add_edge(s.value, p.value);
            else if (s.IsVariable() && !p.IsVariable() && o.IsVariable())
                add_edge(s.value, o.value);
            else if (!s.IsVariable() && p.IsVariable() && o.IsVariable())
                add_edge(p.value, o.value);
        }
    }

    is_cycle_ = IsCycleGraph(adjacency_list_ud);
    phmap::flat_hash_map<std::string, int> component;
    int component_id = 0;

    // 使用BFS找到所有连通分量
    for (const auto& node : adjacency_list_ud) {
        if (component.contains(node.first))
            continue;

        std::queue<std::string> q;
        q.push(node.first);
        component[node.first] = component_id;

        while (!q.empty()) {
            std::string current = q.front();
            q.pop();

            for (const auto& neighbor : adjacency_list_ud[current]) {
                if (!component.contains(neighbor)) {
                    component[neighbor] = component_id;
                    q.push(neighbor);
                }
            }
        }

        component_id++;
    }

    // 将三元组模式分组到对应的连通图中
    phmap::flat_hash_map<int, std::vector<SPARQLParser::TriplePattern>> component_to_triples;

    for (const auto& triple_pattern : parser.TriplePatterns()) {
        const auto& s = triple_pattern.subject;
        const auto& p = triple_pattern.predicate;
        const auto& o = triple_pattern.object;

        // BFS already put both endpoints of each binary pattern in the
        // same component. A single lookup suffices, including for self-loops.
        if (triple_pattern.variable_cnt == 0 || triple_pattern.variable_cnt > 2)
            throw std::invalid_argument("APEX requires a unary or binary triple pattern");
        const auto& key = s.IsVariable() ? s : (p.IsVariable() ? p : o);
        component_to_triples[component.at(key.value)].push_back(triple_pattern);
    }

    // 将组件中的三元组添加到最终结果
    for (auto& [comp_id, triples] : component_to_triples) {
        sub_queries_.push_back(std::move(triples));
    }

    // 按照子查询的大小从小到大排序
    std::sort(sub_queries_.begin(), sub_queries_.end(),
              [](const auto& a, const auto& b) { return a.size() < b.size(); });
}

bool QueryExecutor::IsCycleGraph(const phmap::flat_hash_map<std::string, std::vector<std::string>>& adj_list) {
    if (adj_list.size() < 3)
        return false;  // 环至少需要3个节点

    // 检查每个节点的度数是否都为2
    for (const auto& [node, neighbors] : adj_list) {
        if (neighbors.size() != 2)
            return false;
    }

    // 检查是否为连通图（从任意节点开始DFS能访问所有节点）
    phmap::flat_hash_set<std::string> visited;
    std::function<void(const std::string&)> dfs = [&](const std::string& node) {
        visited.insert(node);
        for (const auto& neighbor : adj_list.at(node)) {
            if (!visited.contains(neighbor))
                dfs(neighbor);
        }
    };

    dfs(adj_list.begin()->first);
    return visited.size() == adj_list.size();
}

QueryExecutor::~QueryExecutor() {
    for (auto& executor : executors_)
        delete executor;
}

void QueryExecutor::Query(RedundancyMode mode, TraversalStats* stats) {
    uint64_t total_limit = parser_.project_modifier().modifier_type == SPARQLParser::ProjectModifier::Distinct
                               && parser_.Limit() ? UINT64_MAX : parser_.Limit();
    // std::ofstream var_order("var_order", std::ios::app);
    for (auto& sub_query : sub_queries_) {
        auto executor = new SubQueryExecutor(index_, sub_query, is_cycle_, total_limit, false, max_threads_);
        executors_.push_back(executor);

        executor->Query(mode, stats);

        // for (auto v : executor->variable_order())
        //     var_order << v << " ";

        uint64_t count = executor->ResultSize();
        if (count == 0) {
            zero_result_ = true;
            break;
        }
        if (total_limit != UINT64_MAX) {
            total_limit = total_limit / count + (total_limit % count != 0);
            if (total_limit < 1)
                total_limit = 1;
        }
    }
    // var_order << std::endl;
    // var_order.close();
}

void QueryExecutor::Train(UDSService& service) {
    uint64_t limit = parser_.project_modifier().modifier_type == SPARQLParser::ProjectModifier::Distinct
                         && parser_.Limit() ? UINT64_MAX : parser_.Limit();

    for (auto& sub_query : sub_queries_) {
        SubQueryExecutor base_executor = SubQueryExecutor(index_, sub_query, is_cycle_, limit, false, max_threads_);
        SubQueryExecutor leaner_executor = SubQueryExecutor(index_, sub_query, is_cycle_, limit, true, max_threads_);
        if (base_executor.query_end() || leaner_executor.query_end()) {
            zero_result_ = true;
            continue;
        }

        std::chrono::duration<double, std::milli> time;
        double base_exec_time = 0;
        double leaner_exec_time = 0;
        while (!base_executor.ordering_complete() && !leaner_executor.ordering_complete()) {
            if (base_executor.UpdateFirstVariableRange())
                break;
            if (leaner_executor.UpdateFirstVariableRange())
                break;

            service.sendMessage("start");
            while (!base_executor.query_end() && !leaner_executor.query_end()) {
                auto start = std::chrono::high_resolution_clock::now();
                std::string base_next_variable = base_executor.NextVarieble();
                int64_t base_result_len = base_executor.ProcessNextVariable(base_next_variable);
                time = std::chrono::high_resolution_clock::now() - start;
                base_exec_time = time.count();

                service.sendMessage(leaner_executor.query_graph());

                std::string next_variable = service.receiveMessage();

                start = std::chrono::high_resolution_clock::now();
                next_variable = leaner_executor.ResolveNextVariable(next_variable);
                int64_t leaner_result_len = leaner_executor.ProcessNextVariable(next_variable);
                time = std::chrono::high_resolution_clock::now() - start;
                leaner_exec_time = time.count();

                std::ostringstream reward_stream;
                reward_stream << "[" << (base_result_len - leaner_result_len) << ","
                              << (base_exec_time - leaner_exec_time) << "]";
                service.sendMessage(reward_stream.str());
            }
            base_executor.Reset();
            leaner_executor.Reset();
            service.sendMessage("end");
        }
    }
}

void QueryExecutor::Test(UDSService& service) {
    uint64_t total_limit = parser_.project_modifier().modifier_type == SPARQLParser::ProjectModifier::Distinct
                               && parser_.Limit() ? UINT64_MAX : parser_.Limit();
    for (auto& sub_query : sub_queries_) {
        auto executor = new SubQueryExecutor(index_, sub_query, is_cycle_, total_limit, true, max_threads_);
        executors_.push_back(executor);
        if (executor->query_end()) {
            zero_result_ = true;
            break;
        }

        std::chrono::duration<double, std::milli> time;
        while (!executor->ordering_complete()) {
            if (executor->UpdateFirstVariableRange())
                break;
            service.sendMessage("start");
            while (!executor->query_end()) {
                auto start = std::chrono::high_resolution_clock::now();
                service.sendMessage(executor->query_graph());
                std::string next_variable = service.receiveMessage();
                time = std::chrono::high_resolution_clock::now() - start;
                gen_plan_cost_ += time.count();

                next_variable = executor->ResolveNextVariable(next_variable);
                executor->ProcessNextVariable(next_variable);
            }
            executor->Reset();
            service.sendMessage("end");
        }
        executor->PostProcess();

        uint64_t count = executor->ResultSize();
        if (count == 0) {
            zero_result_ = true;
            return;
        }
        if (total_limit != UINT64_MAX) {
            total_limit = total_limit / count + (total_limit % count != 0);
            if (total_limit < 1)
                total_limit = 1;
        }
    }
}

uint64_t QueryExecutor::PrintResult(bool print) {
    if (zero_result_ || executors_.empty())
        return 0;
    const bool distinct = parser_.project_modifier().modifier_type == SPARQLParser::ProjectModifier::Distinct;
    if (!print && !distinct) {
        // All component bindings are materialized. Counting the Cartesian
        // product needs no second pass copying the rows.
        uint64_t count = 1;
        const uint64_t limit = parser_.Limit();
        for (auto* executor : executors_) {
            const auto n = executor->ResultSize();
            if (!n)
                return 0;
            count = count > limit / n ? limit : count * n;
        }
        return count;
    }
    if (print) {
        for (const auto& var : parser_.ProjectVariables())
            std::cout << var << " ";
        std::cout << '\n';
    }
    return StreamResultRows([](const auto& row) {
        for (const auto& value : row)
            std::cout << value << " ";
        std::cout << '\n';
    }, print ? UINT64_MAX : 0).row_count;
}

QueryExecutor::ResultStreamStats QueryExecutor::StreamResultRows(
    const std::function<void(const std::vector<std::string>&)>& on_row,
    uint64_t max_rows) {
    ResultStreamStats stats;
    if (zero_result_ || executors_.empty())
        return stats;

    phmap::flat_hash_map<std::string, std::pair<uint, Position>> var_to_priority_position;
    uint col_offset = 0;
    std::vector<uint> col_offsets;
    for (auto& executor : executors_) {
        auto vars = executor->variable_order();
        auto var_group_data = executor->MappingVariable(vars);
        for (uint v_id = 0; v_id < vars.size(); ++v_id) {
            auto [it, _] = var_to_priority_position.emplace(vars[v_id], var_group_data[v_id]);
            it->second.first += col_offset;
        }
        col_offsets.push_back(col_offset);
        col_offset += vars.size();
    }

    const auto& var_print_order = parser_.ProjectVariables();
    std::vector<std::pair<uint, Position>> var_priority_position;
    var_priority_position.reserve(var_print_order.size());
    for (const auto& var : var_print_order)
        var_priority_position.push_back(var_to_priority_position[var]);

    std::vector<ResultGenerator::iterator> iters, begins, ends;
    for (auto& executor : executors_) {
        if (!executor->ResultSize())
            return stats;
        auto [begin, end] = executor->ResultsIter();
        iters.push_back(begin);
        begins.push_back(begin);
        ends.push_back(end);
    }

    const uint num_executors = executors_.size();
    std::vector<uint> result_row(col_offset);

    uint64_t limit = parser_.Limit();
    const bool distinct =
        parser_.project_modifier().modifier_type == SPARQLParser::ProjectModifier::Distinct;
    std::set<std::vector<uint64_t>> unique_rows;
    std::vector<uint64_t> dedup_key;
    if (distinct)
        dedup_key.resize(var_priority_position.size());
    std::vector<std::string> row;
    row.resize(var_priority_position.size());

    while (true) {
        for (uint i = 0; i < num_executors; ++i) {
            const auto current_row = *(iters[i]);
            std::copy(current_row.begin(), current_row.end(), result_row.begin() + col_offsets[i]);
        }

        bool should_emit = true;
        if (distinct) {
            for (size_t i = 0; i < var_priority_position.size(); ++i) {
                const auto& [index, pos] = var_priority_position[i];
                dedup_key[i] = (static_cast<uint64_t>(pos) << 32) | static_cast<uint64_t>(result_row[index]);
            }
            should_emit = unique_rows.insert(dedup_key).second;
        }

        if (should_emit) {
            ++stats.row_count;

            if (stats.returned_row_count < max_rows) {
                for (size_t i = 0; i < var_priority_position.size(); ++i) {
                    const auto& [index, pos] = var_priority_position[i];
                    const char* text = index_->ID2String(result_row[index], pos);
                    // Predicate strings are dictionary-owned, entity strings are allocated.
                    std::unique_ptr<const char[]> owned(pos == Position::kPredicate ? nullptr : text);
                    row[i] = text;
                }

                if (on_row)
                    on_row(row);

                for (const auto& cell : row) {
                    stats.total_chars += cell.size();
                    if (!cell.empty())
                        ++stats.non_empty_cells;
                }
                ++stats.returned_row_count;
            } else {
                stats.truncated = true;
            }
        }

        if (stats.row_count >= limit)
            break;

        int idx = num_executors - 1;
        while (idx >= 0 && ++iters[idx] == ends[idx]) {
            iters[idx] = begins[idx];
            if (--idx < 0)
                goto stream_done;
        }
    }

stream_done:
    return stats;
}

std::vector<std::vector<std::string>> QueryExecutor::ResultRows() {
    std::vector<std::vector<std::string>> rows;
    StreamResultRows([&rows](const std::vector<std::string>& row) { rows.push_back(row); });
    if (parser_.project_modifier().modifier_type == SPARQLParser::ProjectModifier::Distinct) {
        std::set<std::vector<std::string>> unique_rows(rows.begin(), rows.end());
        rows.assign(unique_rows.begin(), unique_rows.end());
    }
    return rows;
}

double QueryExecutor::preprocess_cost() {
    double time = 0;
    for (auto e : executors_)
        time += e->preprocess_cost();
    return time;
}

double QueryExecutor::execute_cost() {
    double time = 0;
    for (auto e : executors_)
        time += e->execute_cost();
    return time;
}

double QueryExecutor::build_group_cost() {
    double time = 0;
    for (auto e : executors_)
        time += e->build_group_cost();
    return time;
}

double QueryExecutor::gen_result_cost() {
    if (zero_result_)
        return 0;
    double time = 0;
    for (auto e : executors_)
        time += e->gen_result_cost();
    return time;
}

double QueryExecutor::gen_plan_cost() {
    return gen_plan_cost_;
}
