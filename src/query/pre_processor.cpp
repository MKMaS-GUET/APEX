#include "query/pre_processor.hpp"

using TripplePattern = std::vector<std::array<SPARQLParser::Term, 3>>;

PreProcessor::PreProcessor(std::shared_ptr<IndexRetriever> index,
                           const std::vector<SPARQLParser::TriplePattern>& triple_partterns,
                           bool use_order_generator, uint max_threads, uint64_t component_limit) {
    auto begin = std::chrono::high_resolution_clock::now();

    zero_result_ = component_limit == 0;
    if (zero_result_)
        return;
    // Only a standalone unary pattern has no remaining join to eliminate
    // early candidates. DISTINCT callers supply an unlimited component bound.
    const size_t prefix = triple_partterns.size() == 1
        ? std::min<uint64_t>(component_limit, SIZE_MAX) : SIZE_MAX;

    // Dynamic greedy selection also reads the query graph.
    use_order_generator_ = true;

    TripplePattern one_variable_tp;
    TripplePattern two_variable_tp;

    for (const auto& triple_parttern : triple_partterns) {
        auto& s = triple_parttern.subject;
        auto& p = triple_parttern.predicate;
        auto& o = triple_parttern.object;

        if (!p.IsVariable() && index->Term2ID(p) == 0) {
            zero_result_ = true;
            return;
        }

        if (triple_parttern.variable_cnt == 1)
            one_variable_tp.push_back({{s, p, o}});
        if (triple_parttern.variable_cnt == 2)
            two_variable_tp.push_back({s, p, o});
        if (triple_parttern.variable_cnt == 3 || triple_parttern.variable_cnt == 0)
            throw std::invalid_argument("APEX requires a unary or binary triple pattern");
    }

    for (const auto& tp : one_variable_tp) {
        auto& [s, p, o] = tp;
        std::vector<uint>* set = nullptr;
        if (s.IsVariable()) {
            uint oid = index->Term2ID(o);
            uint pid = index->Term2ID(p);
            set = index->GetByOP(oid, pid, max_threads, prefix);
            if (set != nullptr) {
                if (use_order_generator_)
                    query_graph_.AddVertex({s.value, set->size()});

                variables_.insert(s.value);
                str2var_[s.value].emplace_back(s.value, s.position, set);
            }
        }
        if (p.IsVariable()) {
            uint sid = index->Term2ID(s);
            uint oid = index->Term2ID(o);
            set = index->GetBySO(sid, oid);

            if (set != nullptr) {
                if (use_order_generator_)
                    query_graph_.AddVertex({p.value, set->size()});

                variables_.insert(p.value);
                str2var_[p.value].emplace_back(p.value, p.position, set);
            }
        }
        if (o.IsVariable()) {
            uint sid = index->Term2ID(s);
            uint pid = index->Term2ID(p);
            set = index->GetBySP(sid, pid, max_threads, prefix);

            if (set != nullptr) {
                if (use_order_generator_)
                    query_graph_.AddVertex({o.value, set->size()});

                variables_.insert(o.value);
                str2var_[o.value].emplace_back(o.value, o.position, set);
            }
        }
        if (set == nullptr || set->size() == 0) {
            zero_result_ = true;
            return;
        }
    }

    for (const auto& tp : two_variable_tp) {
        auto& [s, p, o] = tp;

        if (s.IsVariable() && p.IsVariable()) {
            uint oid = index->Term2ID(o);
            std::unique_ptr<std::vector<uint>> domain(index->GetByO(oid));
            if (!domain || domain->empty()) {
                zero_result_ = true;
                return;
            }
            if (use_order_generator_)
                query_graph_.AddEdge({s.value, domain->size()}, {p.value, index->GetOPreSet(oid).size()},
                                     {0, Position::kObject});

            variables_.insert(s.value);
            variables_.insert(p.value);
            Variable& s_var = str2var_[s.value].emplace_back(s.value, s.position, oid, o.position, index);
            Variable& p_var = str2var_[p.value].emplace_back(p.value, p.position, oid, o.position, index);
            s_var.SetDomain(std::move(domain));
            s_var.connection = &p_var;
            p_var.connection = &s_var;
        }
        if (s.IsVariable() && o.IsVariable()) {
            uint pid = index->Term2ID(p);
            if (s.value == o.value) {
                // The diagonal of R_p is a unary constraint. An ID occurring
                // on both sides of p need not have an edge to itself.
                auto diagonal = std::make_unique<std::vector<uint>>(index->GetSelfLoops(pid, max_threads));
                if (diagonal->empty()) {
                    zero_result_ = true;
                    return;
                }
                query_graph_.AddVertex({s.value, diagonal->size()});
                variables_.insert(s.value);
                str2var_[s.value].emplace_back(s.value, s.position, diagonal.release());
                continue;
            }

            if (use_order_generator_)
                query_graph_.AddEdge({s.value, index->GetSSetSize(pid)}, {o.value, index->GetOSetSize(pid)},
                                     {pid, Position::kPredicate});

            variables_.insert(s.value);
            variables_.insert(o.value);
            Variable& s_var = str2var_[s.value].emplace_back(s.value, s.position, pid, p.position, index);
            Variable& o_var = str2var_[o.value].emplace_back(o.value, o.position, pid, p.position, index);
            s_var.connection = &o_var;
            o_var.connection = &s_var;
        }
        if (p.IsVariable() && o.IsVariable()) {
            uint sid = index->Term2ID(s);
            std::unique_ptr<std::vector<uint>> domain(index->GetByS(sid));
            if (!domain || domain->empty()) {
                zero_result_ = true;
                return;
            }
            if (use_order_generator_)
                query_graph_.AddEdge({p.value, index->GetSPreSet(sid).size()}, {o.value, domain->size()},
                                     {0, Position::kSubject});

            variables_.insert(p.value);
            variables_.insert(o.value);
            Variable& p_var = str2var_[p.value].emplace_back(p.value, p.position, sid, s.position, index);
            Variable& o_var = str2var_[o.value].emplace_back(o.value, o.position, sid, s.position, index);
            o_var.SetDomain(std::move(domain));
            p_var.connection = &o_var;
            o_var.connection = &p_var;
        }
    }
    if (use_order_generator_)
        query_graph_.Init();

    auto end = std::chrono::high_resolution_clock::now();
    process_cost_ = end - begin;
}

std::vector<std::pair<uint, Position>> PreProcessor::MappingVariable(const std::vector<std::string>& variables) {
    std::vector<std::pair<uint, Position>> ret;
    ret.reserve(variables.size());

    for (const auto& var : variables) {
        const auto& vars = str2var_[var];
        if (vars.empty())
            continue;
        uint var_id = vars.front().var_id;

        if (vars.size() == 1) {
            ret.emplace_back(var_id, vars.front().position);
            continue;
        }

        // Count positions
        int pos_count[3] = {0, 0, 0};  // subject, predicate, object
        for (const auto& var : vars) {
            switch (var.position) {
                case Position::kSubject:
                    pos_count[0]++;
                    break;
                case Position::kPredicate:
                    pos_count[1]++;
                    break;
                case Position::kObject:
                    pos_count[2]++;
                    break;
                default:
                    break;
            }
        }

        if (pos_count[1] > 0) {
            ret.emplace_back(var_id, Position::kPredicate);
        } else if (pos_count[0] > 0) {
            ret.emplace_back(var_id, Position::kSubject);
        } else if (pos_count[2] > 0) {
            ret.emplace_back(var_id, Position::kObject);
        }
    }
    return ret;
}

void PreProcessor::ResetQueryGraph() {
    query_graph_.Reset();
}

std::list<Variable>* PreProcessor::VarsOf(std::string variable) {
    return &str2var_[variable];
}

phmap::flat_hash_set<std::string> PreProcessor::variables() {
    return variables_;
}

uint PreProcessor::VariableCount() {
    return variables_.size();
}

void PreProcessor::UpdateQueryGraph(std::string variable, uint64_t cur_est_size) {
    query_graph_.UpdateQueryGraph(variable, cur_est_size);
}

std::string PreProcessor::query_graph() {
    return query_graph_.ToString();
}

uint64_t PreProcessor::est_size(std::string var) {
    return query_graph_.est_size(var);
}

bool PreProcessor::use_order_generator() {
    return use_order_generator_;
}

double PreProcessor::process_cost() {
    return process_cost_.count();
}

bool PreProcessor::zero_result() {
    return zero_result_;
}