#include "query/variable.hpp"

Variable::Variable()
    : position(SPARQLParser::Term::kShared),
      triple_constant_id(0),
      triple_constant_pos(SPARQLParser::Term::kShared),
      pre_retrieve(),
      total_set_size(-1),
      connection(nullptr),
      is_none(false),
      is_single(false),
      var_id(-1) {}

Variable::Variable(std::string variable, Position position, std::vector<uint>* pre_retrieve)
    : variable(variable),
      position(position),
      triple_constant_id(0),
      triple_constant_pos(SPARQLParser::Term::kShared),
      total_set_size(-1),
      connection(nullptr),
      is_none(false),
      is_single(true),
      var_id(-1) {
    owned_pre_retrieve_.reset(pre_retrieve);
    this->pre_retrieve = std::span<uint>(*pre_retrieve);
}

Variable::Variable(std::string variable,
                   Position position,
                   uint triple_constant_id,
                   Position triple_constant_pos,
                   std::shared_ptr<IndexRetriever> index)
    : variable(variable),
      position(position),
      triple_constant_id(triple_constant_id),
      triple_constant_pos(triple_constant_pos),
      pre_retrieve(),
      total_set_size(-1),
      connection(nullptr),
      is_none(false),
      is_single(false),
      var_id(-1),
      index_(index) {}

void Variable::SetDomain(std::unique_ptr<std::vector<uint>> values) {
    owned_pre_retrieve_ = std::move(values);
    pre_retrieve = *owned_pre_retrieve_;
}

void Variable::PrepareCache() {
    if (!cache_)
        cache_ = std::make_unique<Cache>();
}

std::vector<uint>* Variable::Retrieve(uint key) {
    std::vector<uint>* cached = nullptr;
    auto load = [&](const auto& entry) { cached = entry.second.get(); };
    if (cache_->if_contains(key, load))
        return cached;
    auto list = std::make_unique<std::vector<uint>>();
    RetrieveUncached(key, *list);
    if (list->empty())
        return nullptr;
    cached = list.get();
    if (!cache_->try_emplace(key, std::move(list)).second)
        cache_->if_contains(key, load);
    return cached;
}

void Variable::RetrieveUncached(uint key, std::vector<uint>& result) {
    const auto bound = [&](Position pos) {
        return triple_constant_pos == pos ? triple_constant_id : key;
    };
    if (position == Term::kSubject)
        index_->GetByOP(bound(Term::kObject), bound(Term::kPredicate), result);
    else if (position == Term::kObject)
        index_->GetBySP(bound(Term::kSubject), bound(Term::kPredicate), result);
    else
        index_->GetBySO(bound(Term::kSubject), bound(Term::kObject), result);
}

std::span<uint> Variable::PreRetrieve() {
    if (pre_retrieve.size() == 0) {
        if (position == SPARQLParser::Term::kSubject) {
            if (triple_constant_pos == SPARQLParser::Term::kPredicate)
                pre_retrieve = index_->GetPreSSet(triple_constant_id);
            if (triple_constant_pos == SPARQLParser::Term::kObject) {
                owned_pre_retrieve_.reset(index_->GetByO(triple_constant_id));
                if (owned_pre_retrieve_)
                    pre_retrieve = *owned_pre_retrieve_;
            }
        }
        if (position == SPARQLParser::Term::kPredicate) {
            if (triple_constant_pos == SPARQLParser::Term::kSubject)
                pre_retrieve = index_->GetSPreSet(triple_constant_id);
            if (triple_constant_pos == SPARQLParser::Term::kObject)
                pre_retrieve = index_->GetOPreSet(triple_constant_id);
        }
        if (position == SPARQLParser::Term::kObject) {
            if (triple_constant_pos == SPARQLParser::Term::kPredicate)
                pre_retrieve = index_->GetPreOSet(triple_constant_id);
            if (triple_constant_pos == SPARQLParser::Term::kSubject) {
                owned_pre_retrieve_.reset(index_->GetByS(triple_constant_id));
                if (owned_pre_retrieve_)
                    pre_retrieve = *owned_pre_retrieve_;
            }
        }
    }

    return pre_retrieve;
}
