#include "query/result_map_iterator.hpp"

ResultMapIterator::ResultMapIterator(std::vector<ResultMap*> result_map,
                                     std::vector<std::vector<std::pair<uint, uint>>>& result_relation,
                                     std::pair<size_t, size_t> first_variable_range) {
    result_relation_ = result_relation;
    result_map_ = result_map;

    variable_id_ = -1;
    at_end_ = false;

    zero_result_ = false;
    for (auto& map : result_map) {
        if (map->size() == 0) {
            zero_result_ = true;
            return;
        }
    }

    first_variable_range_ = first_variable_range;
    size_t first_map_size = result_map.front()->Root().size();
    if (first_variable_range.second > first_map_size)
        first_variable_range_.second = first_map_size;

    result_map_keys_ = std::vector<std::vector<uint>>(result_map_.size());
    for (size_t i = 0; i < result_map_.size(); i++)
        result_map_keys_[i].resize(result_map_[i]->KeyWidth(), 0);

    current_result_ = std::vector<uint>(result_map_.size(), 0);

    candidate_value_.resize(result_map_.size());
    candidate_idx_ = std::vector<size_t>(result_map_.size(), 0);
    candidate_idx_[0] = first_variable_range.first;
}

void ResultMapIterator::Start(ChunkedVector* results, std::atomic<uint64_t>* count, uint64_t limit) {
    if (zero_result_)
        return;

    results->Reset(result_map_.size());

    const uint kFlushStride = 64;
    uint local_batch = 0;

    auto flush = [&]() {
        if (local_batch) {
            count->fetch_add(local_batch, std::memory_order_relaxed);
            local_batch = 0;
        }
    };

    auto reached_limit = [&](uint pending) -> bool {
        if (limit == UINT64_MAX)
            return false;
        return count->load(std::memory_order_relaxed) + pending >= limit;
    };

    while (true) {
        if (at_end_) {
            if (variable_id_ == 0)
                break;
            Up();
            Next();
        } else {
            if (variable_id_ == int(result_map_.size() - 1)) {
                results->AppendRowSpan(current_result_.data());
                ++local_batch;

                if (local_batch >= kFlushStride)
                    flush();

                if (reached_limit(local_batch))
                    break;

                Next();
            } else {
                if (variable_id_ == 0 && reached_limit(local_batch))
                    break;
                Down();
            }
        }
    }

    flush();
}

void ResultMapIterator::Up() {
    candidate_value_[variable_id_] = {};
    candidate_idx_[variable_id_] = 0;

    --variable_id_;
}

void ResultMapIterator::Down() {
    ++variable_id_;

    if (candidate_value_[variable_id_].empty()) {
        GenCandidateValue();
        if (at_end_)
            return;
    }

    bool success = UpdateCurrentResult();
    while (!success && !at_end_)
        success = UpdateCurrentResult();
}

void ResultMapIterator::Next() {
    at_end_ = false;
    bool success = UpdateCurrentResult();
    while (!success && !at_end_)
        success = UpdateCurrentResult();
}

void ResultMapIterator::GenCandidateValue() {
    const auto values = result_map_[variable_id_]->Lookup(result_map_keys_[variable_id_],
                                                          variable_id_ ? candidate_idx_[0] - 1 : SIZE_MAX);
    if (!values.empty())
        candidate_value_[variable_id_] = values;
    else
        at_end_ = true;
}

bool ResultMapIterator::UpdateCurrentResult() {
    size_t idx = candidate_idx_[variable_id_];

    size_t end = (variable_id_ == 0) ? first_variable_range_.second : candidate_value_[variable_id_].size();

    while (idx < end) {
        uint value = candidate_value_[variable_id_][idx++];
        if (!result_map_[variable_id_]->Valid(value))
            continue;
        candidate_idx_[variable_id_] = idx;
        current_result_[variable_id_] = value;

        for (auto& child_pos : result_relation_[variable_id_]) {
            result_map_keys_[child_pos.first][child_pos.second] = value;
        }
        return true;
    }
    at_end_ = true;
    return false;
}
