#include "query/result_generator.hpp"
#include "query/result_map_iterator.hpp"

#include <algorithm>
#include "utils/query_parallel.hpp"

ResultGenerator::ResultGenerator(std::vector<std::vector<std::pair<uint, uint>>>& result_relation,
                                 uint64_t limit,
                                 uint max_threads) {
    max_threads_ = max_threads;
    result_relation_ = result_relation;
    limit_ = limit;
    gen_cost_ = std::chrono::duration<double, std::milli>(0);
    count_ = new std::atomic<uint64_t>(0);
}

bool ResultGenerator::Update(std::vector<ResultMap>& result_map, std::pair<size_t, size_t> first_variable_range) {
    auto begin = std::chrono::high_resolution_clock::now();

    if (result_map.size() == 1 && !result_map.front().Filtered()) {
        // A unary component has one complete root range and no dependent
        // layers. Skip parallel row materialization and expose a bounded view.
        const auto root = result_map.front().Root();
        unary_ = root.first(std::min<uint64_t>(root.size(), limit_));
        count_->store(unary_.size(), std::memory_order_relaxed);
        gen_cost_ += std::chrono::high_resolution_clock::now() - begin;
        return true;
    }

    std::vector<ResultMap*> result_map_p;

    for (auto& map : result_map) {
        if (map.size() == 0)
            return count_->load() > limit_ && limit_ != UINT64_MAX;
        result_map_p.push_back(&map);
    }

    const size_t end = std::min(first_variable_range.second, result_map.front().Root().size());
    const size_t begin_row = std::min(first_variable_range.first, end);
    const size_t rows = end - begin_row;
    if (!rows || count_->load() >= limit_)
        return count_->load() >= limit_;

    const size_t workers = query_parallel::Workers(max_threads_, rows, 32);
    const size_t part = query_parallel::DivideUp(rows, workers);
    std::vector<std::unique_ptr<ChunkedVector>> outputs(workers);
    query_parallel::Run(workers, [&](size_t i) {
        const size_t start = begin_row + i * part;
        if (start >= end)
            return;
        ResultMapIterator iter(result_map_p, result_relation_, {start, std::min(start + part, end)});
        outputs[i] = std::make_unique<ChunkedVector>(result_map.size());
        iter.Start(outputs[i].get(), count_, limit_);
    });
    for (auto& output : outputs)
        if (output && output->size())
            results_.push_back(output.release());
    gen_cost_ += std::chrono::high_resolution_clock::now() - begin;
    return count_->load() >= limit_;
}

ResultGenerator::~ResultGenerator() {
    for (auto r_p : results_)
        delete r_p;
    results_.clear();
    delete count_;
    count_ = nullptr;
}

double ResultGenerator::gen_cost() {
    return gen_cost_.count();
}

ResultGenerator::iterator ResultGenerator::begin() {
    if (!unary_.empty())
        return iterator(unary_, 0);
    size_t o_idx = 0;
    size_t i_idx = 0;
    // 寻找第一个非空元素
    while (o_idx < results_.size() && results_[o_idx]->size() == 0)
        ++o_idx;
    return iterator(&results_, o_idx, i_idx);
}

ResultGenerator::iterator ResultGenerator::end() {
    if (!unary_.empty())
        return iterator(unary_, unary_.size());
    if (limit_ == UINT64_MAX)
        return iterator(&results_, results_.size(), 0);

    uint64_t remaining = limit_;
    size_t o_idx = 0;
    size_t i_idx = 0;

    while (o_idx < results_.size() && remaining > 0) {
        size_t current_size = results_[o_idx]->size();

        if (current_size <= remaining) {
            remaining -= current_size;
            ++o_idx;
            i_idx = 0;
        } else {
            i_idx = remaining;
            remaining = 0;
            break;
        }
    }

    return iterator(&results_, o_idx, i_idx);
}

uint64_t ResultGenerator::ResultsSize() {
    return std::min(limit_, count_->load(std::memory_order_relaxed));
}
