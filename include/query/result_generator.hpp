#ifndef RESULT_GENERATOR_HPP
#define RESULT_GENERATOR_HPP

#include "index/index_retriever.hpp"
#include "pre_processor.hpp"
#include "result_map.hpp"
#include "utils/chunked_vector.hpp"

class ResultGenerator {
    uint max_threads_ = 32;

    int variable_id_;

    bool at_end_ = false;

    std::vector<std::vector<std::pair<uint, uint>>> result_relation_;

    std::vector<ChunkedVector*> results_;
    // For a single-variable component the CPG root already is the result.
    // SubQueryExecutor keeps the root alive for the lifetime of the generator.
    std::span<const uint> unary_;

    uint64_t limit_;

    std::chrono::duration<double, std::milli> gen_cost_;

    std::atomic<uint64_t>* count_;

    void Up();

    void Down();

    void Next();

    bool UpdateCurrentResult();

    void GenCandidateValue();

   public:
    ResultGenerator(std::vector<std::vector<std::pair<uint, uint>>>& result_relation, uint64_t limit, uint max_threads);

    bool Update(std::vector<ResultMap>& result_map, std::pair<size_t, size_t> first_variable_range);

    ~ResultGenerator();

    double gen_cost();

    class iterator {
       public:
        iterator() : results_ptr(nullptr), outer_idx(0), inner_idx(0) {}

        iterator(std::vector<ChunkedVector*>* results_ptr, size_t o_idx, size_t i_idx)
            : results_ptr(results_ptr), outer_idx(o_idx), inner_idx(i_idx) {}

        iterator(std::span<const uint> values, size_t index)
            : results_ptr(nullptr), outer_idx(0), inner_idx(index), unary(values) {}

        std::span<const uint> operator*() const {
            return results_ptr ? results_ptr->at(outer_idx)->RowAt(inner_idx) : unary.subspan(inner_idx, 1);
        }

        iterator& operator++() {
            // 移动到下一个元素
            ++inner_idx;
            if (!results_ptr)
                return *this;
            // 检查当前二维向量是否遍历完
            while (outer_idx < results_ptr->size()) {
                if (inner_idx < results_ptr->at(outer_idx)->size()) {
                    break;
                } else {
                    // 移动到下一个二维向量
                    ++outer_idx;
                    inner_idx = 0;
                }
            }
            return *this;
        }

        iterator operator++(int) {
            iterator tmp = *this;
            ++(*this);
            return tmp;
        }

        bool operator==(const iterator& other) const {
            return results_ptr == other.results_ptr && unary.data() == other.unary.data() &&
                   outer_idx == other.outer_idx && inner_idx == other.inner_idx;
        }

        bool operator!=(const iterator& other) const { return !(*this == other); }

       private:
        std::vector<ChunkedVector*>* results_ptr;
        size_t outer_idx;  // 当前results_中的索引
        size_t inner_idx;  // 当前二维向量中的索引
        std::span<const uint> unary;
    };

    iterator begin();

    iterator end();

    uint64_t ResultsSize();
};

#endif
