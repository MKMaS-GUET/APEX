#ifndef RESULT_MAP_TRAVERSER_HPP
#define RESULT_MAP_TRAVERSER_HPP

#include <span>

#include "result_map.hpp"
#include "utils/chunked_vector.hpp"

using CandidateMap = phmap::flat_hash_map<uint, std::span<uint>>;

class VariableGroup {
   private:
    std::vector<ResultMap*> result_map_;
    std::vector<std::vector<std::pair<uint, uint>>> result_relation_;
    std::vector<std::vector<uint>> segments_;
    std::vector<size_t> segment_ends_;
    size_t row_width_ = 0;
    size_t root_begin_ = 0;
    std::vector<uint> ordinals_;
    bool filtered_ = false;
    void BindDomain(ResultMap& map, std::span<const uint> values);
    // The current root batch is immutable until all workers have joined.
    std::span<const uint> root_batch_;

    std::span<const uint> RowAt(size_t index) const;

    void TraverseRange(size_t start,
                       size_t end,
                       const std::vector<std::vector<uint>>& result_map_keys_template,
                       std::vector<uint>& out);

   public:
    // The source binding may be an ancestor outside the lookup key.
    int source = -1;
    size_t source_column = 0;
    std::unique_ptr<SourceFilter> support;

    std::vector<uint> var_offsets;
    std::vector<uint> key_offsets;

    // 每一个 var 需要 results_ 中的哪一列数据
    std::vector<uint> var_result_offset;

    struct Group {
        std::vector<std::vector<uint>> dependencies;
        std::vector<uint> var_offsets;
        std::vector<uint> key_offsets;
    };

    class iterator {
       private:
        const VariableGroup* var_group_;
        size_t index_;

       public:
        inline iterator() = default;

        inline iterator(const VariableGroup* var_group, size_t index) : var_group_(var_group), index_(index) {}

        inline std::span<const uint> operator*() const { return var_group_->RowAt(index_); }

        size_t ordinal() const {
            return var_group_->filtered_ ? var_group_->ordinals_[index_] : index_;
        }

        inline iterator& operator++() {
            ++index_;
            return *this;
        }

        inline iterator operator++(int) {
            iterator tmp = *this;
            ++index_;
            return tmp;
        }

        inline iterator operator+(std::ptrdiff_t n) const { return iterator(var_group_, index_ + n); }

        inline iterator& operator+=(std::ptrdiff_t n) {
            index_ += n;
            return *this;
        }

        // 优化比较操作符
        inline bool operator==(const iterator& other) const { return index_ == other.index_; }

        inline bool operator!=(const iterator& other) const { return index_ != other.index_; }
    };

    VariableGroup() = default;

    VariableGroup(std::vector<ResultMap>& result_map,
                  std::pair<size_t, size_t> range,
                  std::vector<std::vector<std::pair<uint, uint>>>& result_relation,
                  Group group,
                  uint max_threads,
                  uint full_prefix = 0);

    VariableGroup(Group group);

    VariableGroup(ResultMap& map, Group group);

    VariableGroup(ResultMap& map, std::pair<size_t, size_t> range, Group group, uint max_threads);


    std::span<const uint> Domain() const { return root_batch_; }

    iterator begin() const { return iterator(this, 0); }

    iterator end() const { return iterator(this, size()); }

    size_t size() const { return filtered_ ? ordinals_.size() : !root_batch_.empty() ? root_batch_.size()
            : segment_ends_.empty() ? 0 : segment_ends_.back(); }
};

#endif
