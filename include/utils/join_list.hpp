#pragma once

#include <algorithm>
#include <span>
#include <vector>

// Non-owning, per-worker LFJ cursors. Lists stay ordered by their initial
// values. Reset retains the buffers across intersections in the same layer.
class JoinList {
    std::vector<std::span<uint>> lists_;
    std::vector<uint*> positions_;
    bool empty_ = false;

   public:
    JoinList() = default;
    explicit JoinList(const std::vector<std::span<uint>>& lists) { AddLists(lists); }

    void AddList(std::span<uint> list);
    void AddList(std::vector<uint>* list) { AddList(list ? std::span(*list) : std::span<uint>{}); }
    void AddLists(const std::vector<std::span<uint>>& lists) {
        for (auto list : lists)
            AddList(list);
    }
    void Reset() {
        lists_.clear();
        positions_.clear();
        empty_ = false;
    }
    void UpdateCurrentPostion() {
        positions_.clear();
        for (auto list : lists_)
            positions_.push_back(list.data());
    }
    void Seek(size_t i, uint val) {
        auto*& cur = positions_[i];
        auto* end = lists_[i].data() + lists_[i].size();
        // LFJ calls seek only when *cur < val. Try the next value before
        // doing a logarithmic search of the remaining suffix.
        if (++cur != end && *cur < val)
            cur = std::lower_bound(cur + 1, end, val);
    }
    uint GetCurrentValOfList(size_t i) const { return *positions_[i]; }
    void NextVal(size_t i) { ++positions_[i]; }
    std::span<uint> GetListByIndex(size_t i) const { return lists_[i]; }
    bool HasEmpty() const { return empty_ || lists_.empty(); }
    bool AtEnd(size_t i) const { return positions_[i] == lists_[i].data() + lists_[i].size(); }
    size_t Size() const { return lists_.size(); }
};
