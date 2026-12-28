#include "utils/leapfrog_join.hpp"
#include "utils/query_parallel.hpp"

void LeapfrogJoin(JoinList& lists, std::vector<uint>& output) {
    output.clear();
    if (lists.HasEmpty())
        return;
    if (lists.Size() == 1) {
        auto list = lists.GetListByIndex(0);
        output.assign(list.begin(), list.end());
        return;
    }
    lists.UpdateCurrentPostion();
    uint maximum = lists.GetCurrentValOfList(lists.Size() - 1);
    size_t i = 0;
    while (true) {
        if (lists.GetCurrentValOfList(i) == maximum) {
            output.push_back(maximum);
            lists.NextVal(i);
        } else {
            lists.Seek(i, maximum);
        }
        if (lists.AtEnd(i))
            break;
        maximum = lists.GetCurrentValOfList(i);
        if (++i == lists.Size())
            i = 0;
    }
}

std::vector<uint> ParallelLeapfrogJoin(const std::vector<std::span<uint>>& lists, uint max_threads) {
    if (lists.empty())
        return {};
    // A match must lie in the shortest list. Its disjoint slices bound
    // parallel work even when one input is many orders of magnitude larger.
    const auto pivot = std::min_element(lists.begin(), lists.end(),
                                        [](auto a, auto b) { return a.size() < b.size(); });
    if (pivot->empty())
        return {};
    if (lists.size() == 1)
        return {pivot->begin(), pivot->end()};
    const size_t workers = query_parallel::Workers(max_threads, pivot->size(), 256);
    const size_t part = query_parallel::DivideUp(pivot->size(), workers);
    std::vector<std::vector<uint>> outputs(workers);
    query_parallel::Run(workers, [&](size_t t) {
        const size_t begin = t * part;
        if (begin >= pivot->size())
            return;
        auto slice = pivot->subspan(begin, std::min(part, pivot->size() - begin));
        JoinList inputs;
        for (auto it = lists.begin(); it != lists.end(); ++it) {
            if (it == pivot) {
                inputs.AddList(slice);
            } else {
                auto lo = std::lower_bound(it->begin(), it->end(), slice.front());
                auto hi = std::upper_bound(lo, it->end(), slice.back());
                if (lo == hi)
                    return;
                inputs.AddList(std::span<uint>(lo, hi));
            }
        }
        LeapfrogJoin(inputs, outputs[t]);
    });
    if (workers == 1)
        return std::move(outputs.front());
    size_t total = 0;
    for (const auto& out : outputs)
        total += out.size();
    std::vector<uint> result;
    result.reserve(total);
    for (const auto& out : outputs)
        result.insert(result.end(), out.begin(), out.end());
    return result;
}
