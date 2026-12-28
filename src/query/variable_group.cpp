#include "query/variable_group.hpp"

#include <algorithm>
#include <limits>
#include "utils/query_parallel.hpp"

VariableGroup::VariableGroup(std::vector<ResultMap>& result_map,
                             std::pair<size_t, size_t> range,
                             std::vector<std::vector<std::pair<uint, uint>>>& result_relation,
                             Group group,
                             uint max_threads,
                             uint full_prefix) {
    var_offsets = group.var_offsets;
    key_offsets = group.key_offsets;

    const size_t n = result_relation.size();
    std::vector<uint> levels;
    if (full_prefix) {
        // Algorithm 3 on the connected prefix, before VI-C pruning.
        for (uint id = 0; id < full_prefix; ++id)
            levels.push_back(id);
    } else {
        // VI-C, Eq. (3). Expand all backward paths in reverse variable order.
        // A single remaining frontier vertex lies on every path. An ancestor
        // reached by only some paths cannot be used as a compressed source.
        std::vector<std::vector<uint>> parents(n);
        for (uint u = 0; u < n; ++u)
            for (auto [child, slot] : result_relation[u])
                parents[child].push_back(u);

        std::vector<bool> pending(n);
        size_t count = 0;
        auto mark = [&](uint v) {
            if (!pending[v]) {
                pending[v] = true;
                ++count;
            }
        };
        for (const auto& dependency : group.dependencies)
            mark(dependency.front());

        for (size_t v = n; v-- > 0;) {
            if (!pending[v])
                continue;
            levels.push_back(v);
            if (count == 1)
                break;
            --count;
            for (uint parent : parents[v])
                mark(parent);
        }
        std::reverse(levels.begin(), levels.end());
    }

    constexpr uint missing = std::numeric_limits<uint>::max();
    std::vector<uint> level_of(n, missing);
    std::vector<std::vector<uint>> keys(levels.size());
    for (uint i = 0; i < levels.size(); ++i) {
        level_of[levels[i]] = i;
        auto& map = result_map[levels[i]];
        if (map.size() == 0)
            return;
        result_map_.push_back(&map);
        keys[i].resize(map.KeyWidth());
    }
    result_relation_.resize(levels.size());
    for (uint i = 0; i < levels.size(); ++i) {
        for (auto [child, slot] : result_relation[levels[i]]) {
            if (level_of[child] != missing)
                result_relation_[i].emplace_back(level_of[child], slot);
        }
    }

    // Materialize just the columns consumed by JoinWorker.
    for (const auto& dependency : group.dependencies)
        var_result_offset.push_back(level_of[dependency.front()]);
    source = levels.front();
    source_column = var_result_offset.size();
    row_width_ = var_result_offset.size() + 1;
    if (source == 0) {
        const auto& root = result_map_.front()->Root();
        const size_t end = std::min(root.size(), range.second);
        if (range.first >= end)
            return;
        root_begin_ = range.first;
        root_batch_ = std::span(root).subspan(range.first, end - range.first);
    } else {
        root_batch_ = result_map_.front()->Domain();
    }

    // Algorithm 2 partitions only the source domain. Keep each partition's
    // rows in place, in traversal order, for consumption by the parallel join.
    const size_t workers = query_parallel::Workers(max_threads, root_batch_.size(), 64);
    const size_t part = query_parallel::DivideUp(root_batch_.size(), workers);
    segments_.resize(workers);
    query_parallel::Run(workers, [&](size_t i) {
        TraverseRange(i * part, std::min(root_batch_.size(), (i + 1) * part), keys, segments_[i]);
    });
    size_t rows = 0;
    for (const auto& segment : segments_) {
        rows += segment.size() / row_width_;
        segment_ends_.push_back(rows);
    }
    root_batch_ = {};
    for (uint i = 0; i < var_result_offset.size(); ++i)
        var_result_offset[i] = i;
}

VariableGroup::VariableGroup(Group group) : var_offsets(std::move(group.var_offsets)),
                                           key_offsets(std::move(group.key_offsets)) {
    static constexpr uint placeholder = 0;
    root_batch_ = {&placeholder, 1};
    var_result_offset.push_back(0);
}

void VariableGroup::BindDomain(ResultMap& map, std::span<const uint> values) {
    root_batch_ = values;
    filtered_ = map.Filtered();
    if (filtered_) {
        for (size_t i = 0; i < values.size(); ++i)
            if (map.Valid(values[i]))
                ordinals_.push_back(i);
    }
}

VariableGroup::VariableGroup(ResultMap& map, Group group) {
    var_offsets = std::move(group.var_offsets);
    key_offsets = std::move(group.key_offsets);
    var_result_offset.push_back(0);
    source = group.dependencies.front().front();
    BindDomain(map, map.Domain());
}

VariableGroup::VariableGroup(ResultMap& map, std::pair<size_t, size_t> range, Group group, uint /*max_threads*/) {
    var_offsets = std::move(group.var_offsets);
    key_offsets = std::move(group.key_offsets);
    var_result_offset.push_back(0);
    source = 0;
    const auto& values = map.Root();
    const size_t end = std::min(range.second, values.size());
    if (range.first < end)
        BindDomain(map, std::span(values).subspan(range.first, end - range.first));
}

std::span<const uint> VariableGroup::RowAt(size_t index) const {
    if (!root_batch_.empty())
        return root_batch_.subspan(filtered_ ? ordinals_[index] : index, 1);
    const size_t part = segment_ends_.size() == 1 ? 0 :
        std::upper_bound(segment_ends_.begin(), segment_ends_.end(), index) - segment_ends_.begin();
    const size_t row = index - (part ? segment_ends_[part - 1] : 0);
    return std::span(segments_[part]).subspan(row * row_width_, row_width_);
}

void VariableGroup::TraverseRange(size_t start,
                                  size_t end,
                                  const std::vector<std::vector<uint>>& result_map_keys_template,
                                  std::vector<uint>& out) {
    const size_t row_width = row_width_;
    if (start >= end || row_width == 0)
        return;

    out.reserve(out.size() + static_cast<size_t>(end - start) * row_width);

    int local_level = -1;
    bool local_at_end = false;
    std::vector<std::vector<uint>> local_result_map_keys = result_map_keys_template;
    std::vector<std::span<const uint>> local_candidate_value(result_map_.size());
    local_candidate_value[0] = root_batch_;
    std::vector<size_t> local_candidate_idx(result_map_.size(), 0);
    std::vector<uint> local_current_result(result_map_.size(), 0);
    local_candidate_idx[0] = start;

    auto gen_candidate_value = [&](int level) {
        const auto values = result_map_[level]->Lookup(local_result_map_keys[level], root_begin_ + local_candidate_idx[0] - 1);
        if (!values.empty())
            local_candidate_value[level] = values;
        else
            local_at_end = true;
    };

    auto update_current_result = [&](int level) -> bool {
        size_t idx = local_candidate_idx[level];
        size_t end_idx = (level == 0) ? end : local_candidate_value[level].size();

        while (idx < end_idx) {
            uint value = local_candidate_value[level][idx++];
            if (!result_map_[level]->Valid(value))
                continue;
            local_candidate_idx[level] = idx;
            local_current_result[level] = value;

            for (auto& child_pos : result_relation_[level])
                local_result_map_keys[child_pos.first][child_pos.second] = value;
            return true;
        }

        local_at_end = true;

        return false;
    };

    int map_size = static_cast<int>(result_map_.size());
    while (true) {
        if (local_at_end) {
            if (local_level == 0)
                break;
            local_candidate_value[local_level] = {};
            local_candidate_idx[local_level] = 0;

            --local_level;
            local_at_end = false;

            bool success = update_current_result(local_level);
            while (!success && !local_at_end)
                success = update_current_result(local_level);
        } else {
            if (local_level == map_size - 1) {
                for (uint offset : var_result_offset)
                    out.push_back(local_current_result[offset]);
                out.push_back(local_current_result[0]);

                local_at_end = false;
                bool success = update_current_result(local_level);
                while (!success && !local_at_end)
                    success = update_current_result(local_level);
            } else {
                ++local_level;

                if (local_candidate_value[local_level].empty()) {
                    gen_candidate_value(local_level);
                    if (local_at_end)
                        continue;
                }

                bool success = update_current_result(local_level);
                while (!success && !local_at_end)
                    success = update_current_result(local_level);
            }
        }
    }
}
