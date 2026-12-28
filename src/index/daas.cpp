#include <algorithm>
#include <bit>
#include <stdexcept>
#include <iostream>

#include "index/daas.hpp"
#include "utils/bit_operations.hpp"
#include "utils/query_parallel.hpp"

DAAs::DAAs() {}

DAAs::DAAs(std::string file_path) : file_path_(file_path) {}

DAAs::DAAs(std::string file_path, uint daa_levels_width, bool in_memory)
    : in_memory_(in_memory), file_path_(file_path), daa_levels_width_(daa_levels_width) {}

void DAAs::Build(Rows& rows) {
    const size_t entity_cnt = rows.offsets.size() - 1;
    ulong levels_size = 0;
    uint max_inline = 0, max_delta = 0;
    // Collapse duplicate triples, then delta-code each predicate independently.
    // Offsets are rewritten only after the original row has been consumed.
    uint out = 0;
    for (size_t i = 0; i < entity_cnt; ++i) {
        const uint begin = out;
        uint previous_pid = 0, previous_rank = 0;
        for (const auto& [pid, rank] : rows[i]) {
            if (pid == previous_pid && rank == previous_rank)
                continue;
            const uint delta = pid == previous_pid ? rank - previous_rank : rank;
            max_delta = std::max(max_delta, delta);
            previous_pid = pid;
            previous_rank = rank;
            rows.edges[out++] = {pid, delta};
        }
        rows.offsets[i] = begin;
        if (out == begin + 1)
            max_inline = std::max(max_inline, rows.edges[begin].second);
        else
            levels_size += out - begin;
    }
    rows.offsets.back() = out;
    daa_levels_width_ = std::max<uint>(1u, std::bit_width(max_delta));
    // The top bit distinguishes an inline singleton from a cumulative end offset.
    offset_width_ = std::bit_width(std::max<ulong>(levels_size, max_inline)) + 1;
    if (offset_width_ > 32)
        throw std::overflow_error("DAA offset exceeds the 32-bit index format");

    ulong file_size;
    file_size = (levels_size * daa_levels_width_ + 7) / 8;
    const ulong bitmap_size = std::max(1ul, (levels_size + 7) / 8);

    daa_levels_ = MMap<uint>(file_path_ + "daa_levels", std::max(4ul, file_size));
    daa_level_end_ = MMap<char>(file_path_ + "daa_level_end", bitmap_size);
    daa_array_end_ = MMap<char>(file_path_ + "daa_array_end", bitmap_size);

    uint daa_file_offset = 0;

    char level_end_buffer = 0;
    char array_end_buffer = 0;
    uint end_buffer_offset = 7;
    bitop::WordWriter writer(daa_levels_);

    daa_offsets_ = std::vector<ulong>(entity_cnt, 0);

    // Active cursors are kept in predicate order. One pass over them
    // produces one DAA level and drops arrays that ended at this level.
    std::vector<uint> active;
    for (size_t i = 0; i < entity_cnt; ++i) {
        const auto edges = rows[i];
        if (edges.size() == 1) {
            daa_offsets_[i] = edges[0].second | (1ul << (offset_width_ - 1));
            continue;
        }
        daa_file_offset += edges.size();
        daa_offsets_[i] = daa_file_offset;
        active.push_back(0);
        for (uint j = 1; j < edges.size(); ++j)
            if (edges[j].first != edges[j - 1].first)
                active.push_back(j);
        while (!active.empty()) {
            size_t keep = 0;
            for (size_t j = 0; j < active.size(); ++j) {
                const uint pos = active[j];
                writer.Append(edges[pos].second, daa_levels_width_);
                if (j + 1 == active.size())
                    level_end_buffer |= 1 << end_buffer_offset;
                if (pos + 1 == edges.size() || edges[pos + 1].first != edges[pos].first)
                    array_end_buffer |= 1 << end_buffer_offset;
                else
                    active[keep++] = pos + 1;
                if (end_buffer_offset == 0) {
                    daa_level_end_.Write(level_end_buffer);
                    daa_array_end_.Write(array_end_buffer);
                    level_end_buffer = array_end_buffer = 0;
                    end_buffer_offset = 8;
                }
                --end_buffer_offset;
            }
            active.resize(keep);
        }
    }
    writer.Finish();
    if (end_buffer_offset != 7) {
        daa_level_end_.Write(level_end_buffer);
        daa_array_end_.Write(array_end_buffer);
    }

    daa_levels_.CloseMap();
    daa_level_end_.CloseMap();
    daa_array_end_.CloseMap();
}

std::vector<ulong>& DAAs::daa_offsets() {
    return daa_offsets_;
}

void DAAs::Load() {
    daa_levels_ = MMap<uint>(file_path_ + "daa_levels");
    daa_level_end_ = MMap<char>(file_path_ + "daa_level_end");
    daa_array_end_ = MMap<char>(file_path_ + "daa_array_end");
    if (in_memory_) {
        uint uint_cnt = (daa_levels_.size_ + 3) / 4;
        daa_levels_in_memory_ = new uint[uint_cnt];
        for (uint i = 0; i < uint_cnt; i++)
            daa_levels_in_memory_[i] = daa_levels_[i];

        uint char_cnt = daa_level_end_.size_;
        daa_level_end_in_memory_ = new char[char_cnt];
        for (uint i = 0; i < char_cnt; i++)
            daa_level_end_in_memory_[i] = daa_level_end_[i];

        char_cnt = daa_array_end_.size_;
        daa_array_end_in_memory_ = new char[char_cnt];
        for (uint i = 0; i < char_cnt; i++)
            daa_array_end_in_memory_[i] = daa_array_end_[i];
    }
}

std::vector<uint>* DAAs::AccessDAAAllArrays(uint daa_offset, uint daa_size, std::vector<std::span<uint>>& offset2id) {
    std::vector<uint>* result = new std::vector<uint>();

    if (daa_size == 0) {
        for (uint i = 0; i < offset2id.size(); i++)
            result->push_back(offset2id[i][daa_offset]);
        return result;
    }

    ulong bit_start = daa_offset * ulong(daa_levels_width_);

    uint uint_base = bit_start / 32;
    uint offset_in_uint = bit_start % 32;

    uint uint_cnt = (offset_in_uint + daa_size * daa_levels_width_ + 31) / 32;
    uint data = 0;
    uint remaining_bits = daa_levels_width_;

    std::vector<uint> levels_mem = std::vector<uint>();

    for (uint uint_offset = uint_base; uint_offset < uint_base + uint_cnt; uint_offset++) {
        uint bits_to_write = std::min(32 - offset_in_uint, remaining_bits);
        uint shift_to_end = 32 - (offset_in_uint + bits_to_write);
        uint mask = ((1ull << bits_to_write) - 1) << shift_to_end;

        uint extracted_bits = (daa_levels_[uint_offset] & mask) >> shift_to_end;
        data |= extracted_bits << (remaining_bits - bits_to_write);

        remaining_bits -= bits_to_write;
        offset_in_uint += bits_to_write;
        if (remaining_bits == 0) {
            levels_mem.push_back(data);

            remaining_bits = daa_levels_width_;
            data = 0;
            if (offset_in_uint != 32)
                uint_offset--;
        }
        if (offset_in_uint == 32)
            offset_in_uint = 0;
    }

    if (daa_size == 1) {
        result->push_back(offset2id[0][levels_mem[0]]);
        return result;
    }

    std::vector<uint> level_starts;
    bitop::One one = bitop::One(daa_level_end_, daa_offset, daa_offset + daa_size);
    uint end = one.Next();
    while (end != daa_offset + daa_size) {
        level_starts.push_back(end + 1);
        end = one.Next();
    }

    uint predicate_cnt = level_starts[0] - daa_offset;
    for (uint p = 0; p < predicate_cnt; p++) {
        uint offset = p;
        uint value_cnt = 0;
        uint start_offset = result->size();

        uint levels_offset = daa_offset + offset;
        result->push_back(levels_mem[levels_offset - daa_offset]);
        uint level_start = daa_offset;
        while (!bit_get(daa_array_end_, levels_offset)) {
            offset = offset - bitop::range_rank(daa_array_end_, level_start, level_start + offset);

            level_start = level_starts[value_cnt];
            levels_offset = level_start + offset;
            value_cnt++;

            result->push_back(levels_mem[levels_offset - daa_offset] + result->back());
        }
        for (uint i = start_offset; i < result->size(); i++)
            result->operator[](i) = offset2id[p][result->at(i)];
    }

    return result;
}

uint DAAs::AccessLevels(ulong offset) {
    const uint* words = in_memory_ ? daa_levels_in_memory_ : daa_levels_.map_;
    const ulong bit = offset * daa_levels_width_;
    const uint shift = bit % 32;
    uint value = words[bit / 32] << shift;
    if (shift + daa_levels_width_ > 32)
        value |= words[bit / 32 + 1] >> (32 - shift);
    return value >> (32 - daa_levels_width_);
}

// Each predicate list is strictly increasing in rank. Test membership
// without translating neighbors to IDs or materializing the adjacency list.
bool DAAs::ContainsRank(uint offset, uint size, uint index, uint target) {
    if (!size)
        return offset == target;  // inline singleton
    char* levels = in_memory_ ? daa_level_end_in_memory_ : daa_level_end_.map_;
    char* ends = in_memory_ ? daa_array_end_in_memory_ : daa_array_end_.map_;
    bitop::One next_level(levels, offset, offset + size);
    uint rank = 0;
    for (uint start = offset; ; start = next_level.Next() + 1) {
        const uint pos = start + index;
        rank += AccessLevels(pos);
        if (rank >= target || bit_get(ends, pos))
            return rank == target;
        if (index)
            index -= bitop::range_rank(ends, start, pos - 1);
    }
}

void DAAs::AccessDAA(uint daa_offset, uint daa_size, std::span<uint> offset2id, uint index,
                     std::vector<uint>& result, uint threads, size_t max_values) {
    result.clear();
    if (!max_values)
        return;
    if (!daa_size) {
        result.push_back(offset2id[daa_offset]);
        return;
    }
    char* levels = in_memory_ ? daa_level_end_in_memory_ : daa_level_end_.map_;
    char* ends = in_memory_ ? daa_array_end_in_memory_ : daa_array_end_.map_;
    const uint end = daa_offset + daa_size;
    bitop::One next_level(levels, daa_offset, end);
    uint start = daa_offset, rank = 0;
    while (true) {
        uint pos = start + index;
        // If the first element also ends its level, only this predicate
        // remains. All following deltas are contiguous up to this row's end.
        if (index == 0 && bit_get(levels, pos)) {
            const size_t count = std::min<size_t>(end - pos, max_values - result.size());
            const size_t workers = query_parallel::Workers(threads, count, 32768);
            if (workers == 1) {
                result.reserve(result.size() + count);
                for (uint stop = pos + count; pos < stop; ++pos) {
                    rank += AccessLevels(pos);
                    result.push_back(offset2id[rank]);
                }
                return;
            }
            // Split only the contiguous tail. Each block initially holds
            // local prefix sums of deltas, then receives its global base rank.
            // The caller passes a single worker inside parallel join tasks.
            const size_t prefix = result.size();
            const size_t part = query_parallel::DivideUp(count, workers);
            result.resize(prefix + count);
            std::vector<uint> bases(workers);
            query_parallel::Run(workers, [&](size_t worker) {
                const size_t last = std::min(count, (worker + 1) * part);
                uint sum = 0;
                for (size_t i = worker * part; i < last; ++i) {
                    sum += AccessLevels(pos + i);
                    result[prefix + i] = sum;
                }
                bases[worker] = sum;
            });
            for (auto& base : bases) {
                const uint sum = base;
                base = rank;
                rank += sum;
            }
            query_parallel::Run(workers, [&](size_t worker) {
                const size_t last = std::min(count, (worker + 1) * part);
                for (size_t i = worker * part; i < last; ++i) {
                    auto& value = result[prefix + i];
                    value = offset2id[bases[worker] + value];
                }
            });
            return;
        }
        rank += AccessLevels(pos);
        result.push_back(offset2id[rank]);
        if (result.size() == max_values || bit_get(ends, pos))
            break;
        if (index)
            index -= bitop::range_rank(ends, start, pos - 1);
        start = next_level.Next() + 1;
    }
}

uint DAAs::daa_levels_width() {
    return daa_levels_width_;
}

void DAAs::Close() {
    daa_levels_.CloseMap();
    daa_level_end_.CloseMap();
    daa_array_end_.CloseMap();
}