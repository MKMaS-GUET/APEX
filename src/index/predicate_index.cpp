#include <tbb/parallel_sort.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include <fstream>
#include <numeric>
#include <iostream>

#include "index/predicate_index.hpp"
#include "streamvbyte.h"

void PredicateIndex::Index::Build(const std::vector<std::pair<uint, uint>>& so_pairs) {
    s_set.reserve(so_pairs.size());
    o_set.reserve(so_pairs.size());
    for (const auto& so : so_pairs) {
        s_set.push_back(so.first);
        o_set.push_back(so.second);
    }
    tbb::parallel_sort(s_set.begin(), s_set.end());
    s_set.erase(std::unique(s_set.begin(), s_set.end()), s_set.end());

    s_set.shrink_to_fit();
    tbb::parallel_sort(o_set.begin(), o_set.end());
    o_set.erase(std::unique(o_set.begin(), o_set.end()), o_set.end());
    o_set.shrink_to_fit();
}

PredicateIndex::PredicateIndex() {}

PredicateIndex::PredicateIndex(std::string file_path, uint max_predicate_id, bool in_memory)
    : file_path_(file_path), max_predicate_id_(max_predicate_id) {
    in_memory_ = in_memory;

    predicate_index_mmap_ = MMap<uint>(file_path_ + "predicate_index");

    std::string index_path = file_path_ + "predicate_index_arrays";
    if (compress_predicate_index_)
        predicate_index_arrays_ = MMap<uint8_t>(index_path);
    else
        predicate_index_arrays_no_compress_ = MMap<uint>(index_path);

    ps_sets_ = std::make_unique<Slot[]>(max_predicate_id_);
    po_sets_ = std::make_unique<Slot[]>(max_predicate_id_);

    std::vector<std::pair<uint, uint>> s_sizes, o_sizes;
    for (uint pid = 1; pid <= max_predicate_id_; pid++) {
        s_sizes.push_back({GetSSetSize(pid), pid});
        o_sizes.push_back({GetOSetSize(pid), pid});
    }

    std::sort(s_sizes.begin(), s_sizes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::sort(o_sizes.begin(), o_sizes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    if (!in_memory_) {
        if (true) {
            uint cnt = 0;
            for (auto it = s_sizes.begin(); it != s_sizes.end() && cnt < 5; ++it, cnt++)
                GetSSet(it->second);
            cnt = 0;
            for (auto it = o_sizes.begin(); it != o_sizes.end() && cnt < 5; ++it, cnt++)
                GetOSet(it->second);
        }

    } else {
        for (auto it = s_sizes.begin(); it != s_sizes.end(); ++it)
            GetSSet(it->second);
        for (auto it = o_sizes.begin(); it != o_sizes.end(); ++it)
            GetOSet(it->second);
    }
}

PredicateIndex::PredicateIndex(std::shared_ptr<phmap::flat_hash_map<uint, std::vector<std::pair<uint, uint>>>> pso,
                               std::string file_path,
                               uint max_predicate_id)
    : file_path_(file_path), pso_(pso), max_predicate_id_(max_predicate_id) {}

void PredicateIndex::Build() {
    index_ = std::vector<Index>(max_predicate_id_);
    BuildPredicateIndex();
}

void PredicateIndex::BuildPredicateIndex() {
    const auto& edges = *pso_;
    std::vector<uint> order(max_predicate_id_);
    std::iota(order.begin(), order.end(), 1u);
    std::sort(order.begin(), order.end(), [&](uint a, uint b) { return edges.at(a).size() > edges.at(b).size(); });
    tbb::task_arena(12).execute([&] {
        tbb::parallel_for(size_t(0), order.size(), [&](size_t i) {
            const uint pid = order[i];
            index_[pid - 1].Build(edges.at(pid));
        });
    });
}

void PredicateIndex::StorePredicateIndexNoCompress() {
    ulong predicate_index_arrays_file_size = 0;
    for (uint pid = 1; pid <= max_predicate_id_; pid++) {
        predicate_index_arrays_file_size += ulong(index_[pid - 1].s_set.size() * 4ul);
        predicate_index_arrays_file_size += ulong(index_[pid - 1].o_set.size() * 4ul);
    }
    MMap<uint> predicate_index_mmap = MMap<uint>(file_path_ + "predicate_index", max_predicate_id_ * 2 * 4);
    MMap<uint> predicate_index_arrays =
        MMap<uint>(file_path_ + "predicate_index_arrays", predicate_index_arrays_file_size);

    ulong arrays_file_offset = 0;

    std::vector<uint>* ps_set;
    std::vector<uint>* po_set;
    for (uint pid = 1; pid <= max_predicate_id_; pid++) {
        ps_set = &index_[pid - 1].s_set;
        po_set = &index_[pid - 1].o_set;

        predicate_index_mmap[(pid - 1) * 2] = arrays_file_offset;
        for (auto it = ps_set->begin(); it != ps_set->end(); it++) {
            predicate_index_arrays[arrays_file_offset] = *it;
            arrays_file_offset++;
        }

        predicate_index_mmap[(pid - 1) * 2 + 1] = arrays_file_offset;
        for (auto it = po_set->begin(); it != po_set->end(); it++) {
            predicate_index_arrays[arrays_file_offset] = *it;
            arrays_file_offset++;
        }

    }

    predicate_index_mmap.CloseMap();
    predicate_index_arrays.CloseMap();
}

void PredicateIndex::StorePredicateIndex() {
    MMap<uint> metadata(file_path_ + "predicate_index", max_predicate_id_ * 4ul * sizeof(uint));
    std::ofstream arrays;
    arrays.exceptions(std::ios::failbit | std::ios::badbit);
    arrays.open(file_path_ + "predicate_index_arrays", std::ios::binary);
    std::vector<uint> deltas;
    std::vector<uint8_t> buffer;
    size_t offset = 0;
    auto store = [&](const std::vector<uint>& values) {
        deltas.resize(values.size());
        std::adjacent_difference(values.begin(), values.end(), deltas.begin());
        buffer.resize(streamvbyte_max_compressedbytes(values.size()));
        const auto bytes = streamvbyte_encode(deltas.data(), values.size(), buffer.data());
        if (offset + bytes > UINT_MAX)
            throw std::overflow_error("Predicate arrays exceed the 32-bit index format");
        metadata.Write(offset);
        metadata.Write(values.size());
        arrays.write(reinterpret_cast<const char*>(buffer.data()), bytes);
        offset += bytes;
    };
    for (const auto& entry : index_) {
        store(entry.s_set);
        store(entry.o_set);
    }
    arrays.close();
}

void PredicateIndex::Store() {
    if (compress_predicate_index_)
        StorePredicateIndex();
    else
        StorePredicateIndexNoCompress();
}

std::span<uint>& PredicateIndex::LoadSet(Slot& slot, uint offset, uint length, uint count) {
    std::call_once(slot.once, [&] {
        if (compress_predicate_index_) {
            auto data = std::make_unique_for_overwrite<uint[]>(count);
            // The SIMD decoder may read up to STREAMVBYTE_PADDING past the input.
            const auto* src = predicate_index_arrays_.map_ + offset;
            std::vector<uint8_t> padded;
            if (size_t(offset) + length + STREAMVBYTE_PADDING > predicate_index_arrays_.size_) {
                padded.resize(size_t(length) + STREAMVBYTE_PADDING);
                std::copy_n(src, length, padded.begin());
                src = padded.data();
            }
            streamvbyte_decode(src, data.get(), count);
            for (uint i = 1; i < count; ++i)
                data[i] += data[i - 1];
            slot.data = std::move(data);
            slot.view = {slot.data.get(), count};
        } else {
            slot.view = {predicate_index_arrays_no_compress_.map_ + offset, count};
        }
    });
    return slot.view;
}

std::span<uint>& PredicateIndex::GetSSet(uint pid) {
    const uint base = (pid - 1) * (compress_predicate_index_ ? 4 : 2);
    const uint start = predicate_index_mmap_[base];
    const uint end = predicate_index_mmap_[base + (compress_predicate_index_ ? 2 : 1)];
    return LoadSet(ps_sets_[pid - 1], start, end - start, GetSSetSize(pid));
}

std::span<uint>& PredicateIndex::GetOSet(uint pid) {
    const uint stride = compress_predicate_index_ ? 4 : 2;
    const uint start = predicate_index_mmap_[pid * stride - stride / 2];
    const uint end = pid < max_predicate_id_ ? predicate_index_mmap_[pid * stride]
                     : compress_predicate_index_ ? predicate_index_arrays_.size_
                                                 : predicate_index_arrays_no_compress_.size_ / sizeof(uint);
    return LoadSet(po_sets_[pid - 1], start, end - start, GetOSetSize(pid));
}

uint PredicateIndex::GetSSetSize(uint pid) {
    if (compress_predicate_index_)
        return predicate_index_mmap_[(pid - 1) * 4 + 1];
    return predicate_index_mmap_[pid * 2 - 1] - predicate_index_mmap_[pid * 2 - 2];
}

uint PredicateIndex::GetOSetSize(uint pid) {
    if (compress_predicate_index_)
        return predicate_index_mmap_[pid * 4 - 1];
    const uint end = pid < max_predicate_id_ ? predicate_index_mmap_[pid * 2]
                                             : predicate_index_arrays_no_compress_.size_ / sizeof(uint);
    return end - predicate_index_mmap_[pid * 2 - 1];
}

void PredicateIndex::Close() {
    predicate_index_mmap_.CloseMap();
    if (compress_predicate_index_)
        predicate_index_arrays_.CloseMap();
    else
        predicate_index_arrays_no_compress_.CloseMap();

    ps_sets_.reset();
    po_sets_.reset();
}