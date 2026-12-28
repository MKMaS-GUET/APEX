#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>

#include "index/cs_daa_map.hpp"
#include "utils/bit_operations.hpp"

CsDaaMap::CsDaaMap(std::string file_path) : file_path_(file_path) {
    cs_id_width_ = std::pair<uint, uint>(0, 0);
    daa_offset_width_ = std::pair<uint, uint>(0, 0);
}

CsDaaMap::CsDaaMap(std::string file_path,
                   std::pair<uint, uint> cs_id_width,
                   std::pair<uint, uint> daa_offset_width,
                   uint not_shared_cs_id_width,
                   uint not_shared_daa_offset_width,
                   uint shared_cnt,
                   uint subject_cnt,
                   uint object_cnt,
                   uint shared_id_size,
                   bool in_memory)
    : in_memory_(in_memory),
      file_path_(file_path),
      cs_id_width_(cs_id_width),
      daa_offset_width_(daa_offset_width),
      not_shared_cs_id_width_(not_shared_cs_id_width),
      not_shared_daa_offset_width_(not_shared_daa_offset_width),
      shared_cnt_(shared_cnt),
      subject_cnt_(subject_cnt),
      object_cnt_(object_cnt),
      shared_id_size_(shared_id_size) {
    cs_daa_map_ = MMap<uint>(file_path_);
    if (in_memory_) {
        uint uint_cnt = (cs_daa_map_.size_ + 3) / 4;
        cs_daa_map_in_memory_ = new uint[uint_cnt];
        for (uint i = 0; i < uint_cnt; i++)
            cs_daa_map_in_memory_[i] = cs_daa_map_[i];
    }

    shared_width_ = cs_id_width_.first + daa_offset_width_.first + cs_id_width_.second + daa_offset_width_.second;
    not_shared_width_ = not_shared_cs_id_width + not_shared_daa_offset_width;
}

void CsDaaMap::Build(std::pair<std::vector<uint>&, std::vector<ulong>&> spo_map,
                     std::pair<std::vector<uint>&, std::vector<ulong>&> ops_map,
                     std::pair<uint, uint> offset_widths) {
    cs_id_width_.first = std::bit_width(*std::max_element(spo_map.first.begin(), spo_map.first.end()));
    cs_id_width_.second = std::bit_width(*std::max_element(ops_map.first.begin(), ops_map.first.end()));
    daa_offset_width_ = offset_widths;

    shared_id_size_ = spo_map.first.size();
    not_shared_cs_id_width_ = cs_id_width_.second;
    not_shared_daa_offset_width_ = daa_offset_width_.second;
    if (ops_map.first.size() < shared_id_size_) {
        shared_id_size_ = ops_map.first.size();
        not_shared_cs_id_width_ = cs_id_width_.first;
        not_shared_daa_offset_width_ = daa_offset_width_.first;
    }
    ulong not_shared_size = std::abs(static_cast<int>(spo_map.first.size() - ops_map.first.size()));
    uint not_shared_width = not_shared_cs_id_width_ + not_shared_daa_offset_width_;

    ulong spo_width = ulong(cs_id_width_.first + daa_offset_width_.first);
    ulong ops_width = ulong(cs_id_width_.second + daa_offset_width_.second);
    ulong file_size = (shared_id_size_ * (spo_width + ops_width) + not_shared_size * not_shared_width + 7ul) / 8ul;

    cs_daa_map_ = MMap<uint>(file_path_ + "cs_daa_map", file_size);

    bitop::WordWriter writer(cs_daa_map_);
    for (size_t i = 0; i < shared_id_size_; ++i) {
        writer.Append(spo_map.first[i], cs_id_width_.first);
        writer.Append(spo_map.second[i], daa_offset_width_.first);
        writer.Append(ops_map.first[i], cs_id_width_.second);
        writer.Append(ops_map.second[i], daa_offset_width_.second);
    }
    const auto& larger = spo_map.first.size() > ops_map.first.size() ? spo_map : ops_map;
    for (size_t i = shared_id_size_; i < larger.first.size(); ++i) {
        writer.Append(larger.first[i], not_shared_cs_id_width_);
        writer.Append(larger.second[i], not_shared_daa_offset_width_);
    }
    writer.Finish();
    cs_daa_map_.CloseMap();
}

uint CsDaaMap::ChararisticSetIdOf(uint id, Permutation permutation) {
    if (permutation == Permutation::kOPS && id > shared_cnt_)
        id -= subject_cnt_;

    ulong bit_start = 0;
    uint access_width = 0;
    if (id <= shared_id_size_) {
        if (permutation == Permutation::kSPO) {
            bit_start = (ulong(id) - 1) * shared_width_;
            access_width = cs_id_width_.first;
        }
        if (permutation == Permutation::kOPS) {
            bit_start = (ulong(id) - 1) * shared_width_ + (cs_id_width_.first + daa_offset_width_.first);
            access_width = cs_id_width_.second;
        }
    } else {
        bit_start = shared_id_size_ * shared_width_ + (ulong(id) - shared_id_size_ - 1) * not_shared_width_;
        access_width = not_shared_cs_id_width_;
    }

    if (in_memory_)
        return bitop::AccessBitSequence(cs_daa_map_in_memory_, bit_start, access_width);
    return bitop::AccessBitSequence(cs_daa_map_, bit_start, access_width);
}

uint CsDaaMap::DAAOffsetOf(uint id, Permutation permutation) {

    ulong bit_start = 0;
    uint access_width = 0;
    if (id <= shared_id_size_) {
        if (permutation == Permutation::kSPO) {
            bit_start = (ulong(id) - 1) * shared_width_ + cs_id_width_.first;
            access_width = daa_offset_width_.first;
        }
        if (permutation == Permutation::kOPS) {
            bit_start =
                (ulong(id) - 1) * shared_width_ + (cs_id_width_.first + daa_offset_width_.first) + cs_id_width_.second;
            access_width = daa_offset_width_.second;
        }
    } else {
        bit_start = shared_id_size_ * shared_width_ + (ulong(id) - shared_id_size_ - 1) * not_shared_width_ +
                    not_shared_cs_id_width_;
        access_width = not_shared_daa_offset_width_;
    }

    if (in_memory_)
        return bitop::AccessBitSequence(cs_daa_map_in_memory_, bit_start, access_width);
    return bitop::AccessBitSequence(cs_daa_map_, bit_start, access_width);
}

std::pair<uint, uint> CsDaaMap::DAAOffsetSizeOf(uint id, Permutation permutation) {
    // Scan previous offsets in the dense OPS domain, skipping the subject-only ID gap.
    if (permutation == Permutation::kOPS && id > shared_cnt_)
        id -= subject_cnt_;
    uint end = DAAOffsetOf(id, permutation);
    uint daa_offset_width = (permutation == Permutation::kSPO) ? daa_offset_width_.first : daa_offset_width_.second;

    const uint high_bit_mask = 1u << (daa_offset_width - 1);

    if ((end & high_bit_mask) != 0) {
        end &= ~high_bit_mask;  // 清除标志位
        return {end, 0};
    }

    if (id == 1)
        return {0, end};

    uint daa_offset = 0;
    for (uint i = 1; i < id; ++i) {
        daa_offset = DAAOffsetOf(id - i, permutation);

        if ((daa_offset & high_bit_mask) == 0)
            break;

        if (id - i == 1) {
            daa_offset = 0;
            break;
        }
    }

    return {daa_offset, end - daa_offset};
}

uint CsDaaMap::shared_id_size() {
    return shared_id_size_;
}

std::pair<uint, uint> CsDaaMap::cs_id_width() {
    return cs_id_width_;
}

std::pair<uint, uint> CsDaaMap::daa_offset_width() {
    return daa_offset_width_;
}

uint CsDaaMap::not_shared_cs_id_width() {
    return not_shared_cs_id_width_;
}

uint CsDaaMap::not_shared_daa_offset_width() {
    return not_shared_daa_offset_width_;
}
