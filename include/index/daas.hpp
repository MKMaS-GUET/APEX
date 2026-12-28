#ifndef DAAS_HPP
#define DAAS_HPP

#include <memory>
#include <span>
#include <vector>

#include "index/characteristic_set.hpp"
#include "index/predicate_index.hpp"
#include "utils/mmap.hpp"

class DAAs {
   public:
    // Temporary rows for one permutation. Each edge stores its predicate
    // and position in the corresponding sorted predicate index.
    struct Rows {
        using Edge = std::pair<uint, uint>;
        std::vector<uint> offsets;
        std::vector<Edge> edges;

        std::span<Edge> operator[](size_t row) {
            return std::span(edges).subspan(offsets[row], offsets[row + 1] - offsets[row]);
        }
    };

   private:
    bool in_memory_;

    std::string file_path_;

    std::vector<ulong> daa_offsets_;

    uint daa_levels_width_;
    uint offset_width_ = 0;
    MMap<uint> daa_levels_;
    MMap<char> daa_level_end_;
    MMap<char> daa_array_end_;

    uint* daa_levels_in_memory_;
    char* daa_level_end_in_memory_;
    char* daa_array_end_in_memory_;

   public:
    DAAs();
    DAAs(std::string file_path);
    DAAs(std::string file_path, uint daa_levels_width, bool in_memory);

    void Build(Rows& rows);

    std::vector<ulong>& daa_offsets();

    void Load();

    uint AccessLevels(ulong offset);

    void AccessDAA(uint daa_offset, uint daa_size, std::span<uint> offset2id, uint index,
                   std::vector<uint>& result, uint threads = 1, size_t max_values = SIZE_MAX);

    bool ContainsRank(uint daa_offset, uint daa_size, uint index, uint target);

    std::vector<uint>* AccessDAAAllArrays(uint daa_offset, uint daa_size, std::vector<std::span<uint>>& offset2id);

    uint daa_levels_width();
    uint offset_width() const { return offset_width_; }

    void Close();
};

#endif