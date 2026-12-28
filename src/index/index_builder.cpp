#include "index/index_builder.hpp"
#include "dictionary/dictionary_builder.hpp"
#include "index/characteristic_set.hpp"
#include "index/cs_daa_map.hpp"
#include "index/daas.hpp"
#include "streamvbyte.h"
#include <numeric>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>
#include "utils/mmap.hpp"
#include "utils/vbyte.hpp"

IndexBuilder::IndexBuilder(std::string db_name, std::string data_file, std::string archive_dir) {
    db_name_ = std::move(db_name);
    data_file_ = std::move(data_file);
    const fs::path db_root = (db_name_.find('/') != std::string::npos)
                                 ? fs::path(db_name_)
                                 : (fs::path(archive_dir) / db_name_);
    db_index_path_ = (db_root / "index").string() + "/";
    spo_index_path_ = db_index_path_ + "spo/";
    ops_index_path_ = db_index_path_ + "ops/";
    db_dictionary_path_ = (db_root / "dictionary").string() + "/";

    fs::path db_path = db_index_path_;
    if (!fs::exists(db_path))
        fs::create_directories(db_path);
    fs::path spo_path = spo_index_path_;
    if (!fs::exists(spo_path))
        fs::create_directories(spo_path);
    fs::path ops_path = ops_index_path_;
    if (!fs::exists(ops_path))
        fs::create_directories(ops_path);
    fs::path dict_path = db_dictionary_path_;
    if (!fs::exists(dict_path))
        fs::create_directories(dict_path);

    pso_ = std::make_shared<hash_map<uint, std::vector<std::pair<uint, uint>>>>();
}

void IndexBuilder::BuildCharacteristicSet(DAAs::Rows& rows, std::vector<uint>& ids, Permutation permutation) {
    CharacteristicSet::Trie trie;
    std::vector<std::pair<uint8_t*, uint>> compressed;
    std::vector<uint> lengths;
    std::vector<uint> predicates;
    // Many entities share short identical predicate sets. Verify the entire
    // key on a cache hit, so collisions only cause another trie lookup.
    struct Recent {
        std::vector<uint> key;
        uint id = 0;
    };
    std::vector<Recent> cache(1 << 16);
    ids.resize(rows.offsets.size() - 1);
    for (size_t row = 0; row < ids.size(); ++row) {
        predicates.clear();
        for (const auto& [pid, rank] : rows[row]) {
            if (predicates.empty() || predicates.back() != pid)
                predicates.push_back(pid);
        }
        size_t hash = 0;
        for (uint pid : predicates)
            hash = hash * 65599 + pid;
        auto& recent = cache[hash % cache.size()];
        if (recent.id && recent.key == predicates) {
            ids[row] = recent.id;
            continue;
        }
        ids[row] = trie.Insert(predicates);
        recent.key = predicates;
        recent.id = ids[row];
        if (ids[row] > compressed.size()) {
            std::adjacent_difference(predicates.begin(), predicates.end(), predicates.begin());
            compressed.push_back(Compress(predicates.data(), predicates.size()));
            lengths.push_back(predicates.size());
        }
    }
    const auto name = permutation == Permutation::kSPO ? "s_c_sets" : "o_c_sets";
    CharacteristicSet(db_index_path_ + name, false).Build(compressed, lengths);
    for (auto& entry : compressed)
        delete[] entry.first;
}

DAAs::Rows IndexBuilder::BuildEntitySets(PredicateIndex& predicate_index, Permutation permutation) {
    const bool spo = permutation == Permutation::kSPO;
    const uint shared = dict_.shared_cnt();
    const uint subjects = dict_.subject_cnt();
    const uint entities = shared + (spo ? subjects : dict_.object_cnt());
    auto row = [&](uint s, uint o) {
        return (spo ? s : (o > shared ? o - subjects : o)) - 1;
    };

    DAAs::Rows rows;
    rows.offsets.resize(size_t(entities) + 1);
    for (const auto& [pid, edges] : *pso_)
        for (const auto& [s, o] : edges)
            ++rows.offsets[row(s, o)];
    std::partial_sum(rows.offsets.begin(), rows.offsets.end(), rows.offsets.begin());
    rows.edges.resize(rows.offsets.back());

    // Fill backwards from inclusive ends. Each cursor becomes the row's start.
    // Only neighbors in the current predicate are looked up, so one scratch
    // rank array suffices for every predicate without clearing it between uses.
    auto ranks = std::make_unique_for_overwrite<uint[]>(size_t(dict_.max_id()) + 1);
    for (uint pid = dict_.predicate_cnt(); pid > 0; --pid) {
        auto& index = predicate_index.index_[pid - 1];
        auto& neighbors = spo ? index.o_set : index.s_set;
        for (uint i = 0; i < neighbors.size(); ++i)
            ranks[neighbors[i]] = i;
        std::vector<uint>().swap(neighbors);
        auto& edges = pso_->at(pid);
        for (auto it = edges.rbegin(); it != edges.rend(); ++it) {
            const auto [s, o] = *it;
            rows.edges[--rows.offsets[row(s, o)]] = {pid, ranks[spo ? o : s]};
        }
        if (!spo)
            std::vector<std::pair<uint, uint>>().swap(edges);
    }
    ranks.reset();
    tbb::task_arena(12).execute([&] {
        tbb::parallel_for(tbb::blocked_range<size_t>(0, entities, 4096), [&](auto range) {
            for (size_t i = range.begin(); i != range.end(); ++i) {
                auto edges = rows[i];
                if (!std::is_sorted(edges.begin(), edges.end()))
                    std::sort(edges.begin(), edges.end());
            }
        });
    });
    return rows;
}

bool IndexBuilder::Build() {
    std::cout << "Indexing ..." << std::endl;

    auto beg = std::chrono::high_resolution_clock::now();
    DictionaryBuilder dict_builder = DictionaryBuilder(db_dictionary_path_, data_file_);
    dict_builder.Build(*pso_);
    dict_ = Dictionary(db_dictionary_path_, false);
    dict_.Close();
    malloc_trim(0);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> diff = end - beg;
    std::cout << "build dictionary takes " << diff.count() << " ms." << std::endl;

    beg = std::chrono::high_resolution_clock::now();
    PredicateIndex predicate_index = PredicateIndex(pso_, db_index_path_, dict_.predicate_cnt());
    predicate_index.Build();
    predicate_index.Store();
    end = std::chrono::high_resolution_clock::now();
    diff = end - beg;
    std::cout << "build predicate index takes " << diff.count() << " ms." << std::endl;

    std::vector<uint> subject_cs_id, object_cs_id;
    DAAs spo_daas(spo_index_path_), ops_daas(ops_index_path_);
    auto build = [&](Permutation permutation, std::vector<uint>& ids, DAAs& daas) {
        auto start = std::chrono::high_resolution_clock::now();
        auto rows = BuildEntitySets(predicate_index, permutation);
        BuildCharacteristicSet(rows, ids, permutation);
        daas.Build(rows);
        auto done = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> elapsed = done - start;
        std::cout << "build " << (permutation == Permutation::kSPO ? "SPO" : "OPS") << " index takes "
                  << elapsed.count() << " ms." << std::endl;
    };
    build(Permutation::kSPO, subject_cs_id, spo_daas);
    build(Permutation::kOPS, object_cs_id, ops_daas);

    std::pair<std::vector<uint>&, std::vector<ulong>&> spo_map = {subject_cs_id, spo_daas.daa_offsets()};
    std::pair<std::vector<uint>&, std::vector<ulong>&> ops_map = {object_cs_id, ops_daas.daa_offsets()};

    beg = std::chrono::high_resolution_clock::now();
    CsDaaMap cs_daa_map = CsDaaMap(db_index_path_);
    cs_daa_map.Build(spo_map, ops_map, {spo_daas.offset_width(), ops_daas.offset_width()});
    end = std::chrono::high_resolution_clock::now();
    diff = end - beg;
    std::cout << "build cs daa map takes " << diff.count() << " ms." << std::endl;

    std::pair<uint, uint> cs_id_width = cs_daa_map.cs_id_width();
    std::pair<uint, uint> daa_offset_width = cs_daa_map.daa_offset_width();

    MMap<uint> metadata = MMap<uint>(db_index_path_ + "metadata", 9 * 4);
    metadata[0] = cs_daa_map.shared_id_size();
    metadata[1] = cs_id_width.first;
    metadata[2] = cs_id_width.second;
    metadata[3] = daa_offset_width.first;
    metadata[4] = daa_offset_width.second;
    metadata[5] = cs_daa_map.not_shared_cs_id_width();
    metadata[6] = cs_daa_map.not_shared_daa_offset_width();
    metadata[7] = spo_daas.daa_levels_width();
    metadata[8] = ops_daas.daa_levels_width();
    metadata.CloseMap();

    return true;
}