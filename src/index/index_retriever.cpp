#include "index/index_retriever.hpp"
#include "index/predicate_index.hpp"
#include "streamvbyte.h"
#include "utils/join_list.hpp"
#include "utils/query_parallel.hpp"
#include "utils/vbyte.hpp"

IndexRetriever::IndexRetriever() {}

IndexRetriever::IndexRetriever(std::string db_name, bool print) : db_path_(db_name) {
    db_dictionary_path_ = db_path_ + "/dictionary/";
    db_index_path_ = db_path_ + "/index/";
    spo_index_path_ = db_index_path_ + "spo/";
    ops_index_path_ = db_index_path_ + "ops/";

    auto beg = std::chrono::high_resolution_clock::now();
    dict_ = Dictionary(db_dictionary_path_, print);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> diff = end - beg;

    max_subject_id_ = dict_.shared_cnt() + dict_.subject_cnt();

    in_memory_ = false;
    predicate_index_ = PredicateIndex(db_index_path_, dict_.predicate_cnt(), in_memory_);

    std::pair<uint, uint> cs_id_width;
    std::pair<uint, uint> daa_offset_width;

    MMap<uint> metadata = MMap<uint>(db_index_path_ + "metadata");
    uint shared_id_size = metadata[0];
    cs_id_width.first = metadata[1];
    cs_id_width.second = metadata[2];
    daa_offset_width.first = metadata[3];
    daa_offset_width.second = metadata[4];
    uint not_shared_cs_id_width = metadata[5];
    uint not_shared_daa_offset_width = metadata[6];
    uint spo_daa_levels_width = metadata[7];
    uint ops_daa_levels_width = metadata[8];
    metadata.CloseMap();

    cs_daa_map_ = CsDaaMap(db_index_path_ + "cs_daa_map", cs_id_width, daa_offset_width, not_shared_cs_id_width,
                           not_shared_daa_offset_width, dict_.shared_cnt(), dict_.subject_cnt(), dict_.object_cnt(),
                           shared_id_size, in_memory_);

    spo_ = DAAs(spo_index_path_, spo_daa_levels_width, in_memory_);
    spo_.Load();
    ops_ = DAAs(ops_index_path_, ops_daa_levels_width, in_memory_);
    ops_.Load();

    subject_characteristic_set_ = CharacteristicSet(db_index_path_ + "s_c_sets", in_memory_);
    subject_characteristic_set_.Load();
    object_characteristic_set_ = CharacteristicSet(db_index_path_ + "o_c_sets", in_memory_);
    object_characteristic_set_.Load();
}

ulong IndexRetriever::FileSize(std::string file_name) {
    std::ifstream file(file_name, std::ios::binary | std::ios::ate);
    ulong size = static_cast<ulong>(file.tellg());
    file.close();
    return size;
}

void IndexRetriever::Close() {
    predicate_index_.Close();
    spo_.Close();
    ops_.Close();
    dict_.Close();
}

const char* IndexRetriever::ID2String(uint id, SPARQLParser::Term::Position pos) {
    return dict_.ID2String(id, pos);
}

uint IndexRetriever::Term2ID(const SPARQLParser::Term& term) {
    return dict_.String2ID(term.value, term.position);
}

// ?s p ?o
std::span<uint> IndexRetriever::GetPreSSet(uint pid) {
    return predicate_index_.GetSSet(pid);
}

// ?s p ?o
std::span<uint> IndexRetriever::GetPreOSet(uint pid) {
    return predicate_index_.GetOSet(pid);
}

// ?s ?p o, s ?p ?o
std::span<uint> IndexRetriever::GetSPreSet(uint sid) {
    if (0 < sid && sid <= max_subject_id_) {
        uint cs_id = cs_daa_map_.ChararisticSetIdOf(sid, CsDaaMap::Permutation::kSPO);
        return subject_characteristic_set_[cs_id];
    }
    return std::span<uint>();
}

// ?s ?p o, s ?p ?o
std::span<uint> IndexRetriever::GetOPreSet(uint oid) {
    if ((0 < oid && oid <= dict_.shared_cnt()) || max_subject_id_ < oid) {
        uint cs_id = cs_daa_map_.ChararisticSetIdOf(oid, CsDaaMap::Permutation::kOPS);
        return object_characteristic_set_[cs_id];
    }
    return std::span<uint>();
}

// s p ?o
std::vector<uint>* IndexRetriever::GetBySP(uint sid, uint pid, uint threads, size_t max_values) {
    auto values = std::make_unique<std::vector<uint>>();
    GetBySP(sid, pid, *values, threads, max_values);
    return values->empty() ? nullptr : values.release();
}

void IndexRetriever::GetBySP(uint sid, uint pid, std::vector<uint>& result, uint threads, size_t max_values) {
    result.clear();
    if (0 < sid && sid <= max_subject_id_) {
        uint cs_id = cs_daa_map_.ChararisticSetIdOf(sid, CsDaaMap::Permutation::kSPO);
        const auto& char_set = subject_characteristic_set_[cs_id];
        auto it = std::lower_bound(char_set.begin(), char_set.end(), pid);

        if (it != char_set.end() && *it == pid) {
            uint index = std::distance(char_set.begin(), it);
            auto [offset, size] = cs_daa_map_.DAAOffsetSizeOf(sid, CsDaaMap::Permutation::kSPO);
            return spo_.AccessDAA(offset, size, predicate_index_.GetOSet(pid), index, result, threads, max_values);
        }
    }
}

// ?s p o
std::vector<uint>* IndexRetriever::GetByOP(uint oid, uint pid, uint threads, size_t max_values) {
    auto values = std::make_unique<std::vector<uint>>();
    GetByOP(oid, pid, *values, threads, max_values);
    return values->empty() ? nullptr : values.release();
}

void IndexRetriever::GetByOP(uint oid, uint pid, std::vector<uint>& result, uint threads, size_t max_values) {
    result.clear();
    if ((0 < oid && oid <= dict_.shared_cnt()) || max_subject_id_ < oid) {
        uint cs_id = cs_daa_map_.ChararisticSetIdOf(oid, CsDaaMap::Permutation::kOPS);
        const auto& char_set = object_characteristic_set_[cs_id];
        auto it = std::lower_bound(char_set.begin(), char_set.end(), pid);

        if (it != char_set.end() && *it == pid) {
            uint index = std::distance(char_set.begin(), it);
            auto [offset, size] = cs_daa_map_.DAAOffsetSizeOf(oid, CsDaaMap::Permutation::kOPS);
            return ops_.AccessDAA(offset, size, predicate_index_.GetSSet(pid), index, result, threads, max_values);
        }
    }
}

std::vector<uint> IndexRetriever::GetSelfLoops(uint pid, uint threads) {
    if (!pid || pid > predicate_cnt())
        return {};
    // Enumerate the smaller projection. Its ordinal is already the target
    // rank in the opposite permutation, even for a large fan-in or fan-out.
    const bool forward = GetOSetSize(pid) <= GetSSetSize(pid);
    const auto domain = forward ? GetPreOSet(pid) : GetPreSSet(pid);
    const size_t n = std::upper_bound(domain.begin(), domain.end(), shared_cnt()) - domain.begin();
    if (!n)
        return {};
    const auto permutation = forward ? CsDaaMap::Permutation::kSPO : CsDaaMap::Permutation::kOPS;
    auto& daa = forward ? spo_ : ops_;
    const size_t workers = query_parallel::Workers(threads, n, 512);
    const size_t part = query_parallel::DivideUp(n, workers);
    std::vector<std::vector<uint>> matches(workers);
    query_parallel::Run(workers, [&](size_t worker) {
        const size_t last = std::min(n, (worker + 1) * part);
        for (size_t rank = worker * part; rank < last; ++rank) {
            const uint id = domain[rank];
            const auto predicates = forward ? GetSPreSet(id) : GetOPreSet(id);
            auto it = std::lower_bound(predicates.begin(), predicates.end(), pid);
            if (it == predicates.end() || *it != pid)
                continue;
            const auto [offset, size] = cs_daa_map_.DAAOffsetSizeOf(id, permutation);
            if (daa.ContainsRank(offset, size, it - predicates.begin(), rank))
                matches[worker].push_back(id);
        }
    });
    if (workers == 1)
        return std::move(matches.front());
    size_t count = 0;
    for (const auto& block : matches)
        count += block.size();
    std::vector<uint> result;
    result.reserve(count);
    for (const auto& block : matches)
        result.insert(result.end(), block.begin(), block.end());
    return result;
}

// s ?p o
std::vector<uint>* IndexRetriever::GetBySO(uint sid, uint oid) {
    auto values = std::make_unique<std::vector<uint>>();
    GetBySO(sid, oid, *values);
    return values->empty() ? nullptr : values.release();
}

void IndexRetriever::GetBySO(uint sid, uint oid, std::vector<uint>& result) {
    result.clear();
    auto subjects = GetSPreSet(sid);
    auto objects = GetOPreSet(oid);
    std::vector<uint> neighbors;
    size_t i = 0, j = 0;
    while (i < subjects.size() && j < objects.size()) {
        if (subjects[i] < objects[j]) {
            ++i;
        } else if (subjects[i] > objects[j]) {
            ++j;
        } else {
            GetBySP(sid, subjects[i], neighbors);
            if (std::binary_search(neighbors.begin(), neighbors.end(), oid))
                result.push_back(subjects[i]);
            ++i;
            ++j;
        }
    }
}

std::vector<uint>* IndexRetriever::GetByS(uint sid) {
    if (0 < sid && sid <= max_subject_id_) {
        uint cs_id = cs_daa_map_.ChararisticSetIdOf(sid, CsDaaMap::Permutation::kSPO);
        const auto& char_set = subject_characteristic_set_[cs_id];
        std::vector<std::span<uint>> offset2id;
        for (auto& pid : char_set)
            offset2id.push_back(predicate_index_.GetOSet(pid));

        auto [offset, size] = cs_daa_map_.DAAOffsetSizeOf(sid, CsDaaMap::Permutation::kSPO);
        std::vector<uint>* result = spo_.AccessDAAAllArrays(offset, size, offset2id);
        std::sort(result->begin(), result->end());
        auto it = std::unique(result->begin(), result->end());
        result->erase(it, result->end());
        return result;
    }
    return nullptr;
}

std::vector<uint>* IndexRetriever::GetByO(uint oid) {
    if ((0 < oid && oid <= dict_.shared_cnt()) || max_subject_id_ < oid) {
        uint cs_id = cs_daa_map_.ChararisticSetIdOf(oid, CsDaaMap::Permutation::kOPS);
        const auto& char_set = object_characteristic_set_[cs_id];
        std::vector<std::span<uint>> offset2id;
        for (auto& pid : char_set)
            offset2id.push_back(predicate_index_.GetSSet(pid));

        auto [offset, size] = cs_daa_map_.DAAOffsetSizeOf(oid, CsDaaMap::Permutation::kOPS);
        std::vector<uint>* result = ops_.AccessDAAAllArrays(offset, size, offset2id);
        std::sort(result->begin(), result->end());
        auto it = std::unique(result->begin(), result->end());
        result->erase(it, result->end());
        return result;
    }
    return nullptr;
}

uint IndexRetriever::GetSSetSize(uint pid) {
    return predicate_index_.GetSSetSize(pid);
}

uint IndexRetriever::GetOSetSize(uint pid) {
    return predicate_index_.GetOSetSize(pid);
}

uint IndexRetriever::GetBySSize(uint sid) {
    if (sid <= max_subject_id_)
        return cs_daa_map_.DAAOffsetSizeOf(sid, CsDaaMap::Permutation::kSPO).second;
    return 0;
}

uint IndexRetriever::GetByOSize(uint oid) {
    if ((0 < oid && oid <= dict_.shared_cnt()) || max_subject_id_ < oid)
        return cs_daa_map_.DAAOffsetSizeOf(oid, CsDaaMap::Permutation::kOPS).second;
    return 0;
}

uint IndexRetriever::subject_cnt() {
    return dict_.subject_cnt();
}

uint IndexRetriever::predicate_cnt() {
    return dict_.predicate_cnt();
}

uint IndexRetriever::object_cnt() {
    return dict_.object_cnt();
}

uint IndexRetriever::shared_cnt() {
    return dict_.shared_cnt();
}

uint IndexRetriever::triple_cnt() {
    return dict_.triple_cnt();
}
