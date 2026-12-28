#include "dictionary/dictionary_builder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <climits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>
#include <tbb/task_arena.h>

#include "utils/mmap.hpp"
#include "utils/vbyte.hpp"

namespace {
using View = std::string_view;
enum Role : uint8_t { Subject = 1, Object = 2, Shared = Subject | Object };

// Each distinct term is copied once. Views stay valid when a block fills up.
// Block order is temporary ID order, so saving needs no per-term pointers.
class Terms {
    struct Block {
        std::unique_ptr<char[]> data;
        size_t used = 0;
        size_t capacity;
    };
    std::vector<Block> blocks_;

   public:
    std::vector<uint8_t> roles;

    View Append(View term) {
        if (roles.size() == UINT_MAX)
            throw std::overflow_error("Too many RDF terms for 32-bit IDs");
        if (blocks_.empty() || blocks_.back().capacity - blocks_.back().used <= term.size()) {
            const auto size = std::max<size_t>(1 << 20, term.size() + 1);
            blocks_.push_back({std::make_unique_for_overwrite<char[]>(size), 0, size});
        }
        auto& block = blocks_.back();
        char* dest = block.data.get() + block.used;
        std::memcpy(dest, term.data(), term.size());
        dest[term.size()] = '\n';
        block.used += term.size() + 1;
        roles.push_back(0);
        return {dest, term.size()};
    }

    template <class F>
    void Drain(F visit) {
        size_t id = 0;
        for (auto& block : blocks_) {
            View remaining(block.data.get(), block.used);
            while (!remaining.empty()) {
                const size_t length = remaining.find('\n');
                visit(id++, remaining.substr(0, length));
                remaining.remove_prefix(length + 1);
            }
            block.data.reset();
        }
    }
};

View TakeToken(View& line) {
    size_t end = 0;
    while (end < line.size() && line[end] != ' ' && line[end] != '\t')
        ++end;
    if (end == line.size())
        throw std::runtime_error("Missing N-Triples field");
    const View token = line.substr(0, end);
    line.remove_prefix(end);
    while (!line.empty() && (line.front() == ' ' || line.front() == '\t'))
        line.remove_prefix(1);
    return token;
}

size_t Scan(const std::string& path, Terms& terms, std::ofstream& predicates, DictionaryBuilder::Triples& pso) {
    std::vector<char> buffer(1 << 20);
    std::ifstream input;
    input.rdbuf()->pubsetbuf(buffer.data(), buffer.size());
    input.open(path);
    if (!input)
        throw std::runtime_error("Cannot open " + path);
    // Sharding limits the transient memory needed to grow a large hash table.
    phmap::parallel_flat_hash_map<View, uint, std::hash<View>, std::equal_to<View>,
                                  std::allocator<std::pair<const View, uint>>, 8> ids;
    phmap::flat_hash_map<std::string, uint> pids;
    auto lookup = [&](View key, Role role) {
        auto it = ids.lazy_emplace(key, [&](const auto& insert) {
            const uint id = terms.roles.size();
            insert(terms.Append(key), id);
        });
        terms.roles[it->second] |= role;
        return it;
    };

    size_t count = 0;
    std::string line;
    View previous;
    uint sid = 0;
    uint next_pid = 1;
    while (std::getline(input, line)) {
        View fields(line);
        const size_t start = fields.find_first_not_of(" \t\r");
        if (start == View::npos || fields[start] == '#')
            continue;
        fields.remove_prefix(start);
        const View subject = TakeToken(fields);
        const View predicate = TakeToken(fields);
        const size_t dot = fields.find_last_not_of(" \t\r");
        if (dot == View::npos || fields[dot] != '.' || dot == 0)
            throw std::runtime_error("Missing N-Triples terminator after " + std::to_string(count) + " triples");
        const View object = fields.substr(0, fields.find_last_not_of(" \t", dot - 1) + 1);
        if (object.empty())
            throw std::runtime_error("Empty N-Triples object");
        if (subject != previous) {
            auto it = lookup(subject, Subject);
            previous = it->first;
            sid = it->second;
        }
        const uint oid = lookup(object, Object)->second;
        auto it = pids.lazy_emplace(predicate, [&](const auto& insert) {
            const uint pid = next_pid++;
            insert(std::string(predicate), pid);
            predicates << predicate << '\n';
        });
        pso[it->second].emplace_back(sid, oid);
        if (++count % 10000000 == 0)
            std::cout << count << " triples, " << terms.roles.size() << " distinct nodes" << std::endl;
    }
    if (input.bad() || !count)
        throw std::runtime_error("Empty or unreadable RDF input");
    return count;
}

struct Partition {
    std::string path;
    std::ofstream nodes;
    std::vector<std::pair<size_t, uint>> hashes;
    std::vector<ulong> ends;

    void Open(const std::string& directory, size_t count) {
        path = directory + "/";
        std::filesystem::create_directories(path);
        nodes.exceptions(std::ios::failbit | std::ios::badbit);
        nodes.open(path + "nodes", std::ios::binary);
        hashes.reserve(count);
        ends.reserve(count);
    }

    uint Write(View term) {
        nodes.write(term.data(), term.size() + 1);  // includes the block's newline
        ends.push_back((ends.empty() ? 0 : ends.back()) + term.size() + 1);
        const uint id = ends.size();
        hashes.emplace_back(std::hash<View>{}(term), id);
        return id;
    }

    uint Finish() {
        nodes.close();
        tbb::parallel_sort(hashes.begin(), hashes.end());
        const size_t count = hashes.size();
        // The reader expects all 64-bit hashes followed by the 32-bit local IDs.
        MMap<uint> file(path + "hash2id", std::max<size_t>(1, count * (sizeof(size_t) + sizeof(uint))));
        auto* keys = reinterpret_cast<size_t*>(file.map_);
        for (size_t i = 0; i < count; ++i) {
            if (i && hashes[i - 1].first == hashes[i].first)
                throw std::runtime_error("Hash collision in dictionary " + path);
            keys[i] = hashes[i].first;
            file[2 * count + i] = hashes[i].second;
        }
        file.CloseMap();
        decltype(hashes)().swap(hashes);
        const bool wide = count && ends.back() >= UINT_MAX;
        if (count > UINT_MAX / (wide ? 2 : 1))
            throw std::overflow_error("Too many dictionary offsets");
        std::vector<uint> offsets;
        offsets.reserve(count * (wide ? 2 : 1));
        for (const auto end : ends) {
            if (wide)
                offsets.push_back(end >> 32);
            offsets.push_back(end);
        }
        decltype(ends)().swap(ends);
        CompressAndSave(offsets.data(), offsets.size(), path + "id2offset");
        return wide ? 64 : 32;
    }
};
}  // namespace

void DictionaryBuilder::Build(Triples& pso) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    Terms terms;
    std::ofstream predicates;
    predicates.exceptions(std::ios::failbit | std::ios::badbit);
    predicates.open(dict_path_ + "/predicates");
    const auto triples = Scan(file_path_, terms, predicates, pso);
    predicates.close();
    if (triples > UINT_MAX)
        throw std::overflow_error("Too many triples for 32-bit row offsets");
    const auto scanned = Clock::now();
    std::cout << triples << " triples scanned in " << std::chrono::duration<double>(scanned - start).count()
              << " s" << std::endl;

    std::array<size_t, 4> counts{};
    for (auto role : terms.roles)
        ++counts[role];
    MMap<ulong> metadata(dict_path_ + "/menagement_data", 8 * sizeof(ulong));
    metadata[0] = counts[Subject];
    metadata[1] = pso.size();
    metadata[2] = counts[Object];
    metadata[3] = counts[Shared];
    metadata[7] = triples;
    Partition partitions[4];
    partitions[Subject].Open(dict_path_ + "/subjects", counts[Subject]);
    partitions[Object].Open(dict_path_ + "/objects", counts[Object]);
    partitions[Shared].Open(dict_path_ + "/shared", counts[Shared]);
    const size_t bases[] = {0, counts[Shared], counts[Shared] + counts[Subject], 0};
    auto final_ids = std::make_unique_for_overwrite<uint[]>(terms.roles.size());
    terms.Drain([&](size_t id, View term) {
        const auto role = terms.roles[id];
        final_ids[id] = bases[role] + partitions[role].Write(term);
    });
    std::vector<uint8_t>().swap(terms.roles);

    tbb::task_arena(12).execute([&] {
        for (uint role = Subject; role <= Shared; ++role)
            metadata[role + 3] = partitions[role].Finish();
        for (auto& [pid, edges] : pso) {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, edges.size(), 65536), [&](auto range) {
                for (size_t i = range.begin(); i != range.end(); ++i) {
                    auto& [s, o] = edges[i];
                    s = final_ids[s];
                    o = final_ids[o];
                }
            });
            edges.shrink_to_fit();
        }
    });
}
