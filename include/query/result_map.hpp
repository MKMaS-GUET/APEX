#ifndef RESULT_MAP_HPP
#define RESULT_MAP_HPP

#include <parallel_hashmap/phmap.h>
#include <sys/types.h>

#include <algorithm>
#include <span>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

struct VectorHash {
    size_t operator()(const std::vector<uint>& key) const {
        size_t seed = 0;
        for (uint id : key)
            seed ^= phmap::Hash<uint>{}(id) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return seed;
    }
};

// VI-C. All workers may contribute to a filter. It is published only after
// the join barrier. Positive tests still require the exact CPG lookup.
class SourceFilter {
    std::vector<uint64_t> words_;
    std::atomic<uint64_t>* rejected_;

    static uint64_t Hash(uint value) {
        uint64_t x = uint64_t(value) + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static uint64_t Mask(uint64_t hash) {
        return (1ULL << (hash & 63)) | (1ULL << ((hash >> 6) & 63)) | (1ULL << ((hash >> 12) & 63));
    }

   public:
    explicit SourceFilter(size_t rows, std::atomic<uint64_t>* rejected = nullptr)
        : words_(std::bit_ceil((rows + 7) / 8)), rejected_(rejected) {}

    void Insert(uint value) {
        const uint64_t hash = Hash(value);
        auto& word = words_[(hash >> 18) & (words_.size() - 1)];
        std::atomic_ref<uint64_t>(word).fetch_or(Mask(hash), std::memory_order_relaxed);
    }

    bool MayContain(uint value) const {
        const uint64_t hash = Hash(value);
        const uint64_t word = words_[(hash >> 18) & (words_.size() - 1)];
        const bool valid = (word & Mask(hash)) == Mask(hash);
        if (!valid && rejected_)
            rejected_->fetch_add(1, std::memory_order_relaxed);
        return valid;
    }

    size_t Bytes() const { return sizeof(*this) + words_.capacity() * sizeof(uint64_t); }
};

// Append-only pages give stable list addresses without one allocation per key.
// Pages belong to a single worker. Only published lists are traversed.
class ResultMap {
    using List = std::vector<uint>;
    struct alignas(64) Arena {
        std::vector<std::unique_ptr<uint[]>> pages;
        uint* next = nullptr;
        size_t left = 0, capacity = 0;
        const uint* Append(std::span<const uint> values) {
            if (left < values.size()) {
                const size_t count = std::max(values.size(), std::clamp<size_t>(capacity, 256, 16384));
                pages.push_back(std::make_unique_for_overwrite<uint[]>(count));
                next = pages.back().get();
                left = count;
                capacity += count;
            }
            auto* start = next;
            next = std::copy(values.begin(), values.end(), next);
            left -= values.size();
            return start;
        }
    };
    struct Entry {
        const uint* data = nullptr;
        uint length = 0;
        uint singleton = 0;
        void Assign(std::span<const uint> values, Arena& arena) {
            assert(!values.empty() && values.size() <= UINT32_MAX);
            length = values.size();
            if (length == 1)
                singleton = values.front();
            else
                data = arena.Append(values);
        }
        std::span<const uint> View() const {
            return {length == 1 ? &singleton : data, length};
        }
    };
    template<class Key, class Hash = phmap::Hash<Key>>
    using Table = phmap::parallel_flat_hash_map<Key, Entry, Hash, std::equal_to<Key>,
                                               std::allocator<std::pair<const Key, Entry>>, 7, std::mutex>;
    using ShortTable = Table<uint64_t>;
    using LongTable = Table<List, VectorHash>;

    size_t width_ = 0;
    std::unique_ptr<ShortTable> compact_;
    std::unique_ptr<LongTable> general_;
    std::vector<Arena> arenas_;
    std::vector<Entry> direct_;
    // Root ordinals are relative to the original, unfiltered batch.
    std::span<const uint> root_keys_;
    size_t root_begin_ = 0;
    uint base_ = 0;
    size_t occupied_ = 0;
    List owned_root_;
    std::span<const uint> root_;
    std::unique_ptr<SourceFilter> filter_;
    std::unique_ptr<List> domain_;

    static uint64_t Pack(const List& key) {
        return key.size() == 1 ? key[0] : (uint64_t(key[0]) << 32) | key[1];
    }

   public:
    // Use direct slots only when the binding generator guarantees distinct
    // keys. The full-prefix ablation can repeat a key even for one parent.
    void Prepare(size_t width, size_t workers, size_t rows, std::span<const uint> root_keys = {},
                 size_t root_begin = 0, std::span<const uint> domain = {}) {
        assert(size() == 0 && width);
        width_ = width;
        arenas_.resize(workers);
        if (width == 1 && !root_keys.empty() && root_keys.size() <= 2 * rows) {
            root_keys_ = root_keys;
            root_begin_ = root_begin;
            direct_.resize(root_keys.size());
        } else if (width == 1 && !domain.empty()) {
            auto [lo, hi] = std::minmax_element(domain.begin(), domain.end());
            const size_t range = size_t(*hi) - *lo + 1;
            if (range <= 2 * rows) {
                base_ = *lo;
                direct_.resize(range);
            }
        }
        if (direct_.empty()) {
            if (width <= 2)
                compact_ = std::make_unique<ShortTable>();
            else
                general_ = std::make_unique<LongTable>();
        }
    }

    void SetRoot(List values) {
        assert(width_ == 0);
        owned_root_ = std::move(values);
        root_ = owned_root_;
    }

    // When LFJ has a single list the index or the preprocessor already owns
    // its exact result. Both outlive the entire CPG, including all batches.
    void BorrowRoot(std::span<const uint> values) {
        assert(width_ == 0 && owned_root_.empty());
        root_ = values;
    }

    bool Insert(const List& key, std::span<const uint> values, size_t worker, size_t ordinal) {
        assert(key.size() == width_ && !values.empty());
        auto& arena = arenas_[worker];
        if (!direct_.empty()) {
            const size_t index = root_keys_.empty() ? key[0] - base_ : ordinal;
            assert(index < direct_.size() && !direct_[index].length);
            assert(root_keys_.empty() || root_keys_[index] == key[0]);
            direct_[index].Assign(values, arena);
            return true;
        }
        // Construct the payload only for the winning insertion. The map may
        // rehash while other workers run, so never retain an iterator here.
        auto store = [&](auto& table, const auto& k) {
            return table.lazy_emplace_l(k, [](auto&) {}, [&](const auto& construct) {
                Entry entry;
                entry.Assign(values, arena);
                construct(k, entry);
            });
        };
        return compact_ ? store(*compact_, Pack(key)) : store(*general_, key);
    }

    void Finalize(size_t entries) {
        occupied_ = entries;
        // Failed intersections can make a previously dense input very sparse.
        if (!direct_.empty() && entries < direct_.size() / 8) {
            compact_ = std::make_unique<ShortTable>();
            compact_->reserve(entries);
            for (size_t i = 0; i < direct_.size(); ++i) {
                if (direct_[i].length)
                    compact_->try_emplace(root_keys_.empty() ? uint(base_ + i) : root_keys_[i], direct_[i]);
            }
            std::vector<Entry>().swap(direct_);
            root_keys_ = {};
        }
    }

    // Algorithm 2. The optional root position is carried by DFS, never
    // inferred from a filtered row number.
    std::span<const uint> Lookup(const List& key, size_t root_position = SIZE_MAX) const {
        assert(key.size() == width_);
        if (!width_)
            return root_;
        if (!direct_.empty()) {
            size_t index;
            if (root_keys_.empty()) {
                if (key[0] < base_)
                    return {};
                index = key[0] - base_;
            } else {
                index = root_position == SIZE_MAX
                    ? size_t(std::lower_bound(root_keys_.begin(), root_keys_.end(), key[0]) - root_keys_.begin())
                    : root_position - root_begin_;
                if (index >= root_keys_.size() || root_keys_[index] != key[0])
                    return {};
            }
            return index < direct_.size() ? direct_[index].View() : std::span<const uint>{};
        }
        std::span<const uint> result;
        auto read = [&](const auto& entry) { result = entry.second.View(); };
        if (compact_)
            compact_->if_contains_unsafe(Pack(key), read);
        else
            general_->if_contains_unsafe(key, read);
        return result;
    }

    template<class F>
    void ForEachList(F visit) const {
        if (compact_) {
            for (const auto& entry : *compact_)
                visit(entry.second.View());
        } else if (general_) {
            for (const auto& entry : *general_)
                visit(entry.second.View());
        } else if (!direct_.empty()) {
            for (const auto& entry : direct_)
                if (entry.length)
                    visit(entry.View());
        } else if (!root_.empty()) {
            visit(std::span<const uint>(root_));
        }
    }

    // Called only by the coordinator between barriers. Never cache BF
    // decisions, as another variable can publish a new filter for this source.
    const List& Domain() {
        if (!domain_) {
            domain_ = std::make_unique<List>();
            phmap::flat_hash_set<uint> seen;
            ForEachList([&](auto values) {
                for (uint v : values)
                    if (seen.insert(v).second)
                        domain_->push_back(v);
            });
        }
        return *domain_;
    }

    size_t size() const { return width_ ? occupied_ : size_t(!root_.empty()); }
    bool Valid(uint value) const { return !filter_ || filter_->MayContain(value); }
    bool Filtered() const { return bool(filter_); }
    void Publish(std::unique_ptr<SourceFilter> filter) { filter_ = std::move(filter); }
    size_t KeyWidth() const { return width_; }
    std::span<const uint> Root() const { return root_; }
    void clear() { *this = ResultMap{}; }

    size_t StorageBytes() const {
        size_t bytes = sizeof(*this) + (filter_ ? filter_->Bytes() : 0);
        bytes += owned_root_.capacity() * sizeof(uint) + direct_.capacity() * sizeof(Entry);
        bytes += arenas_.capacity() * sizeof(Arena);
        for (const auto& arena : arenas_)
            bytes += arena.capacity * sizeof(uint) + arena.pages.capacity() * sizeof(std::unique_ptr<uint[]>);
        if (domain_)
            bytes += sizeof(List) + domain_->capacity() * sizeof(uint);
        if (compact_)
            bytes += sizeof(ShortTable) + compact_->bucket_count() * (sizeof(ShortTable::value_type) + 1);
        if (general_) {
            bytes += sizeof(LongTable) + general_->bucket_count() * (sizeof(LongTable::value_type) + 1);
            for (const auto& entry : *general_)
                bytes += entry.first.capacity() * sizeof(uint);
        }
        return bytes;
    }
};

#endif
