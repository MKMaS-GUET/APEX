#include "utils/join_list.hpp"

void JoinList::AddList(std::span<uint> list) {
    if (list.empty()) {
        empty_ = true;
        return;
    }
    auto pos = lists_.end();
    while (pos != lists_.begin() && pos[-1].front() > list.front())
        --pos;
    lists_.insert(pos, list);
}
