#pragma once

#include "utils/join_list.hpp"

void LeapfrogJoin(JoinList& lists, std::vector<uint>& output);
std::vector<uint> ParallelLeapfrogJoin(const std::vector<std::span<uint>>& lists, uint max_threads);
