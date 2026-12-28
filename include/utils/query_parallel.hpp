#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

// Each invocation is a synchronous layer barrier. Logical worker IDs own
// scratch space, even when TBB schedules several workers on one OS thread.
namespace query_parallel {
inline size_t DivideUp(size_t n, size_t d) { return n / d + (n % d != 0); }

inline size_t Workers(size_t limit, size_t work, size_t grain) {
    return std::max<size_t>(1, std::min({limit, work / grain, size_t(std::numeric_limits<int>::max())}));
}

template<class F>
void Run(size_t workers, F body) {
    if (workers <= 1) {
        body(0);
        return;
    }
    tbb::task_arena arena(static_cast<int>(workers));
    arena.execute([&] { tbb::parallel_for(size_t{0}, workers, body); });
}
}  // namespace query_parallel
