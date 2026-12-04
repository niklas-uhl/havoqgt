// diag/progress: lockstep exchanges by size. Every exchange records its global message count and this rank's time in
// it; print() (collective) reduces the times over ranks per exchange and buckets them by log2 of the message count.
// max over ranks: the round as the slowest rank saw it (waits included); min: the last rank to arrive, which barely
// waits, so roughly the exchange itself.
#ifndef HAVOQGT_EXCHANGE_HISTOGRAM_HPP_INCLUDED
#define HAVOQGT_EXCHANGE_HISTOGRAM_HPP_INCLUDED

#include <mpi.h>

#include <cstdint>
#include <cstdio>
#include <vector>

namespace havoqgt {

class exchange_histogram {
 public:
  void record(uint64_t global_messages, double seconds) {
    m_messages.push_back(global_messages);
    m_seconds.push_back(seconds);
  }

  void print(MPI_Comm comm, char const* backend) const {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int const n = int(m_seconds.size());
    std::vector<double> max(m_seconds.size()), min(m_seconds.size());
    MPI_Reduce(m_seconds.data(), max.data(), n, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(m_seconds.data(), min.data(), n, MPI_DOUBLE, MPI_MIN, 0, comm);
    if (rank != 0) return;
    constexpr int buckets = 48;
    uint64_t count[buckets] = {};
    uint64_t messages[buckets] = {};
    double max_sum[buckets] = {};
    double min_sum[buckets] = {};
    for (int i = 0; i < n; ++i) {
      int b = 0;
      while ((uint64_t(1) << b) <= m_messages[i] && b + 1 < buckets) ++b;  // 0: no message, b: [2^(b-1), 2^b)
      ++count[b];
      messages[b] += m_messages[i];
      max_sum[b] += max[i];
      min_sum[b] += min[i];
    }
    for (int b = 0; b < buckets; ++b) {
      if (count[b] == 0) continue;
      std::fprintf(stderr,
                   "havoqgt-exchange-histogram backend=%s messages_from=%llu exchanges=%llu messages=%llu "
                   "time_max_sum=%.3f time_min_sum=%.3f time_max_us=%.1f time_min_us=%.1f\n",
                   backend, b == 0 ? 0ULL : (unsigned long long)(uint64_t(1) << (b - 1)),
                   (unsigned long long)count[b], (unsigned long long)messages[b], max_sum[b], min_sum[b],
                   1e6 * max_sum[b] / count[b], 1e6 * min_sum[b] / count[b]);
    }
  }

 private:
  std::vector<uint64_t> m_messages;
  std::vector<double> m_seconds;
};

}  // namespace havoqgt

#endif
