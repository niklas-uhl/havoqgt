// diag/progress: lockstep exchanges by size. Every exchange records its global message count and this rank's time in
// it; print() (collective) reduces the times over ranks per exchange and buckets them by log2 of the message count.
// max over ranks: the round as the slowest rank saw it (waits included); min: the last rank to arrive, which barely
// waits, so roughly the exchange itself.
#ifndef HAVOQGT_EXCHANGE_HISTOGRAM_HPP_INCLUDED
#define HAVOQGT_EXCHANGE_HISTOGRAM_HPP_INCLUDED

#include <mpi.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace havoqgt {

class exchange_histogram {
 public:
  // per-exchange counters of this rank (BriefKAsten only), named by print()'s counter_names
  static constexpr int num_counters = 14;
  using counters = std::array<uint64_t, num_counters>;

  void record(uint64_t global_messages, double seconds, counters const& c = {}) {
    m_messages.push_back(global_messages);
    m_seconds.push_back(seconds);
    m_counters.insert(m_counters.end(), c.begin(), c.end());
  }

  void print(MPI_Comm comm, char const* backend) const {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int const n = int(m_seconds.size());
    std::vector<double> max(m_seconds.size()), min(m_seconds.size());
    MPI_Reduce(m_seconds.data(), max.data(), n, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(m_seconds.data(), min.data(), n, MPI_DOUBLE, MPI_MIN, 0, comm);
    std::vector<uint64_t> c_sum(m_counters.size()), c_max(m_counters.size());
    MPI_Reduce(m_counters.data(), c_sum.data(), int(m_counters.size()), MPI_UINT64_T, MPI_SUM, 0, comm);
    MPI_Reduce(m_counters.data(), c_max.data(), int(m_counters.size()), MPI_UINT64_T, MPI_MAX, 0, comm);
    int size = 1;
    MPI_Comm_size(comm, &size);
    if (rank != 0) return;
    constexpr int buckets = 48;
    uint64_t count[buckets] = {};
    uint64_t messages[buckets] = {};
    double max_sum[buckets] = {};
    double min_sum[buckets] = {};
    double bucket_c_sum[buckets][num_counters] = {};
    double bucket_c_max[buckets][num_counters] = {};
    for (int i = 0; i < n; ++i) {
      int b = 0;
      while ((uint64_t(1) << b) <= m_messages[i] && b + 1 < buckets) ++b;  // 0: no message, b: [2^(b-1), 2^b)
      ++count[b];
      messages[b] += m_messages[i];
      max_sum[b] += max[i];
      min_sum[b] += min[i];
      for (int k = 0; k < num_counters; ++k) {
        bucket_c_sum[b][k] += double(c_sum[std::size_t(i) * num_counters + k]);
        bucket_c_max[b][k] += double(c_max[std::size_t(i) * num_counters + k]);
      }
    }
    for (int b = 0; b < buckets; ++b) {
      if (count[b] == 0) continue;
      std::fprintf(stderr,
                   "havoqgt-exchange-histogram backend=%s messages_from=%llu exchanges=%llu messages=%llu "
                   "time_max_sum=%.3f time_min_sum=%.3f time_max_us=%.1f time_min_us=%.1f\n",
                   backend, b == 0 ? 0ULL : (unsigned long long)(uint64_t(1) << (b - 1)),
                   (unsigned long long)count[b], (unsigned long long)messages[b], max_sum[b], min_sum[b],
                   1e6 * max_sum[b] / count[b], 1e6 * min_sum[b] / count[b]);
      if (m_counters.empty()) continue;
      // per exchange: mean over ranks / max over ranks
      std::fprintf(stderr, "havoqgt-exchange-counters backend=%s messages_from=%llu", backend,
                   b == 0 ? 0ULL : (unsigned long long)(uint64_t(1) << (b - 1)));
      for (int k = 0; k < num_counters; ++k) {
        std::fprintf(stderr, " %s=%.1f/%.1f", counter_names[k], bucket_c_sum[b][k] / count[b] / size,
                     bucket_c_max[b][k] / count[b]);
      }
      std::fprintf(stderr, "\n");
    }
  }

 private:
  std::vector<uint64_t> m_messages;
  std::vector<double> m_seconds;
  std::vector<uint64_t> m_counters;

 public:
  static constexpr char const* counter_names[num_counters] = {
      "sent_this_round", "pending_at_start", "mpi_sends", "termination_rounds",
      "polls",           "grants_sent",      "parked_for_credit", "overflows",
      "send_wait_us",    "drain_us",         "count_wait_us",     "send_wait_polls",
      "count_wait_polls", "send_wait_outstanding"};
};

}  // namespace havoqgt

#endif
