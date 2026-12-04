// diag/progress: visitor_queue's mailbox interface on upstream YGM's ygm::comm (asynchronous,
// routing NONE/NR/NLNR from YGM_COMM_ROUTING, YGM's own flow control). Received visitors go
// into the visitor queue; draining it is registered as a pre-barrier callback, so the
// traversal ends in a single ygm::comm::barrier(), YGM's termination detection.
// Compiled only when <ygm/comm.hpp> (upstream YGM) is on the include path.
#ifndef HAVOQGT_YGM_COMM_MAILBOX_HPP_INCLUDED
#define HAVOQGT_YGM_COMM_MAILBOX_HPP_INCLUDED

#if __has_include(<ygm/comm.hpp>)
#define HAVOQGT_HAVE_YGM_COMM 1

#include <ygm/comm.hpp>

#include <havoqgt/exchange_histogram.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace havoqgt {

// One communicator per process, created on first use, so its setup is not timed. Free it
// with ygm_comm_shutdown() before MPI_Finalize.
inline std::unique_ptr<::ygm::comm>& ygm_comm_instance() {
  static std::unique_ptr<::ygm::comm> instance;
  return instance;
}

inline ::ygm::comm& ygm_comm_world() {
  auto& instance = ygm_comm_instance();
  if (!instance) {
    instance = std::make_unique<::ygm::comm>(MPI_COMM_WORLD);
  }
  return *instance;
}

inline void ygm_comm_shutdown() { ygm_comm_instance().reset(); }

template <typename Data, typename RecvHandlerFunc>
class ygm_comm_mailbox {
  static_assert(std::is_trivially_copyable_v<Data> && sizeof(Data) == 16,
                "ygm_comm_mailbox ships a visitor as two 64-bit words");

 public:
  // lockstep: as HavoqGT's bundled mailbox, received visitors are held back until a collective
  // exchange (a ygm::comm::barrier), started when a rank has sent batch messages or is idle; the
  // traversal ends after an exchange that carried no message. Otherwise received visitors go
  // into the visitor queue at once, and the traversal ends in a single barrier.
  ygm_comm_mailbox(RecvHandlerFunc recv_func, bool lockstep, std::size_t batch)
      : m_recv_func(recv_func),
        m_comm(ygm_comm_world()),
        m_lockstep(lockstep),
        m_batch(batch) {
    m_self = m_comm.make_ygm_ptr(*this);
    m_comm.barrier();  // every rank has registered its ygm_ptr before any message
    m_comm.stats_reset();
    m_print_stats = getenv("HAVOQGT_MAILBOX_STATS") != nullptr ||
                    getenv("HAVOQGT_YGM_STATS") != nullptr;
    m_exchange_barrier = getenv("HAVOQGT_EXCHANGE_BARRIER") != nullptr;
    m_start = MPI_Wtime();
  }

  ygm_comm_mailbox(ygm_comm_mailbox const&)            = delete;
  ygm_comm_mailbox& operator=(ygm_comm_mailbox const&) = delete;

  // drains the visitor queue; set once by the visitor queue
  void set_drain(std::function<void()> drain) { m_drain = std::move(drain); }

  void send(uint32_t dest, Data const& data) {
    ++m_local_send;
    if (dest == static_cast<uint32_t>(m_comm.rank())) {
      m_recv_func(this, false, data);
      if (!m_lockstep) schedule_drain();
      return;
    }
    post(dest, data);
    if (m_lockstep && m_round_messages >= m_batch) exchange();
  }

  void send_bcast(Data const& data) {
    ++m_local_bcast;
    for (int dest = 0; dest < m_comm.size(); ++dest) {
      if (dest != m_comm.rank()) post(dest, data);
    }
    if (m_lockstep && m_round_messages >= m_batch) exchange();
  }

  void poll() { m_comm.local_progress(); }

  // called by idle ranks only
  bool global_empty() {
    if (m_lockstep) {
      if (m_first_idle < 0) m_first_idle = MPI_Wtime() - m_start;
      bool const done = exchange();
      if (done && m_print_stats) print_stats(m_first_idle);
      return done;
    }
    double const idle = MPI_Wtime() - m_start;
    m_comm.barrier();
    m_exchange_time += MPI_Wtime() - m_start - idle;
    ++m_count_exchanges;
    if (m_print_stats) print_stats(idle);
    return true;
  }

  uint64_t count_exchanges() const { return m_count_exchanges; }
  uint64_t last_exchange_total() const { return m_last_exchange_total; }
  uint64_t local_sends() const { return m_local_send; }
  uint64_t local_bcasts() const { return m_local_bcast; }

  // HAVOQGT_MAILBOX_STATS (or HAVOQGT_YGM_STATS): YGM's counters for this traversal (collective; rank 0 prints), plus
  // when ranks first went idle (async: entered the barrier they stay in until quiescence)
  void print_stats(double idle) {
    auto const& stats = m_comm.stats();
    double times[2] = {idle, -idle};
    MPI_Allreduce(MPI_IN_PLACE, times, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    double const total = MPI_Wtime() - m_start;
    // [isend wait, iallreduce wait]: max and sum over ranks
    double waits[2] = {stats.get_waitsome_isend_irecv_time(),
                       stats.get_waitsome_iallreduce_time()};
    double waits_max[2];
    double waits_sum[2];
    MPI_Reduce(waits, waits_max, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(waits, waits_sum, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    // [time in exchanges (barriers), time in the message-count allreduce]
    double xtimes[3] = {m_exchange_time, m_allreduce_time, m_barrier_time};
    double xtimes_max[3];
    double xtimes_sum[3];
    MPI_Reduce(xtimes, xtimes_max, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(xtimes, xtimes_sum, 3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (m_lockstep) m_histogram.print(MPI_COMM_WORLD, "ygm");
    uint64_t counts[4] = {stats.get_async_count(), stats.get_isend_count(),
                          stats.get_isend_bytes(), stats.get_iallreduce_count()};
    uint64_t counts_sum[4];
    MPI_Reduce(counts, counts_sum, 4, MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    if (m_comm.rank() == 0) {
      double const p = m_comm.size();
      fprintf(stderr,
              "havoqgt-ygm-stats lockstep=%d total=%.2f idle_first=%.2f idle_last=%.2f "
              "exchanges=%llu exchange_time_max=%.2f exchange_time_mean=%.2f "
              "count_allreduce_time_max=%.2f count_allreduce_time_mean=%.2f "
              "waitsome_isend_irecv_max=%.2f waitsome_isend_irecv_mean=%.2f "
              "waitsome_iallreduce_max=%.2f waitsome_iallreduce_mean=%.2f "
              "asyncs=%llu isends=%llu isend_bytes=%llu bytes_per_isend=%.0f "
              "asyncs_per_isend=%.1f iallreduces_rank0=%llu barrier_time_max=%.2f barrier_time_mean=%.2f\n",
              int(m_lockstep), total, times[0], -times[1],
              (unsigned long long)m_count_exchanges, xtimes_max[0], xtimes_sum[0] / p,
              xtimes_max[1], xtimes_sum[1] / p, waits_max[0], waits_sum[0] / p,
              waits_max[1], waits_sum[1] / p, (unsigned long long)counts_sum[0],
              (unsigned long long)counts_sum[1], (unsigned long long)counts_sum[2],
              counts_sum[1] ? double(counts_sum[2]) / counts_sum[1] : 0.0,
              counts_sum[1] ? double(counts_sum[0]) / counts_sum[1] : 0.0,
              (unsigned long long)counts[3], xtimes_max[2], xtimes_sum[2] / p);
    }
  }

 private:
  void post(int dest, Data const& data) {
    ++m_round_messages;
    uint64_t words[2];
    std::memcpy(words, &data, sizeof(Data));
    m_comm.async(
        dest,
        [](::ygm::ygm_ptr<ygm_comm_mailbox> self, uint64_t first, uint64_t second) {
          uint64_t const words[2] = {first, second};
          Data           data;
          std::memcpy(&data, words, sizeof(Data));
          self->receive(data);
        },
        m_self, words[0], words[1]);
  }

  void receive(Data const& data) {
    if (m_lockstep) {
      m_held.push_back(data);
      return;
    }
    m_recv_func(this, false, data);
    schedule_drain();
  }

  void schedule_drain() {
    if (!m_drain_scheduled) {
      m_drain_scheduled = true;
      m_comm.register_pre_barrier_callback([this] {
        m_drain();
        m_drain_scheduled = false;
      });
    }
  }

  // collective; true if no rank sent anything since the previous exchange
  bool exchange() {
    if (m_exchange_barrier) {
      double const arrived = MPI_Wtime();
      MPI_Barrier(MPI_COMM_WORLD);
      m_barrier_time += MPI_Wtime() - arrived;
    }
    double const start = MPI_Wtime();
    m_comm.barrier();
    double const quiet = MPI_Wtime();
    m_last_exchange_total = m_comm.all_reduce_sum(m_round_messages);
    m_exchange_time += quiet - start;
    m_histogram.record(m_last_exchange_total, quiet - start);
    m_allreduce_time += MPI_Wtime() - quiet;
    ++m_count_exchanges;
    m_round_messages = 0;
    std::vector<Data> held;
    held.swap(m_held);
    for (auto const& data : held) m_recv_func(this, false, data);
    return m_last_exchange_total == 0;
  }

  RecvHandlerFunc                    m_recv_func;
  ::ygm::comm&                       m_comm;
  bool                               m_lockstep;
  std::size_t                       m_batch;
  ::ygm::ygm_ptr<ygm_comm_mailbox>   m_self;
  std::function<void()>              m_drain;
  bool                               m_drain_scheduled = false;
  std::vector<Data>                  m_held;
  uint64_t                           m_round_messages      = 0;
  double                             m_start               = 0.0;
  double                             m_first_idle          = -1.0;
  double                             m_exchange_time       = 0.0;
  double                             m_barrier_time        = 0.0;
  exchange_histogram                 m_histogram;
  bool                               m_exchange_barrier    = false;
  double                             m_allreduce_time      = 0.0;
  bool                               m_print_stats         = false;
  uint64_t                           m_count_exchanges     = 0;
  uint64_t                           m_last_exchange_total = 0;
  uint64_t                           m_local_send          = 0;
  uint64_t                           m_local_bcast         = 0;
};

}  // namespace havoqgt

#endif  // __has_include(<ygm/comm.hpp>)
#endif  // HAVOQGT_YGM_COMM_MAILBOX_HPP_INCLUDED
