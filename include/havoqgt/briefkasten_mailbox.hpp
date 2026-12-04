// diag/progress: visitor_queue's mailbox interface on BriefKAsten's BufferedMessageQueue, flat
// or with grid indirection (HAVOQGT_BRIEFKASTEN_GRID=1). HAVOQGT_BRIEFKASTEN_THRESHOLD sets the
// aggregation threshold in bytes, HAVOQGT_BRIEFKASTEN_FLOW_CONTROL=0 turns flow control off,
// HAVOQGT_BRIEFKASTEN_RECEIVER_BUDGET=B (buffers) switches it to credit on request, at most B
// buffers outstanding per receiver over all senders (flat only);
// HAVOQGT_BRIEFKASTEN_GLOBAL_THRESHOLD (bytes over all destinations) flushes on the total, as
// YGM does, together with HAVOQGT_BRIEFKASTEN_FLUSH_STRATEGY (which buffer a global overflow
// flushes: local, the destination posted to, BriefKAsten's default; global, all; largest).
// HAVOQGT_BRIEFKASTEN_POLL_FLUSH=1 also flushes the largest buffer on every poll, as
// ygm::comm::local_progress() flushes one buffer (flat only). Unset, BriefKAsten's defaults
// apply. HAVOQGT_BRIEFKASTEN_SEND_BACKLOG sets the sender's FIFO backlog (flow control sets it to 0 otherwise, and
// buffers beyond the free slots park per destination). HAVOQGT_BRIEFKASTEN_REQUEST_SLOTS sets the number of send/receive slots (default 8).
// Termination is BriefKAsten's terminate(). HAVOQGT_MAILBOX_STATS=1 prints counters. HAVOQGT_EXCHANGE_BARRIER=1
// (lockstep) enters each exchange through a timed MPI_Barrier: waiting for the slowest rank vs the exchange itself.
// lockstep: as HavoqGT's bundled mailbox, received visitors are held back until a collective
// exchange (terminate() in synchronous mode), started when a rank has sent batch messages or is
// idle; the traversal ends after an exchange that carried no message.
// Compiled only when <briefkasten/queue_builder.hpp> is on the include path.
#ifndef HAVOQGT_BRIEFKASTEN_MAILBOX_HPP_INCLUDED
#define HAVOQGT_BRIEFKASTEN_MAILBOX_HPP_INCLUDED

#if __has_include(<briefkasten/queue_builder.hpp>)
#define HAVOQGT_HAVE_BRIEFKASTEN 1

#include <briefkasten/aggregators.hpp>
#include <briefkasten/grid_indirection.hpp>
#include <briefkasten/indirection.hpp>
#include <briefkasten/queue_builder.hpp>
#include <kamping/types/unsafe/tuple.hpp>  // MPI type of the wire tuple
#include <mpi.h>

#include <havoqgt/exchange_histogram.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace havoqgt {

template <typename Data, typename RecvHandlerFunc>
class briefkasten_mailbox {
  static_assert(std::is_trivially_copyable_v<Data> && sizeof(Data) == 16,
                "briefkasten_mailbox ships a visitor as two 64-bit words");
  using message_type = std::tuple<uint64_t, uint64_t>;

  static auto make_flat(MPI_Comm comm, briefkasten::Config const& config) {
    return briefkasten::BufferedMessageQueueBuilder<message_type>(comm, config).build();
  }
  static auto make_grid(MPI_Comm comm, briefkasten::Config const& config) {
    return briefkasten::IndirectionAdapter{
        briefkasten::BufferedMessageQueueBuilder<message_type>(comm, config)
            .template with_buffer_type<uint64_t>()
            .with_merger(briefkasten::aggregation::TupleMerger{})
            .with_splitter(briefkasten::aggregation::TupleSplitter<message_type>{})
            .build(),
        briefkasten::GridIndirectionScheme{comm}};
  }
  // built in place: the indirection adapter is not moved
  template <typename Queue>
  struct holder {
    template <typename Make>
    explicit holder(Make make) : queue(make()) {}
    Queue queue;
  };
  using flat_type = decltype(make_flat(MPI_COMM_NULL, {}));
  using grid_type = decltype(make_grid(MPI_COMM_NULL, {}));

 public:
  briefkasten_mailbox(RecvHandlerFunc recv_func, bool lockstep, std::size_t batch)
      : m_recv_func(recv_func), m_lockstep(lockstep), m_batch(batch) {
    MPI_Comm_dup(MPI_COMM_WORLD, &m_comm);
    MPI_Comm_rank(m_comm, &m_rank);
    MPI_Comm_size(m_comm, &m_size);
    briefkasten::Config config;
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_THRESHOLD")) {
      config.local_threshold_bytes = std::strtoull(env, nullptr, 10);
    }
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_SEND_BACKLOG")) {
      config.send_backlog_capacity = std::strtoull(env, nullptr, 10);
    }
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_REQUEST_SLOTS")) {
      config.num_request_slots = std::strtoull(env, nullptr, 10);
    }
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_GLOBAL_THRESHOLD")) {
      config.global_threshold_bytes = std::strtoull(env, nullptr, 10);
    }
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_FLUSH_STRATEGY")) {
      std::string const strategy = env;
      if (strategy == "local") {
        config.flush_strategy = briefkasten::FlushStrategy::local;
      } else if (strategy == "global") {
        config.flush_strategy = briefkasten::FlushStrategy::global;
      } else if (strategy == "largest") {
        config.flush_strategy = briefkasten::FlushStrategy::largest;
      } else {
        throw std::runtime_error("unknown HAVOQGT_BRIEFKASTEN_FLUSH_STRATEGY: " + strategy);
      }
    }
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_POLL_FLUSH")) {
      m_poll_flush = atoi(env) != 0;
    }
    m_print_stats = getenv("HAVOQGT_MAILBOX_STATS") != nullptr;
    m_exchange_barrier = getenv("HAVOQGT_EXCHANGE_BARRIER") != nullptr;
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_FLOW_CONTROL");
        env != nullptr && atoi(env) == 0) {
      config.num_credit_buffers = 0;
    }
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_RECEIVER_BUDGET")) {
      config.receiver_credit_budget = std::strtoull(env, nullptr, 10);
      m_receiver_budget = config.receiver_credit_budget;
    }
    char const* grid = getenv("HAVOQGT_BRIEFKASTEN_GRID");
    if (grid != nullptr && atoi(grid) != 0) {
      m_grid.emplace([&] { return make_grid(m_comm, config); });
    } else {
      m_flat.emplace([&] { return make_flat(m_comm, config); });
    }
    if (m_lockstep) {
      with_queue([](auto& queue) { queue.synchronous_mode(); });
    }
    m_start = MPI_Wtime();
  }

  ~briefkasten_mailbox() {
    m_flat.reset();
    m_grid.reset();
    MPI_Comm_free(&m_comm);
  }

  briefkasten_mailbox(briefkasten_mailbox const&)            = delete;
  briefkasten_mailbox& operator=(briefkasten_mailbox const&) = delete;

  void send(uint32_t dest, Data const& data) {
    ++m_local_send;
    if (dest == static_cast<uint32_t>(m_rank)) {
      m_recv_func(this, false, data);
      return;
    }
    post(static_cast<int>(dest), data);
    if (m_lockstep && m_round_messages >= m_batch) exchange();
  }

  void send_bcast(Data const& data) {
    ++m_local_bcast;
    for (int dest = 0; dest < m_size; ++dest) {
      if (dest != m_rank) {
        post(dest, data);
      }
    }
    if (m_lockstep && m_round_messages >= m_batch) exchange();
  }

  void poll() {
    with_queue([&](auto& queue) {
      queue.poll(handler());
      if constexpr (requires { queue.flush_largest_buffer(); }) {
        if (m_poll_flush) queue.flush_largest_buffer();
      }
    });
  }

  // Called by idle ranks only. True once no message is left anywhere.
  bool global_empty() {
    if (m_first_idle < 0) m_first_idle = MPI_Wtime() - m_start;
    bool done = false;
    if (m_lockstep) {
      done = exchange();
    } else {
      double const start = MPI_Wtime();
      done = with_queue([&](auto& queue) { return queue.terminate(handler()); });
      m_exchange_time += MPI_Wtime() - start;
    }
    if (done && m_print_stats) print_stats();
    return done;
  }

  uint64_t count_exchanges() const {
    if (m_lockstep) return m_count_exchanges;
    return with_queue([](auto const& queue) { return queue.num_termination_rounds(); });
  }
  uint64_t last_exchange_total() const { return m_last_exchange_total; }
  uint64_t local_sends() const { return m_local_send; }
  uint64_t local_bcasts() const { return m_local_bcast; }

 private:
  template <typename Function>
  decltype(auto) with_queue(Function&& fn) {
    if (m_grid) return fn(m_grid->queue);
    return fn(m_flat->queue);
  }
  template <typename Function>
  decltype(auto) with_queue(Function&& fn) const {
    if (m_grid) return fn(m_grid->queue);
    return fn(m_flat->queue);
  }

  // collective; true if no rank sent anything since the previous exchange
  exchange_histogram::counters exchange_counters() const {
    return with_queue([&](auto const& queue) {
      auto const& q = [&]() -> auto const& {
        if constexpr (requires { queue.queue(); }) {
          return queue.queue();
        } else {
          return queue;
        }
      }();
      exchange_histogram::counters c{m_round_messages,        q.pending_elements(),
                                     q.message_counts().send, q.num_termination_rounds(),
                                     q.num_polls(),           q.num_grants_sent(),
                                     q.num_parked_for_credit(), q.num_overflows()};
      // BriefKAsten diag/sender-test-some: terminate()'s phases (the counting time includes the drain)
      if constexpr (requires { q.terminate_wait_times(); }) {
        auto const [send_wait, count_wait] = q.terminate_wait_times();
        auto const drain                   = q.drain_time();
        auto const counts                  = q.terminate_wait_counts();
        c[8]  = uint64_t(send_wait * 1e6);
        c[9]  = uint64_t(drain * 1e6);
        c[10] = uint64_t((count_wait - drain) * 1e6);
        c[11] = counts[0];
        c[12] = counts[1];
        c[13] = counts[2];
      }
      return c;
    });
  }

  bool exchange() {
    auto const before = exchange_counters();
    if (m_exchange_barrier) {
      double const arrived = MPI_Wtime();
      MPI_Barrier(m_comm);
      m_barrier_time += MPI_Wtime() - arrived;
    }
    double const start = MPI_Wtime();
    with_queue([&](auto& queue) {
      while (!queue.terminate(handler())) {
      }
    });
    double const terminated = MPI_Wtime();
    auto counters = exchange_counters();
    counters[0] = before[0];  // sent this round
    counters[1] = before[1];  // pending when the exchange started
    for (int k = 2; k < exchange_histogram::num_counters; ++k) counters[k] -= before[k];
    MPI_Allreduce(&m_round_messages, &m_last_exchange_total, 1, MPI_UINT64_T, MPI_SUM, m_comm);
    m_exchange_time += terminated - start;
    m_histogram.record(m_last_exchange_total, terminated - start, counters);
    m_allreduce_time += MPI_Wtime() - terminated;
    ++m_count_exchanges;
    m_round_messages = 0;
    std::vector<Data> held;
    held.swap(m_held);
    for (auto const& data : held) m_recv_func(this, false, data);
    return m_last_exchange_total == 0;
  }

  // collective; rank 0 prints
  void print_stats() {
    double const total = MPI_Wtime() - m_start;
    // the transport's counters: the inner queue under indirection
    auto counters = with_queue([](auto const& queue) {
      auto const& q = [&]() -> auto const& {
        if constexpr (requires { queue.queue(); }) {
          return queue.queue();
        } else {
          return queue;
        }
      }();
      return std::array<uint64_t, 12>{q.message_counts().send, q.num_elements_flushed(),
                                      q.num_overflows(), q.num_parked_for_credit(),
                                      q.num_termination_rounds(), q.num_grants_sent(),
                                      q.num_polls(), q.num_unproductive_polls(),
                                      q.num_idle_flushes(), q.num_drain_targets(),
                                      q.num_backlogged_sends(), q.num_terminate_calls()};
    });
    std::array<uint64_t, 12> counters_sum{};
    MPI_Reduce(counters.data(), counters_sum.data(), 12, MPI_UINT64_T, MPI_SUM, 0, m_comm);
    uint64_t const peak_backlog_local = with_queue([](auto const& queue) -> uint64_t {
      if constexpr (requires { queue.queue(); }) {
        return queue.queue().peak_send_backlog();
      } else {
        return queue.peak_send_backlog();
      }
    });
    uint64_t peak_backlog = 0;
    MPI_Reduce(&peak_backlog_local, &peak_backlog, 1, MPI_UINT64_T, MPI_MAX, 0, m_comm);
    // [time in exchanges/termination, time in the message-count allreduce, first idle, pre-exchange barrier]
    double times[4] = {m_exchange_time, m_allreduce_time, m_first_idle, m_barrier_time};
    double times_max[4];
    double times_sum[4];
    double times_min[4];
    MPI_Reduce(times, times_max, 4, MPI_DOUBLE, MPI_MAX, 0, m_comm);
    MPI_Reduce(times, times_sum, 4, MPI_DOUBLE, MPI_SUM, 0, m_comm);
    MPI_Reduce(times, times_min, 4, MPI_DOUBLE, MPI_MIN, 0, m_comm);
    if (m_lockstep) m_histogram.print(m_comm, "briefkasten");
    if (m_receiver_budget > 0) {
      // [requests sent, requests that waited for budget, peak outstanding credit in elements]
      uint64_t budget[3] = {0, 0, 0};
      with_queue([&](auto const& queue) {
        auto const& q = [&]() -> auto const& {
          if constexpr (requires { queue.queue(); }) {
            return queue.queue();
          } else {
            return queue;
          }
        }();
        if constexpr (requires { q.num_credit_requests_sent(); }) {
          budget[0] = q.num_credit_requests_sent();
          budget[1] = q.num_credit_requests_deferred();
          budget[2] = q.peak_budget_outstanding();
        }
      });
      uint64_t budget_sum[3];
      uint64_t budget_max[3];
      MPI_Reduce(budget, budget_sum, 3, MPI_UINT64_T, MPI_SUM, 0, m_comm);
      MPI_Reduce(budget, budget_max, 3, MPI_UINT64_T, MPI_MAX, 0, m_comm);
      if (m_rank == 0) {
        fprintf(stderr,
                "havoqgt-briefkasten-budget budget_buffers=%llu requests_sent=%llu "
                "requests_deferred=%llu peak_outstanding_elements_max=%llu\n",
                (unsigned long long)m_receiver_budget, (unsigned long long)budget_sum[0],
                (unsigned long long)budget_sum[1], (unsigned long long)budget_max[2]);
      }
    }
    if (m_rank == 0) {
      double const p = m_size;
      fprintf(stderr,
              "havoqgt-briefkasten-stats lockstep=%d total=%.2f idle_first=%.2f idle_last=%.2f "
              "exchanges=%llu exchange_time_max=%.2f exchange_time_mean=%.2f "
              "count_allreduce_time_max=%.2f count_allreduce_time_mean=%.2f "
              "termination_rounds_rank0=%llu mpi_sends=%llu elements=%llu "
              "elements_per_send=%.1f overflows=%llu credit_deferrals=%llu grants_sent=%llu\n",
              int(m_lockstep), total, times_min[2], times_max[2],
              (unsigned long long)m_count_exchanges, times_max[0], times_sum[0] / p,
              times_max[1], times_sum[1] / p, (unsigned long long)counters[4],
              (unsigned long long)counters_sum[0], (unsigned long long)counters_sum[1],
              counters_sum[0] ? double(counters_sum[1]) / counters_sum[0] : 0.0,
              (unsigned long long)counters_sum[2], (unsigned long long)counters_sum[3],
              (unsigned long long)counters_sum[5]);
      // per rank and exchange (lockstep) or per rank (async)
      double const per = p * double(m_count_exchanges ? m_count_exchanges : 1);
      fprintf(stderr,
              "havoqgt-briefkasten-detail barrier_time_max=%.2f barrier_time_mean=%.2f "
              "polls=%.1f unproductive_polls=%.1f idle_flushes=%.1f drain_targets=%.1f "
              "backlogged_sends=%.1f terminate_calls=%.1f mpi_sends=%.1f peak_send_backlog=%llu\n",
              times_max[3], times_sum[3] / p, counters_sum[6] / per, counters_sum[7] / per,
              counters_sum[8] / per, counters_sum[9] / per, counters_sum[10] / per,
              counters_sum[11] / per, counters_sum[0] / per, (unsigned long long)peak_backlog);
    }
  }

  void post(int dest, Data const& data) {
    ++m_round_messages;
    uint64_t words[2];
    std::memcpy(words, &data, sizeof(Data));
    with_queue([&](auto& queue) {
      queue.post_message_blocking(message_type{words[0], words[1]}, dest, handler());
    });
  }

  auto handler() {
    return [this](auto envelope) {
      for (auto const& [first, second] : envelope.message) {
        uint64_t const words[2] = {first, second};
        Data           data;
        std::memcpy(&data, words, sizeof(Data));
        if (m_lockstep) {
          m_held.push_back(data);
        } else {
          m_recv_func(this, false, data);
        }
      }
    };
  }

  RecvHandlerFunc                   m_recv_func;
  MPI_Comm                          m_comm = MPI_COMM_NULL;
  int                               m_rank = 0;
  int                               m_size = 0;
  std::optional<holder<flat_type>>  m_flat;
  std::optional<holder<grid_type>>  m_grid;
  bool                              m_lockstep;
  std::size_t                       m_batch;
  std::vector<Data>                 m_held;
  uint64_t                          m_round_messages      = 0;
  uint64_t                          m_count_exchanges     = 0;
  uint64_t                          m_last_exchange_total = 0;
  bool                              m_poll_flush  = false;
  bool                              m_print_stats = false;
  double                            m_start          = 0.0;
  double                            m_first_idle     = -1.0;
  double                            m_exchange_time  = 0.0;
  double                            m_barrier_time   = 0.0;
  exchange_histogram                m_histogram;
  bool                              m_exchange_barrier = false;
  std::size_t                       m_receiver_budget = 0;
  double                            m_allreduce_time = 0.0;
  uint64_t                          m_local_send  = 0;
  uint64_t                          m_local_bcast = 0;
};

}  // namespace havoqgt

#endif  // __has_include(<briefkasten/queue_builder.hpp>)
#endif  // HAVOQGT_BRIEFKASTEN_MAILBOX_HPP_INCLUDED
