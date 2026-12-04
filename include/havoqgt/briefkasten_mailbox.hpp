// diag/progress: visitor_queue's mailbox interface on BriefKAsten's BufferedMessageQueue, flat
// or with grid indirection (HAVOQGT_BRIEFKASTEN_GRID=1). HAVOQGT_BRIEFKASTEN_THRESHOLD sets the
// aggregation threshold in bytes, HAVOQGT_BRIEFKASTEN_FLOW_CONTROL=0 turns flow control off;
// HAVOQGT_BRIEFKASTEN_GLOBAL_THRESHOLD (bytes over all destinations) flushes on the total, as
// YGM does; unset, BriefKAsten's defaults apply. Termination is BriefKAsten's terminate().
// lockstep: as HavoqGT's bundled mailbox, received visitors are held back until a collective
// exchange (terminate() in synchronous mode), started when a rank has sent batch_bytes or is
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

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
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
  briefkasten_mailbox(RecvHandlerFunc recv_func, bool lockstep, std::size_t batch_bytes)
      : m_recv_func(recv_func), m_lockstep(lockstep), m_batch_bytes(batch_bytes) {
    MPI_Comm_dup(MPI_COMM_WORLD, &m_comm);
    MPI_Comm_rank(m_comm, &m_rank);
    MPI_Comm_size(m_comm, &m_size);
    briefkasten::Config config;
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_THRESHOLD")) {
      config.local_threshold_bytes = std::strtoull(env, nullptr, 10);
    }
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_GLOBAL_THRESHOLD")) {
      config.global_threshold_bytes = std::strtoull(env, nullptr, 10);
    }
    if (char const* env = getenv("HAVOQGT_BRIEFKASTEN_FLOW_CONTROL");
        env != nullptr && atoi(env) == 0) {
      config.num_credit_buffers = 0;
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
    if (m_lockstep && m_round_bytes >= m_batch_bytes) exchange();
  }

  void send_bcast(Data const& data) {
    ++m_local_bcast;
    for (int dest = 0; dest < m_size; ++dest) {
      if (dest != m_rank) {
        post(dest, data);
      }
    }
    if (m_lockstep && m_round_bytes >= m_batch_bytes) exchange();
  }

  void poll() {
    with_queue([&](auto& queue) { queue.poll(handler()); });
  }

  // Called by idle ranks only. True once no message is left anywhere.
  bool global_empty() {
    if (m_lockstep) return exchange();
    return with_queue([&](auto& queue) { return queue.terminate(handler()); });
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
  bool exchange() {
    with_queue([&](auto& queue) {
      while (!queue.terminate(handler())) {
      }
    });
    MPI_Allreduce(&m_round_messages, &m_last_exchange_total, 1, MPI_UINT64_T, MPI_SUM, m_comm);
    ++m_count_exchanges;
    m_round_bytes    = 0;
    m_round_messages = 0;
    std::vector<Data> held;
    held.swap(m_held);
    for (auto const& data : held) m_recv_func(this, false, data);
    return m_last_exchange_total == 0;
  }

  void post(int dest, Data const& data) {
    m_round_bytes += sizeof(Data);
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
  std::size_t                       m_batch_bytes;
  std::vector<Data>                 m_held;
  std::size_t                       m_round_bytes         = 0;
  uint64_t                          m_round_messages      = 0;
  uint64_t                          m_count_exchanges     = 0;
  uint64_t                          m_last_exchange_total = 0;
  uint64_t                          m_local_send  = 0;
  uint64_t                          m_local_bcast = 0;
};

}  // namespace havoqgt

#endif  // __has_include(<briefkasten/queue_builder.hpp>)
#endif  // HAVOQGT_BRIEFKASTEN_MAILBOX_HPP_INCLUDED
