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

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>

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
  ygm_comm_mailbox(RecvHandlerFunc recv_func)
      : m_recv_func(recv_func), m_comm(ygm_comm_world()) {
    m_self = m_comm.make_ygm_ptr(*this);
    m_comm.barrier();  // every rank has registered its ygm_ptr before any message
  }

  ygm_comm_mailbox(ygm_comm_mailbox const&)            = delete;
  ygm_comm_mailbox& operator=(ygm_comm_mailbox const&) = delete;

  // drains the visitor queue; set once by the visitor queue
  void set_drain(std::function<void()> drain) { m_drain = std::move(drain); }

  void send(uint32_t dest, Data const& data) {
    ++m_local_send;
    if (dest == static_cast<uint32_t>(m_comm.rank())) {
      receive(data);
      return;
    }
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

  void send_bcast(Data const& data) {
    ++m_local_bcast;
    for (int dest = 0; dest < m_comm.size(); ++dest) {
      if (dest != m_comm.rank()) {
        send(dest, data);
        --m_local_send;
      }
    }
  }

  void poll() { m_comm.local_progress(); }

  // called once per rank, when it is idle; returns after global quiescence
  bool global_empty() {
    m_comm.barrier();
    ++m_count_exchanges;
    return true;
  }

  uint64_t count_exchanges() const { return m_count_exchanges; }
  uint64_t last_exchange_total() const { return 0; }
  uint64_t local_sends() const { return m_local_send; }
  uint64_t local_bcasts() const { return m_local_bcast; }

 private:
  void receive(Data const& data) {
    m_recv_func(this, false, data);
    if (!m_drain_scheduled) {
      m_drain_scheduled = true;
      m_comm.register_pre_barrier_callback([this] {
        m_drain();
        m_drain_scheduled = false;
      });
    }
  }

  RecvHandlerFunc                    m_recv_func;
  ::ygm::comm&                       m_comm;
  ::ygm::ygm_ptr<ygm_comm_mailbox>   m_self;
  std::function<void()>              m_drain;
  bool                               m_drain_scheduled = false;
  uint64_t                           m_count_exchanges = 0;
  uint64_t                           m_local_send      = 0;
  uint64_t                           m_local_bcast     = 0;
};

}  // namespace havoqgt

#endif  // __has_include(<ygm/comm.hpp>)
#endif  // HAVOQGT_YGM_COMM_MAILBOX_HPP_INCLUDED
