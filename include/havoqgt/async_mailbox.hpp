// diag/progress: an asynchronous mailbox with the interface visitor_queue uses from
// ygm::mailbox_p2p_nlnr. Messages are buffered per destination and sent with MPI_Isend when
// a buffer is full or the rank is idle; receives are polled. There are no lockstep exchanges:
// termination is the four-counter method, one MPI_Iallreduce of (sent, received) per wave,
// started only by idle ranks, done after two consecutive waves with equal totals and
// sent == received.
#ifndef HAVOQGT_ASYNC_MAILBOX_HPP_INCLUDED
#define HAVOQGT_ASYNC_MAILBOX_HPP_INCLUDED

#include <mpi.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <utility>
#include <vector>

namespace havoqgt {

template <typename Data, typename RecvHandlerFunc>
class async_mailbox {
 public:
  async_mailbox(RecvHandlerFunc recv_func, std::size_t aggregation)
      : m_recv_func(recv_func), m_aggregation(aggregation) {
    MPI_Comm_dup(MPI_COMM_WORLD, &m_comm);
    MPI_Comm_rank(m_comm, &m_rank);
    MPI_Comm_size(m_comm, &m_size);
    m_buffers.resize(m_size);
  }

  ~async_mailbox() {
    for (auto& [request, buffer] : m_in_flight) {
      MPI_Wait(&request, MPI_STATUS_IGNORE);
    }
    MPI_Comm_free(&m_comm);
  }

  async_mailbox(async_mailbox const&)            = delete;
  async_mailbox& operator=(async_mailbox const&) = delete;

  void send(uint32_t dest, Data const& data) {
    ++m_local_send;
    if (dest == static_cast<uint32_t>(m_rank)) {
      m_recv_func(this, false, data);
      return;
    }
    enqueue(dest, data);
  }

  void send_bcast(Data const& data) {
    ++m_local_bcast;
    for (int dest = 0; dest < m_size; ++dest) {
      if (dest != m_rank) {
        enqueue(dest, data);
      }
    }
  }

  // Receives what has arrived and drives the termination wave. Call during long local work.
  void poll() {
    receive_all();
    test_in_flight();
    if (m_wave_active) {
      int done = 0;
      MPI_Test(&m_wave_request, &done, MPI_STATUS_IGNORE);
      if (done) {
        m_wave_active = false;
        m_wave_done   = true;
      }
    }
  }

  // Called by idle ranks only. True once no message is left anywhere.
  bool global_empty() {
    if (receive_all() > 0) {
      return false;
    }
    flush_all();
    poll();
    if (m_wave_done) {
      m_wave_done = false;
      ++m_count_exchanges;
      m_last_exchange_total = m_wave_result[0] - m_wave_result[1];
      bool const terminated = m_wave_result[0] == m_wave_result[1] &&
                              m_wave_result == m_previous_wave;
      m_previous_wave = m_wave_result;
      if (terminated) {
        m_previous_wave = {~uint64_t(0), ~uint64_t(0)};
        return true;
      }
    }
    if (!m_wave_active && m_in_flight.empty()) {
      m_wave_contribution = {m_sent, m_received};
      MPI_Iallreduce(m_wave_contribution.data(), m_wave_result.data(), 2, MPI_UINT64_T,
                     MPI_SUM, m_comm, &m_wave_request);
      m_wave_active = true;
    }
    return false;
  }

  uint64_t count_exchanges() const { return m_count_exchanges; }
  uint64_t last_exchange_total() const { return m_last_exchange_total; }
  uint64_t local_sends() const { return m_local_send; }
  uint64_t local_bcasts() const { return m_local_bcast; }

 private:
  static constexpr int tag = 0;

  void enqueue(int dest, Data const& data) {
    ++m_sent;
    auto& buffer = m_buffers[dest];
    buffer.push_back(data);
    if (buffer.size() >= m_aggregation) {
      post(dest);
    }
  }

  void post(int dest) {
    auto& buffer = m_buffers[dest];
    if (buffer.empty()) {
      return;
    }
    m_in_flight.emplace_back(MPI_REQUEST_NULL, std::move(buffer));
    buffer = {};
    auto& [request, data] = m_in_flight.back();
    MPI_Isend(data.data(), static_cast<int>(data.size() * sizeof(Data)), MPI_BYTE, dest,
              tag, m_comm, &request);
  }

  void flush_all() {
    for (int dest = 0; dest < m_size; ++dest) {
      post(dest);
    }
  }

  void test_in_flight() {
    for (auto it = m_in_flight.begin(); it != m_in_flight.end();) {
      int done = 0;
      MPI_Test(&it->first, &done, MPI_STATUS_IGNORE);
      it = done ? m_in_flight.erase(it) : std::next(it);
    }
  }

  std::size_t receive_all() {
    std::size_t received = 0;
    while (true) {
      int        flag = 0;
      MPI_Status status;
      MPI_Iprobe(MPI_ANY_SOURCE, tag, m_comm, &flag, &status);
      if (!flag) {
        return received;
      }
      int bytes = 0;
      MPI_Get_count(&status, MPI_BYTE, &bytes);
      m_receive_buffer.resize(bytes / sizeof(Data));
      MPI_Recv(m_receive_buffer.data(), bytes, MPI_BYTE, status.MPI_SOURCE, tag, m_comm,
               MPI_STATUS_IGNORE);
      for (auto const& data : m_receive_buffer) {
        m_recv_func(this, false, data);
      }
      m_received += m_receive_buffer.size();
      received += m_receive_buffer.size();
    }
  }

  RecvHandlerFunc                                  m_recv_func;
  std::size_t                                      m_aggregation;
  MPI_Comm                                         m_comm = MPI_COMM_NULL;
  int                                              m_rank = 0;
  int                                              m_size = 0;
  std::vector<std::vector<Data>>                   m_buffers;
  std::list<std::pair<MPI_Request, std::vector<Data>>> m_in_flight;
  std::vector<Data>                                m_receive_buffer;
  uint64_t                                         m_sent     = 0;
  uint64_t                                         m_received = 0;
  bool                                             m_wave_active = false;
  bool                                             m_wave_done   = false;
  MPI_Request                                      m_wave_request = MPI_REQUEST_NULL;
  std::array<uint64_t, 2>                          m_wave_contribution{};
  std::array<uint64_t, 2>                          m_wave_result{};
  std::array<uint64_t, 2> m_previous_wave{~uint64_t(0), ~uint64_t(0)};
  uint64_t                                         m_count_exchanges     = 0;
  uint64_t                                         m_last_exchange_total = 0;
  uint64_t                                         m_local_send          = 0;
  uint64_t                                         m_local_bcast         = 0;
};

}  // namespace havoqgt

#endif  // HAVOQGT_ASYNC_MAILBOX_HPP_INCLUDED
