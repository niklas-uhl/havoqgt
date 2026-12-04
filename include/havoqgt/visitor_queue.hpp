// Copyright 2013-2020 Lawrence Livermore National Security, LLC and other
// HavoqGT Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: MIT

#ifndef HAVOQGT_MPI_VISITOR_QUEUE_HPP_INCLUDED
#define HAVOQGT_MPI_VISITOR_QUEUE_HPP_INCLUDED

// #include <havoqgt/new_mailbox.hpp>
// #include <havoqgt/mailbox.hpp>
// #include <havoqgt/termination_detection.hpp>
#include <sched.h>
#include <havoqgt/detail/reservable_priority_queue.hpp>
#include <havoqgt/detail/visitor_priority_queue.hpp>
#include <havoqgt/mpi.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <vector>
#include <string>
#include <functional>
#include <stdexcept>
//#include <havoqgt/ygm/mailbox_p2p_noroute.hpp>
#include <havoqgt/ygm/mailbox_p2p_nlnr.hpp>
#include <havoqgt/async_mailbox.hpp>
#include <havoqgt/ygm_comm_mailbox.hpp>
#include <havoqgt/briefkasten_mailbox.hpp>
#include <memory>

namespace havoqgt {

class oned_blocked_partitioned_t {};
class el_partitioned_t {};

template <typename TVisitor, template <typename T> class Queue, typename TGraph,
          typename AlgData>
class visitor_queue {
  typedef TVisitor visitor_type;

  typedef TGraph                          graph_type;
  typedef typename TGraph::vertex_locator vertex_locator;
  // typedef typename havoqgt::detail::reservable_priority_queue<visitor_type,
  //    std::vector<visitor_type>, std::greater<visitor_type> >
  //    local_queue_type;
  typedef Queue<visitor_type> local_queue_type;

  class mailbox_recv {
   public:
    mailbox_recv(visitor_queue* vq) : m_vq(vq) {}

    template <typename MAILBOX>
    void operator()(MAILBOX* mail, bool bcast, const visitor_type& data) {
      m_vq->handle_mailbox_receive(data);
    }

   private:
    visitor_queue* m_vq;
  };

  // diag/progress: the messaging layer is chosen at run time. HAVOQGT_MAILBOX=lockstep
  // (default: YGM's old mailbox_p2p_nlnr, lockstep exchanges), async (async_mailbox,
  // HAVOQGT_ASYNC_AGGREGATION messages per buffer, default 4096; also HAVOQGT_ASYNC_MAILBOX=1)
  // ygm (upstream ygm::comm, if available; routing from YGM_COMM_ROUTING) or briefkasten
  // (BriefKAsten, if available; see briefkasten_mailbox.hpp). ygm and briefkasten are asynchronous
  // unless HAVOQGT_LOCKSTEP=1, which exchanges in lockstep as the default mailbox does (batch:
  // YGM_BATCH_SIZE messages, as the default mailbox counts them).
  class mailbox_type {
    using nlnr_type  = ygm::mailbox_p2p_nlnr<visitor_type, mailbox_recv>;
    using async_type = async_mailbox<visitor_type, mailbox_recv>;
#ifdef HAVOQGT_HAVE_YGM_COMM
    using ygm_type = ygm_comm_mailbox<visitor_type, mailbox_recv>;
#endif
#ifdef HAVOQGT_HAVE_BRIEFKASTEN
    using briefkasten_type = briefkasten_mailbox<visitor_type, mailbox_recv>;
#endif

   public:
    mailbox_type(mailbox_recv recv, int ygm_batch) {
      char const* lockstep_env = getenv("HAVOQGT_LOCKSTEP");
      bool const  lockstep     = lockstep_env != nullptr && atoi(lockstep_env) != 0;
      std::string kind = "lockstep";
      if (char const* env = getenv("HAVOQGT_MAILBOX")) {
        kind = env;
      } else if (char const* env = getenv("HAVOQGT_ASYNC_MAILBOX");
                 env != nullptr && atoi(env) != 0) {
        kind = "async";
      }
      if (kind == "async") {
        char const* aggregation = getenv("HAVOQGT_ASYNC_AGGREGATION");
        m_async = std::make_unique<async_type>(
            recv, aggregation != nullptr ? std::max(1, atoi(aggregation)) : 4096);
      } else if (kind == "ygm") {
#ifdef HAVOQGT_HAVE_YGM_COMM
        m_ygm = std::make_unique<ygm_type>(recv, lockstep, std::size_t(ygm_batch));
#else
        throw std::runtime_error("HAVOQGT_MAILBOX=ygm: built without upstream YGM");
#endif
      } else if (kind == "briefkasten") {
#ifdef HAVOQGT_HAVE_BRIEFKASTEN
        m_briefkasten = std::make_unique<briefkasten_type>(recv, lockstep, std::size_t(ygm_batch));
#else
        throw std::runtime_error("HAVOQGT_MAILBOX=briefkasten: built without BriefKAsten");
#endif
      } else if (kind == "lockstep") {
        m_nlnr = std::make_unique<nlnr_type>(recv, ygm_batch);
      } else {
        throw std::runtime_error("unknown HAVOQGT_MAILBOX: " + kind);
      }
    }

    template <typename Function>
    decltype(auto) dispatch(Function&& fn) {
#ifdef HAVOQGT_HAVE_YGM_COMM
      if (m_ygm) return fn(*m_ygm);
#endif
#ifdef HAVOQGT_HAVE_BRIEFKASTEN
      if (m_briefkasten) return fn(*m_briefkasten);
#endif
      if (m_async) return fn(*m_async);
      return fn(*m_nlnr);
    }
    template <typename Function>
    decltype(auto) dispatch(Function&& fn) const {
#ifdef HAVOQGT_HAVE_YGM_COMM
      if (m_ygm) return fn(*m_ygm);
#endif
#ifdef HAVOQGT_HAVE_BRIEFKASTEN
      if (m_briefkasten) return fn(*m_briefkasten);
#endif
      if (m_async) return fn(*m_async);
      return fn(*m_nlnr);
    }

    void set_drain(std::function<void()> drain) {
#ifdef HAVOQGT_HAVE_YGM_COMM
      if (m_ygm) m_ygm->set_drain(std::move(drain));
#endif
    }
    void send(uint32_t dest, visitor_type const& v) {
      dispatch([&](auto& m) { m.send(dest, v); });
    }
    void send_bcast(visitor_type const& v) {
      dispatch([&](auto& m) { m.send_bcast(v); });
    }
    void poll() {
#ifdef HAVOQGT_HAVE_YGM_COMM
      if (m_ygm) m_ygm->poll();
#endif
#ifdef HAVOQGT_HAVE_BRIEFKASTEN
      if (m_briefkasten) m_briefkasten->poll();
#endif
      if (m_async) m_async->poll();
    }
    bool global_empty() {
      return dispatch([](auto& m) { return m.global_empty(); });
    }
    uint64_t count_exchanges() const {
      return dispatch([](auto const& m) { return m.count_exchanges(); });
    }
    uint64_t last_exchange_total() const {
      return dispatch([](auto const& m) { return m.last_exchange_total(); });
    }
    uint64_t local_sends() const {
      return dispatch([](auto const& m) { return m.local_sends(); });
    }
    uint64_t local_bcasts() const {
      return dispatch([](auto const& m) { return m.local_bcasts(); });
    }

   private:
    std::unique_ptr<nlnr_type>  m_nlnr;
    std::unique_ptr<async_type> m_async;
#ifdef HAVOQGT_HAVE_YGM_COMM
    std::unique_ptr<ygm_type> m_ygm;
#endif
#ifdef HAVOQGT_HAVE_BRIEFKASTEN
    std::unique_ptr<briefkasten_type> m_briefkasten;
#endif
  };

 public:
  visitor_queue(TGraph* _graph, AlgData& _alg_data)
      : m_ptr_graph(_graph), m_alg_data(_alg_data) {
    char* env_batch = getenv("YGM_BATCH_SIZE");
    int   ygm_batch = 1024 * 1024;
    if (env_batch != NULL) {
      ygm_batch = atoi(env_batch);
    }
    m_world_rank = comm_world().rank();
    m_world_size = comm_world().size();
    if (char const* env = getenv("HAVOQGT_PROGRESS_SECONDS")) {
      m_progress_seconds = atof(env);
    }
    if (char const* env = getenv("HAVOQGT_PROGRESS_STRIDE")) {
      m_progress_stride = std::max(1, atoi(env));
    }
    if (m_world_rank == 0) {
      // std::cout << "YGM_BATCH_SIZE = " << ygm_batch << std::endl;
    }
    m_p_mailbox = new mailbox_type(mailbox_recv(this), ygm_batch);
    m_p_mailbox->set_drain([this] { drain(); });
  }

  ~visitor_queue() {
    delete m_p_mailbox;
    // if(m_world_rank == 0) {
    //   std::cout << "***************  Visitor Queue Statistics
    //   *****************" << std::endl;
    //   std::cout << "m_localqueue_owned.reserve  = " <<
    //   m_ptr_graph->num_local_vertices() << std::endl;
    //   std::cout << "m_localqueue_owned.capacity = " <<
    //   m_localqueue_owned.capacity() << std::endl;
    //   std::cout << "m_localqueue_delegates.reserve  = " <<
    //   0/*m_ptr_graph->num_delegates()*/ << std::endl;
    //   std::cout << "m_localqueue_delegates.capacity = " <<
    //   m_localqueue_delegates.capacity() << std::endl;
    //   std::cout <<
    //   "***********************************************************" <<
    //   std::endl;
    // }
  }

  // class visitor_queue_inserter
  //       : public std::iterator<std::output_iterator_tag, void, void, void,
  //       void> {
  // public:
  //   visitor_queue_inserter(visitor_queue* _vq):m_vq(_vq) { }
  //   visitor_queue_inserter& operator=(const visitor_type& __value) {
  //     m_vq->handle_mailbox_receive(__value);
  //     return *this;
  //   }

  //   bool intercept(const visitor_type& __value) {
  //     assert(m_vq->m_ptr_graph->master(__value.m_visitor.vertex) !=
  //     uint32_t(m_vq->m_world_rank));
  //     bool ret = __value.pre_visit(m_vq->m_alg_data);
  //     if(!ret) {

  //     }
  //     return ret;
  //   }

  //   /// Simply returns *this.
  //   visitor_queue_inserter&
  //   operator*()
  //   { return *this; }

  //   /// Simply returns *this.  (This %iterator does not "move".)
  //   visitor_queue_inserter&
  //   operator++()
  //   { return *this; }

  //   /// Simply returns *this.  (This %iterator does not "move".)
  //   visitor_queue_inserter
  //   operator++(int)
  //   { return *this; }

  // private:
  //   visitor_queue* m_vq;
  // };

  void init_visitor_traversal(vertex_locator _source_v) {
    if (0 /*_source_v.owner()*/ == m_world_rank) {
      queue_visitor(visitor_type(_source_v));
    }
    do {
      process_pending_controllers();
      while (!empty()) {
        process_pending_controllers();
        visitor_type this_visitor = pop_top();
        do_visit(this_visitor);
      }
    } while (!empty() || !m_p_mailbox->global_empty());
  }

  void do_visit(visitor_type& this_visitor) {
    ++m_visits;
    vertex_locator v   = this_visitor.vertex;
    bool           ret = this_visitor.visit(*m_ptr_graph, this, m_alg_data);
    if (ret && v.is_delegate_master()) {
      visitor_type v = this_visitor;
      v.vertex.set_bcast(true);  // FIXME:  remove bcast bit from vertex_locator
      m_p_mailbox->send_bcast(v);
    }
  }

  void do_init_visit(visitor_type& this_visitor) {
    ++m_init_visits;
    vertex_locator v = this_visitor.vertex;
    bool ret         = this_visitor.init_visit(*m_ptr_graph, this, m_alg_data);
    if (ret && v.is_delegate_master()) {
      visitor_type v = this_visitor;
      v.vertex.set_bcast(true);  // FIXME:  remove bcast bit from vertex_locator
      m_p_mailbox->send_bcast(v);
    }
  }

  void init_visitor_traversal() {
    auto citr = m_ptr_graph->controller_begin();
    auto vitr = m_ptr_graph->vertices_begin();
    // katric: the graph does not change during the traversal, so the ends are computed once
    auto const cend = m_ptr_graph->controller_end();
    auto const vend = m_ptr_graph->vertices_end();
    progress_start();
    do {
      if (citr != cend) {
        visitor_type v(*citr);
        do_init_visit(v);
        ++citr;
      }
      if (vitr != vend) {
        visitor_type v(*vitr);
        do_init_visit(v);
        ++vitr;
      }
      drain();
      progress();
    } while (citr != cend || vitr != vend || !empty() ||
             !m_p_mailbox->global_empty());
    progress(true);
  }

  void init_visitor_traversal(
      const std::vector<vertex_locator>& local_sources) {
    auto sitr = local_sources.begin();
    do {
      if (sitr != local_sources.end()) {
        visitor_type v(*sitr);
        do_init_visit(v);
        ++sitr;
      }
      process_pending_controllers();
      while (!empty()) {
        process_pending_controllers();
        visitor_type this_visitor = pop_top();
        do_visit(this_visitor);
      }
    } while (sitr != local_sources.end() || !empty() ||
             !m_p_mailbox->global_empty());
  }

  // processes the local queue until it is empty, polling the mailbox
  void drain() {
    process_pending_controllers();
    while (!empty()) {
      process_pending_controllers();
      // a poll below can deliver delegate broadcasts only, which the line above consumes
      if (m_localqueue_owned.empty()) continue;
      visitor_type this_visitor = pop_top();
      do_visit(this_visitor);
      if ((m_visits & 0x3FF) == 0) {
        m_p_mailbox->poll();
        if ((m_visits & 0xFFFF) == 0) progress();
      }
    }
  }

  void queue_visitor(const visitor_type& v) {
    // std::cout << "queue_visitor()" << std::endl;
    if (v.vertex.is_delegate()) {
      local_delegate_visit(v);
    } else {
      if (v.vertex.owner() == uint32_t(m_world_rank)) {
        if (v.pre_visit(m_alg_data)) {
          push(v);
        }
      } else {
        visitor_type vw = v;
        // vw.m_dest = v.vertex.owner();
        m_p_mailbox->send(v.vertex.owner(), vw);
      }
    }
  }

 private:
  // This occurs when the local process first encounters a delegate
  void local_delegate_visit(const visitor_type& v) {
    if (v.pre_visit(m_alg_data)) {
      if (m_ptr_graph->master(v.vertex) == uint32_t(m_world_rank)) {
        // delegate_bcast(v);
        push(v);
        /*  THIS was working, but trying to change how delegates are bcast from
        the master
        visitor_wrapper vw;
        vw.m_visitor = v;
        vw.set_bcast(true);
        m_p_mailbox.bcast(vw, visitor_queue_inserter(this));*/
      } else {  // send interceptable to parent
        uint32_t master_rank = m_ptr_graph->master(v.vertex);
        m_p_mailbox->send(master_rank, v);
        // delegate_parent(v);
      }
    }
  }

  /*oid delegate_parent(const visitor_type& v) {
    uint64_t parent = offset_tree_parent(m_world_size, 2,
  m_ptr_graph->master(v.vertex),
                                m_world_rank);
    visitor_wrapper vw;
    vw.m_visitor = v;
    vw.m_visitor.vertex.set_dest(parent);
    m_p_mailbox.send(parent, vw, visitor_queue_inserter(this));
  }*/

  /*void delegate_bcast(const visitor_type& v) {
    uint32_t root = m_ptr_graph->master(v.vertex);
    uint32_t num_bcast_children = offset_tree_num_children(m_world_size,
                                                           2, root,
                                                           m_world_rank);
    if(num_bcast_children > 0) {
      uint32_t first_bcast_child = offset_tree_first_child(m_world_size,
                                                           2, root,
                                                           m_world_rank);
      for(uint32_t i=0; i<num_bcast_children; ++i) {
        uint32_t child = (first_bcast_child + i)%m_world_size;
        visitor_wrapper vw;
        vw.m_visitor = v;
        vw.m_visitor.vertex.set_dest(child);
        vw.m_visitor.vertex.set_bcast(true);
        m_p_mailbox.send(child, vw, visitor_queue_inserter(this));
      }
    }
  }*/

  void process_pending_controllers() {
    while (!m_local_controller_queue.empty()) {
      TVisitor v = m_local_controller_queue.front();
      m_local_controller_queue.pop();
      v.visit(*m_ptr_graph, this, m_alg_data);
    }
  }

  void handle_mailbox_receive(visitor_type v) {
    if (v.vertex.is_delegate()) {
      if (v.vertex.get_bcast()) {
        // delegate_bcast(vw.m_visitor);
        if (m_ptr_graph->master(v.vertex) == uint32_t(m_world_rank)) {
          // This is because the mailbox bcast returns to self -- this should be
          // fixed!
        } else {
          // vw.m_visitor.pre_visit();
          // push(vw.m_visitor);
          /*  2013.10.11 -- this causes too much recursion in mailbox, trying
          something new....
          vw.m_visitor.visit(*m_ptr_graph, this);
          */
          m_local_controller_queue.push(v);
        }
      } else {
        assert(m_ptr_graph->master(v.vertex) == uint32_t(m_world_rank));
        if (v.pre_visit(m_alg_data)) {
          // if(m_ptr_graph->master(vw.m_visitor.vertex) == m_world_rank) {
          // delegate_bcast(vw.m_visitor);
          push(v);
          /* This was working, trying new way for master bcast
          vw.set_bcast(true);
          vw.set_intercept(false);
          m_p_mailbox.bcast(vw, visitor_queue_inserter(this));
          m_termination_detection.inc_queued(m_world_size);*/
          //} else {
          //  delegate_parent(vw.m_visitor);
          //}
        } else {
        }
      }
    } else {
      assert(v.vertex.owner() == uint32_t(m_world_rank));
      //
      // Now handle owned vertices
      if (v.pre_visit(m_alg_data)) {
        push(v);
      } else {
      }
    }
  }

  void push(const visitor_type& v) {
    // std::cout << "push()" << std::endl;
    /*if(v.vertex.is_delegate()) {
      m_localqueue_delegates.push(v);
    } else {
      m_localqueue_owned.push(v);
    }*/
    m_localqueue_owned.push(v);
  }

  visitor_type pop_top() {
    visitor_type to_return;
    assert(!(m_localqueue_delegates.empty() && m_localqueue_owned.empty()));

    /*if(m_localqueue_delegates.empty()) {
      to_return = m_localqueue_owned.top();
      m_localqueue_owned.pop();
    } else {
      if(m_localqueue_owned.empty()) {
        to_return = m_localqueue_delegates.top();
        m_localqueue_delegates.pop();
      } else {
        if(m_localqueue_delegates.top() < m_localqueue_owned.top()) {
          to_return = m_localqueue_delegates.top();
          m_localqueue_delegates.pop();
        } else {
          to_return = m_localqueue_owned.top();
          m_localqueue_owned.pop();
        }
      }
    }*/
    to_return = m_localqueue_owned.top();
    m_localqueue_owned.pop();
    return to_return;
  }

  bool empty() {
    return m_localqueue_owned.empty() && m_localqueue_delegates.empty() &&
           m_local_controller_queue.empty();
  }

  // diag/progress: with HAVOQGT_PROGRESS_SECONDS > 0, every HAVOQGT_PROGRESS_STRIDE-th rank
  // (default 48, one per SuperMUC node) reports its counters to stderr at that interval
  // and once at the end of the traversal. No communication.
  using progress_clock = std::chrono::steady_clock;

  void progress_start() {
    m_progress_start = progress_clock::now();
    m_progress_next  = m_progress_start;
  }

  void progress(bool final = false) {
    if (m_progress_seconds <= 0 || m_world_rank % m_progress_stride != 0) {
      return;
    }
    auto const now = progress_clock::now();
    if (!final && now < m_progress_next) {
      return;
    }
    m_progress_next =
        now + std::chrono::duration_cast<progress_clock::duration>(
                  std::chrono::duration<double>(m_progress_seconds));
    std::fprintf(stderr,
                 "havoqgt-progress%s rank=%d t=%.1f exchanges=%llu "
                 "last_exchange_total=%llu init_visits=%llu visits=%llu "
                 "queue=%zu sends=%llu bcasts=%llu\n",
                 final ? "-final" : "", m_world_rank,
                 std::chrono::duration<double>(now - m_progress_start).count(),
                 static_cast<unsigned long long>(m_p_mailbox->count_exchanges()),
                 static_cast<unsigned long long>(m_p_mailbox->last_exchange_total()),
                 static_cast<unsigned long long>(m_init_visits),
                 static_cast<unsigned long long>(m_visits),
                 m_localqueue_owned.size(),
                 static_cast<unsigned long long>(m_p_mailbox->local_sends()),
                 static_cast<unsigned long long>(m_p_mailbox->local_bcasts()));
    std::fflush(stderr);
  }

  double                       m_progress_seconds = 0;
  int                          m_progress_stride  = 48;
  progress_clock::time_point   m_progress_start;
  progress_clock::time_point   m_progress_next;
  uint64_t                     m_visits      = 0;
  uint64_t                     m_init_visits = 0;

  /*  void init_visitor_traversal() {
      typedef typename graph_type::vertex_iterator vitr_type;
      std::pair< vitr_type, vitr_type > vitr = vertices(*m_ptr_graph);

      do {
        do {
          do {
            if(vitr.first != vitr.second) {
              uint64_t sampled_vertex = *(vitr.first);
              uint64_t my_rank = m_world_rank;
              if(m_ptr_graph->is_local(vertex(sampled_vertex, *m_ptr_graph))) {
                sampled_vertex |= (my_rank << owner_shift);
                queue_visitor( visitor_type( sampled_vertex ) );
              }
              ++vitr.first;
            }
            while(!empty()) {
              visitor_type this_visitor = top(); pop();
              vertex_locator v = this_visitor.vertex;
              this_visitor.visit((*m_ptr_graph)[v], *m_ptr_graph, this);
              m_termination_detection.inc_completed();
            }
         } while( vitr.first != vitr.second);
          m_p_mailbox.flush_buffers_if_idle();
        } while(!m_p_mailbox.is_idle() );
      } while(!m_termination_detection.test_for_termination());
    }*/

  mailbox_type*        m_p_mailbox;
  local_queue_type     m_localqueue_owned;
  local_queue_type     m_localqueue_delegates;
  TGraph*              m_ptr_graph;
  std::queue<TVisitor> m_local_controller_queue;
  AlgData&             m_alg_data;
  int                  m_world_rank;
  int                  m_world_size;
};

template <typename TVisitor, template <typename T> class Queue, typename TGraph,
          typename AlgData>
visitor_queue<TVisitor, Queue, TGraph, AlgData> create_visitor_queue(
    TGraph* g, AlgData& alg_data) {
  typedef visitor_queue<TVisitor, Queue, TGraph, AlgData> visitor_queue_type;
  visitor_queue_type vq(g, alg_data);
  return vq;
}

}  // namespace havoqgt

#endif  // HAVOQGT_MPI_VISITOR_QUEUE_HPP_INCLUDED
