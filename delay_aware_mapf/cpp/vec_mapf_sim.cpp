// cpp/vec_mapf_sim.cpp
// C++20 + OpenMP + nanobind Vectorized Simulator (Specification v2.0 Parity)
//
// Exact semantic parity with src/py_mapf_sim.py:
//  - Stateless SplitMix64 domain-separated paired event keys + fixture hooks (T04)
//  - Temporal vertex & undirected-edge interval conflict detection + fixed-point
//    cancellation cascade + optional terminate_on_collision & invariant checks (T06, R4)
//  - One-time goal milestone, team completion bonus, final-arrival SoC, configured-gamma
//    duration-consistent heuristic shaping (T07, T24, R5)
//  - Explicit arrival-tick packet queue (MAX_DELAY_SUPPORTED=64), (tx_tick, seq) freshness,
//    iid/burst/asymmetric/out_of_order channel modes, byte counters (T08, T35)
//  - Strict zero-privilege-leakage actor observations (T09)
//  - Epoch-stamped D* Lite with convergence status, preserved pending work, detour repair (T10)
//  - Uncapped temporal forward reachable-set (T-FRS) risk filter over [t, t+d_max] with
//    17x17 L1-cache local stencil & full-grid fallback for k > 8, plus 3-state filter status (T14-T19)

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nb = nanobind;

constexpr int W_RAD = 5;
constexpr int WIN = 2 * W_RAD + 1;          // 11
constexpr int K_PATCH = 8;
constexpr int PATCH = 2 * K_PATCH + 1;      // 17
constexpr int MAX_DELAY_SUPPORTED = 64;
constexpr int K_NBR = 12;
constexpr int NBR_DIM = 10;
constexpr int PROP_DIM = 5;
constexpr int GLOBAL_CTX_DIM = 5;
constexpr int NUM_ACTIONS = 5;
constexpr float INF_F = 1e9f;
constexpr int PACKET_BYTES = 18;

constexpr int DY[NUM_ACTIONS] = {-1, 1, 0, 0, 0};
constexpr int DX[NUM_ACTIONS] = {0, 0, 1, -1, 0};

constexpr uint8_t FILTER_STATUS_OK = 0;
constexpr uint8_t FILTER_STATUS_SOFT_RELAX = 1;
constexpr uint8_t FILTER_STATUS_HARD_INFEASIBLE = 2;

constexpr uint8_t TERM_NONE = 0;
constexpr uint8_t TERM_TASK_COMPLETED = 1;
constexpr uint8_t TERM_SAFETY_FAILURE = 2;
constexpr uint8_t TERM_TRUNCATED = 3;

constexpr uint64_t STREAM_MAP = 0x1111111111111111ULL;
constexpr uint64_t STREAM_TASK = 0x2222222222222222ULL;
constexpr uint64_t STREAM_DUR = 0x3333333333333333ULL;
constexpr uint64_t STREAM_CHAN_DROP = 0x4444444444444444ULL;
constexpr uint64_t STREAM_CHAN_DELAY = 0x5555555555555555ULL;
constexpr uint64_t STREAM_BURST = 0x6666666666666666ULL;

inline uint64_t splitmix64(uint64_t x) {
    uint64_t z = x + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t hash_key(uint64_t seed, uint64_t stream, uint64_t a, uint64_t b = 0, uint64_t c = 0) {
    uint64_t h = splitmix64(seed ^ stream);
    h = splitmix64(h ^ a);
    h = splitmix64(h ^ b);
    h = splitmix64(h ^ c);
    return h;
}

inline float u64_to_unit_float(uint64_t u) {
    return static_cast<float>((u >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

inline int u64_to_randint(uint64_t u, int lo, int hi) {
    if (hi <= lo) return lo;
    return lo + static_cast<int>(u % static_cast<uint64_t>(hi - lo + 1));
}

inline int dir_from_delta(int dy, int dx) {
    if (dy == -1 && dx == 0) return 0;
    if (dy == 1 && dx == 0) return 1;
    if (dy == 0 && dx == 1) return 2;
    if (dy == 0 && dx == -1) return 3;
    return 4;
}

inline int compute_max_transitions(int dt_free, int d_min) {
    if (dt_free <= 0) return 0;
    return 1 + ((dt_free - 1) / std::max(1, d_min));
}

struct FastRNG {
    uint64_t s;
    explicit FastRNG(uint64_t seed = 42)
        : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline float uniform() { return u64_to_unit_float(next_u64()); }
    inline int randint(int lo, int hi) { return u64_to_randint(next_u64(), lo, hi); }
};

// =============================================================================
// 1. Epoch-Stamped D* Lite Solver with Explicit Convergence Status (T10)
// =============================================================================
struct DStarKey {
    float k1, k2;
    inline bool operator<(const DStarKey& o) const {
        return (k1 < o.k1 - 1e-5f) ||
               (std::abs(k1 - o.k1) <= 1e-5f && k2 < o.k2 - 1e-5f);
    }
};

struct DStarLiteSolver {
    int32_t H = 0, W = 0;
    int32_t s_start = 0, s_last = 0, s_goal = 0;
    float km = 0.0f;
    uint32_t epoch = 1;
    bool last_converged = true;
    int last_pops = 0;
    int64_t total_pops = 0;
    int64_t budget_exhausted_count = 0;

    std::vector<float> g, rhs;
    std::vector<uint32_t> cell_epoch;
    std::vector<int32_t> heap_pos, heap_cell;
    std::vector<DStarKey> heap_key;
    int32_t heap_size = 0;

    void allocate(int32_t h, int32_t w) {
        H = h;
        W = w;
        const int32_t sz = H * W;
        g.assign(sz, INF_F);
        rhs.assign(sz, INF_F);
        cell_epoch.assign(sz, 0);
        heap_pos.assign(sz, -1);
        heap_cell.assign(sz, 0);
        heap_key.assign(sz, {INF_F, INF_F});
        heap_size = 0;
        epoch = 1;
        last_converged = true;
        last_pops = 0;
        total_pops = 0;
        budget_exhausted_count = 0;
    }

    inline float h_dist(int32_t u, int32_t v) const {
        return static_cast<float>(std::abs(u / W - v / W) + std::abs(u % W - v % W));
    }

    inline void ensure_init(int32_t u) {
        if (cell_epoch[u] != epoch) {
            cell_epoch[u] = epoch;
            g[u] = INF_F;
            rhs[u] = INF_F;
            heap_pos[u] = -1;
        }
    }

    inline float get_g(int32_t u) const { return (cell_epoch[u] == epoch) ? g[u] : INF_F; }
    inline float get_rhs(int32_t u) const { return (cell_epoch[u] == epoch) ? rhs[u] : INF_F; }
    inline bool is_start_consistent(int32_t cur_pos) const {
        return std::abs(get_g(cur_pos) - get_rhs(cur_pos)) <= 1e-5f;
    }

    inline DStarKey calc_key(int32_t u) const {
        float m = std::min(get_g(u), get_rhs(u));
        return {m + h_dist(s_start, u) + km, m};
    }

    inline void swap_heap(int32_t a, int32_t b) {
        std::swap(heap_cell[a], heap_cell[b]);
        std::swap(heap_key[a], heap_key[b]);
        heap_pos[heap_cell[a]] = a;
        heap_pos[heap_cell[b]] = b;
    }

    void sift_up(int32_t idx) {
        while (idx > 0) {
            int32_t p = (idx - 1) >> 1;
            if (heap_key[idx] < heap_key[p]) {
                swap_heap(idx, p);
                idx = p;
            } else break;
        }
    }

    void sift_down(int32_t idx) {
        while (true) {
            int32_t l = (idx << 1) + 1;
            int32_t r = l + 1;
            int32_t best = idx;
            if (l < heap_size && heap_key[l] < heap_key[best]) best = l;
            if (r < heap_size && heap_key[r] < heap_key[best]) best = r;
            if (best != idx) {
                swap_heap(idx, best);
                idx = best;
            } else break;
        }
    }

    void heap_upsert(int32_t u, DStarKey k) {
        ensure_init(u);
        int32_t pos = heap_pos[u];
        if (pos == -1) {
            pos = heap_size++;
            heap_cell[pos] = u;
            heap_key[pos] = k;
            heap_pos[u] = pos;
            sift_up(pos);
        } else {
            DStarKey old = heap_key[pos];
            heap_key[pos] = k;
            if (k < old) sift_up(pos);
            else sift_down(pos);
        }
    }

    void heap_remove(int32_t u) {
        if (cell_epoch[u] != epoch || heap_pos[u] == -1) return;
        int32_t pos = heap_pos[u];
        int32_t last = --heap_size;
        heap_pos[u] = -1;
        if (pos < last) {
            heap_cell[pos] = heap_cell[last];
            heap_key[pos] = heap_key[last];
            heap_pos[heap_cell[pos]] = pos;
            sift_up(pos);
            sift_down(pos);
        }
    }

    void reset(int32_t start_idx, int32_t goal_idx) {
        if (++epoch == 0) {
            std::fill(cell_epoch.begin(), cell_epoch.end(), 0);
            epoch = 1;
        }
        heap_size = 0;
        km = 0.0f;
        s_start = s_last = start_idx;
        s_goal = goal_idx;
        last_converged = false;
        last_pops = 0;
        ensure_init(s_goal);
        rhs[s_goal] = 0.0f;
        heap_upsert(s_goal, {h_dist(s_start, s_goal), 0.0f});
    }

    inline void advance_start(int32_t cur_pos) {
        if (cur_pos != s_last) {
            km += h_dist(s_last, cur_pos);
            s_last = cur_pos;
        }
        s_start = cur_pos;
    }

    void update_vertex(int32_t u, const uint8_t* belief_map) {
        ensure_init(u);
        if (u != s_goal) {
            float best = INF_F;
            if (belief_map[u] != 1) {
                int uy = u / W, ux = u % W;
                for (int d = 0; d < 4; ++d) {
                    int ny = uy + DY[d], nx = ux + DX[d];
                    if (ny >= 0 && ny < H && nx >= 0 && nx < W) {
                        int32_t v = ny * W + nx;
                        if (belief_map[v] != 1) best = std::min(best, 1.0f + get_g(v));
                    }
                }
            }
            rhs[u] = best;
        }
        if (std::abs(g[u] - rhs[u]) > 1e-5f) heap_upsert(u, calc_key(u));
        else heap_remove(u);
    }

    void notify_new_wall(int32_t wall_idx, int32_t cur_pos, const uint8_t* belief_map) {
        advance_start(cur_pos);
        update_vertex(wall_idx, belief_map);
        int wy = wall_idx / W, wx = wall_idx % W;
        for (int d = 0; d < 4; ++d) {
            int ny = wy + DY[d], nx = wx + DX[d];
            if (ny >= 0 && ny < H && nx >= 0 && nx < W) update_vertex(ny * W + nx, belief_map);
        }
    }

    bool compute_shortest_path(int32_t cur_pos, const uint8_t* belief_map, int max_pops = 1024) {
        advance_start(cur_pos);
        int pops = 0;
        bool converged = false;
        while (true) {
            DStarKey k_start = calc_key(s_start);
            bool start_consistent = (std::abs(get_g(s_start) - get_rhs(s_start)) <= 1e-5f);
            if (heap_size == 0 || (!(heap_key[0] < k_start) && start_consistent)) {
                converged = true;
                break;
            }
            if (pops >= max_pops) {
                converged = false;
                ++budget_exhausted_count;
                break;
            }
            DStarKey k_top = heap_key[0];
            int32_t u = heap_cell[0];
            DStarKey k_new = calc_key(u);
            if (k_top < k_new) {
                heap_upsert(u, k_new);
                continue;
            }
            heap_remove(u);
            ++pops;
            ensure_init(u);
            int uy = u / W, ux = u % W;
            if (g[u] > rhs[u]) {
                g[u] = rhs[u];
                for (int d = 0; d < 4; ++d) {
                    int ny = uy + DY[d], nx = ux + DX[d];
                    if (ny >= 0 && ny < H && nx >= 0 && nx < W) update_vertex(ny * W + nx, belief_map);
                }
            } else {
                g[u] = INF_F;
                update_vertex(u, belief_map);
                for (int d = 0; d < 4; ++d) {
                    int ny = uy + DY[d], nx = ux + DX[d];
                    if (ny >= 0 && ny < H && nx >= 0 && nx < W) update_vertex(ny * W + nx, belief_map);
                }
            }
        }
        last_converged = converged;
        last_pops = pops;
        total_pops += pops;
        return converged;
    }
};

// =============================================================================
// 2. Packet, Explicit Event Queue, and Environment State
// =============================================================================
struct Packet {
    int16_t src_y = 0, src_x = 0;
    int16_t dst_y = 0, dst_x = 0;
    uint8_t rem_transit = 0;
    uint8_t prev_act = 4;
    int32_t tx_tick = -1;
    int32_t seq = -1;
    uint8_t valid = 0;
};

struct InflightEntry {
    int16_t rx_i;
    int16_t tx_j;
    Packet pkt;
};

struct EpisodeStats {
    int64_t primary_conflicts = 0;
    int64_t primary_vertex_conflicts = 0;
    int64_t primary_edge_conflicts = 0;
    int64_t arbitration_cancellations = 0;
    int64_t wall_clip_attempts = 0;
    int64_t broadcasts_generated = 0;
    int64_t link_attempts = 0;
    int64_t packets_delivered = 0;
    int64_t fresh_updates_accepted = 0;
    int64_t bytes_transmitted = 0;
    int64_t soft_relax_events = 0;
    int64_t hard_infeasible_events = 0;
    int64_t dstar_budget_exhausted = 0;
    int64_t dstar_total_pops = 0;
};

struct EnvState {
    int32_t H = 0, W = 0, N = 0, tick = 0, max_ticks = 256;
    uint64_t master_seed = 42, episode_seed = 42, episode_idx = 0;
    float env_p_drop = 0.2f;
    int32_t env_tau_max = 3;
    std::string channel_mode = "iid";

    int32_t last_primary_conflicts = 0;
    int32_t last_primary_vertex_conflicts = 0;
    int32_t last_primary_edge_conflicts = 0;
    int32_t last_arbitration_cancellations = 0;
    int32_t last_wall_clips = 0;
    uint8_t all_at_goal = 0;
    uint8_t term_reason = TERM_NONE;

    FastRNG rng_map, rng_task, rng_dur, rng_chan;
    std::unordered_map<int64_t, int> dur_fixture;
    std::unordered_map<int64_t, std::pair<bool, int>> chan_fixture;

    std::vector<uint8_t> true_grid, primary_collided, arb_cancelled, tx_flag, burst_bad_state;
    std::vector<int16_t> cell_occ, pos_y, pos_x, goal_y, goal_x, dst_y, dst_x;
    std::vector<uint8_t> exec_action, rem_transit, total_duration, reached_goal_once;
    std::vector<int32_t> final_arrival_tick, tx_seq, unheard_neighbors;
    std::vector<uint8_t> filter_status, belief_maps, map_dirty, dstar_converged;
    std::vector<float> action_risks, oracle_dist, ema_missing;
    std::vector<int32_t> bfs_queue;
    std::vector<uint8_t> bfs_vis;

    std::vector<Packet> last_rx;
    std::unordered_map<int32_t, std::vector<InflightEntry>> inflight_queue;
    std::vector<DStarLiteSolver> planners;
    EpisodeStats stats;

    void allocate(int32_t h, int32_t w, int32_t n, uint64_t seed) {
        H = h; W = w; N = n;
        master_seed = seed;
        episode_seed = seed;
        episode_idx = 0;
        rng_map = FastRNG(hash_key(seed, STREAM_MAP, 0));
        rng_task = FastRNG(hash_key(seed, STREAM_TASK, 0));
        rng_dur = FastRNG(hash_key(seed, STREAM_DUR, 0));
        rng_chan = FastRNG(hash_key(seed, STREAM_CHAN_DROP, 0));

        true_grid.assign(H * W, 0);
        cell_occ.assign(H * W, -1);
        primary_collided.assign(N, 0);
        arb_cancelled.assign(N, 0);
        tx_flag.assign(N, 0);
        tx_seq.assign(N, 0);
        burst_bad_state.assign(N * N, 0);

        pos_y.assign(N, 0); pos_x.assign(N, 0);
        goal_y.assign(N, 0); goal_x.assign(N, 0);
        dst_y.assign(N, 0); dst_x.assign(N, 0);
        exec_action.assign(N, 4);
        rem_transit.assign(N, 0);
        total_duration.assign(N, 1);
        reached_goal_once.assign(N, 0);
        final_arrival_tick.assign(N, -1);

        filter_status.assign(N, 0);
        action_risks.assign(N * NUM_ACTIONS, 0.0f);
        unheard_neighbors.assign(N, 0);
        belief_maps.assign(static_cast<size_t>(N) * H * W, 2);
        map_dirty.assign(N, 0);
        dstar_converged.assign(N, 1);
        oracle_dist.assign(static_cast<size_t>(N) * H * W, INF_F);
        bfs_queue.assign(H * W, 0);
        bfs_vis.assign(H * W, 0);

        last_rx.assign(N * N, Packet{});
        ema_missing.assign(N * N, 0.0f);
        inflight_queue.clear();
        planners.resize(N);
        for (int i = 0; i < N; ++i) planners[i].allocate(H, W);
    }

    void compute_oracle_bfs(int i) {
        float* dist = oracle_dist.data() + static_cast<size_t>(i) * H * W;
        std::fill(dist, dist + H * W, INF_F);
        int g_idx = goal_y[i] * W + goal_x[i];
        if (true_grid[g_idx] == 1) return;
        int head = 0, tail = 0;
        dist[g_idx] = 0.0f;
        bfs_queue[tail++] = g_idx;
        while (head < tail) {
            int u = bfs_queue[head++];
            float nd = dist[u] + 1.0f;
            int uy = u / W, ux = u % W;
            for (int d = 0; d < 4; ++d) {
                int ny = uy + DY[d], nx = ux + DX[d];
                if (ny >= 0 && ny < H && nx >= 0 && nx < W) {
                    int v = ny * W + nx;
                    if (true_grid[v] == 0 && dist[v] > nd) {
                        dist[v] = nd;
                        bfs_queue[tail++] = v;
                    }
                }
            }
        }
    }
};

// =============================================================================
// 3. Pairwise Temporal Conflict Detection (Specification Section 3)
// =============================================================================
static std::pair<int, int> detect_conflicts_pairwise(
    int N, int W,
    const std::vector<int16_t>& pos_y, const std::vector<int16_t>& pos_x,
    const std::vector<int16_t>& dst_y, const std::vector<int16_t>& dst_x,
    const std::vector<uint8_t>& rem,
    std::vector<uint8_t>& conf_flags
) {
    std::fill(conf_flags.begin(), conf_flags.end(), 0);
    int v_cnt = 0, e_cnt = 0;
    for (int i = 0; i < N; ++i) {
        int ui = pos_y[i] * W + pos_x[i];
        int vi = dst_y[i] * W + dst_x[i];
        bool mi = (vi != ui);
        bool hi = (!mi) || (rem[i] > 1);
        for (int j = i + 1; j < N; ++j) {
            int uj = pos_y[j] * W + pos_x[j];
            int vj = dst_y[j] * W + dst_x[j];
            bool mj = (vj != uj);
            bool hj = (!mj) || (rem[j] > 1);
            bool is_edge = mi && mj && (ui == vj) && (vi == uj);
            bool is_vert = (mi && mj && vi == vj)
                        || (mi && hj && vi == uj)
                        || (mj && hi && vj == ui)
                        || (hi && hj && ui == uj);
            if (is_edge) {
                ++e_cnt;
                conf_flags[i] = 1;
                conf_flags[j] = 1;
            } else if (is_vert) {
                ++v_cnt;
                conf_flags[i] = 1;
                conf_flags[j] = 1;
            }
        }
    }
    return {v_cnt, e_cnt};
}

// =============================================================================
// 4. Uncapped Temporal Belief Propagation & Two-Tier Risk Filter (T14-T19)
// =============================================================================
static void compute_obs_and_shield(
    EnvState& env,
    int i,
    int d_min,
    int d_max,
    float alpha,
    float eta,
    float* obs_grid_i,
    float* obs_nbr_i,
    float* obs_prop_i,
    uint8_t* action_mask_i,
    const std::string& filter_mode = "aware",
    const std::string& risk_agg = "noisy_or",
    bool horizon_aware = true
) {
    const int H = env.H, W = env.W, N = env.N;
    const uint8_t* bmap = env.belief_maps.data() + static_cast<size_t>(i) * H * W;
    const int py = env.pos_y[i], px = env.pos_x[i];
    const float d_max_f = std::max(1.0f, static_cast<float>(d_max));
    const int H_move = horizon_aware ? std::max(1, d_max) : 1;

    std::fill(obs_grid_i, obs_grid_i + 6 * WIN * WIN, 0.0f);
    float prob_free[WIN][WIN];
    uint8_t hard_block[WIN][WIN];
    for (int r = 0; r < WIN; ++r)
        for (int c = 0; c < WIN; ++c) { prob_free[r][c] = 1.0f; hard_block[r][c] = 0; }

    const float h_ego = env.planners[i].get_g(py * W + px);
    for (int dr = -W_RAD; dr <= W_RAD; ++dr) {
        for (int dc = -W_RAD; dc <= W_RAD; ++dc) {
            int gy = py + dr, gx = px + dc;
            int idx = (dr + W_RAD) * WIN + (dc + W_RAD);
            if (gy < 0 || gy >= H || gx < 0 || gx >= W) {
                obs_grid_i[0 * WIN * WIN + idx] = 1.0f;
                continue;
            }
            uint8_t cell = bmap[gy * W + gx];
            if (cell == 1) obs_grid_i[0 * WIN * WIN + idx] = 1.0f;
            if (cell == 2) obs_grid_i[1 * WIN * WIN + idx] = 1.0f;
            if (cell != 1 && h_ego < INF_F * 0.5f) {
                float hv = env.planners[i].get_g(gy * W + gx);
                if (hv < INF_F * 0.5f) {
                    obs_grid_i[2 * WIN * WIN + idx] = std::clamp((h_ego - hv) / static_cast<float>(W_RAD), -1.0f, 1.0f);
                }
            }
            if (gy == env.goal_y[i] && gx == env.goal_x[i]) obs_grid_i[5 * WIN * WIN + idx] = 1.0f;
        }
    }

    uint8_t hard_ok[NUM_ACTIONS] = {1, 1, 1, 1, 1};
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        int ny = py + DY[a], nx = px + DX[a];
        if (ny < 0 || ny >= H || nx < 0 || nx >= W || bmap[ny * W + nx] == 1) hard_ok[a] = 0;
    }

    float free_prod[NUM_ACTIONS] = {1.f, 1.f, 1.f, 1.f, 1.f};
    float risk_sum[NUM_ACTIONS] = {0.f, 0.f, 0.f, 0.f, 0.f};
    uint8_t frs_blocked[NUM_ACTIONS] = {0, 0, 0, 0, 0};

    std::fill(obs_nbr_i, obs_nbr_i + K_NBR * NBR_DIM, 0.0f);
    struct NbrCand { int dist; int j; };
    std::vector<NbrCand> cands;
    cands.reserve(N);
    int unheard = 0;

    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        const Packet& pkt = env.last_rx[i * N + j];
        if (!pkt.valid) { ++unheard; continue; }

        const int dt = std::max(0, env.tick - pkt.tx_tick);
        const int sy = pkt.src_y, sx = pkt.src_x;
        const int dy_p = pkt.dst_y, dx_p = pkt.dst_x;
        const int rem_tx = pkt.rem_transit;
        const bool in_transit_at_tx = (rem_tx > 0 && (dy_p != sy || dx_p != sx));

        const int t_arr = in_transit_at_tx ? (pkt.tx_tick + rem_tx) : pkt.tx_tick;
        const int ay = in_transit_at_tx ? dy_p : sy;
        const int ax = in_transit_at_tx ? dx_p : sx;
        const int rem_now = in_transit_at_tx ? std::max(0, t_arr - env.tick) : 0;

        const int ref_y = (rem_now > 0) ? sy : ay;
        const int ref_x = (rem_now > 0) ? sx : ax;
        const int manh_ref = std::abs(ref_y - py) + std::abs(ref_x - px);
        if (manh_ref <= 2 * W_RAD + K_PATCH) cands.push_back({manh_ref, j});

        // Tier-1 hard safety for committed ongoing transit (rem_now > 0)
        if (rem_now > 0 && filter_mode != "none") {
            int r_dst = dy_p - py + W_RAD, c_dst = dx_p - px + W_RAD;
            if (r_dst >= 0 && r_dst < WIN && c_dst >= 0 && c_dst < WIN) hard_block[r_dst][c_dst] = 1;
            if (rem_now > 1) {
                int r_src = sy - py + W_RAD, c_src = sx - px + W_RAD;
                if (r_src >= 0 && r_src < WIN && c_src >= 0 && c_src < WIN) hard_block[r_src][c_src] = 1;
            }
            for (int a = 0; a < NUM_ACTIONS; ++a) {
                int ny = py + DY[a], nx = px + DX[a];
                bool mov_a = (a < 4);
                bool v_dst = (ny == dy_p && nx == dx_p);
                bool v_src = mov_a && (rem_now > 1) && (ny == sy && nx == sx);
                bool e_swap = mov_a && (ny == sy && nx == sx && dy_p == py && dx_p == px);
                if (v_dst || v_src || e_swap) {
                    hard_ok[a] = 0;
                    frs_blocked[a] = 1;
                }
            }
        }

        if (filter_mode == "none") continue;

        if (filter_mode == "blind") {
            int j_ny = in_transit_at_tx ? dy_p : (sy + DY[pkt.prev_act]);
            int j_nx = in_transit_at_tx ? dx_p : (sx + DX[pkt.prev_act]);
            if (j_ny < 0 || j_ny >= H || j_nx < 0 || j_nx >= W || bmap[j_ny * W + j_nx] == 1) {
                j_ny = sy; j_nx = sx;
            }
            int r_j = j_ny - py + W_RAD, c_j = j_nx - px + W_RAD;
            if (r_j >= 0 && r_j < WIN && c_j >= 0 && c_j < WIN) {
                prob_free[r_j][c_j] = 0.0f;
                hard_block[r_j][c_j] = 1;
            }
            for (int a = 0; a < NUM_ACTIONS; ++a) {
                int ny = py + DY[a], nx = px + DX[a];
                bool v_coll = (ny == j_ny && nx == j_nx);
                bool e_swap = (a < 4) && (ny == sy && nx == sx && j_ny == py && j_nx == px);
                if (v_coll || e_swap) { free_prod[a] = 0.0f; risk_sum[a] = 1.0f; }
            }
            continue;
        }

        std::vector<int> k_by_h(H_move + 1, 0);
        for (int h = 1; h <= H_move; ++h) {
            k_by_h[h] = compute_max_transitions((env.tick + h) - t_arr, d_min);
        }
        const int k_max_h = k_by_h[H_move];
        const int manh_anc = std::abs(ay - py) + std::abs(ax - px);
        if (rem_now == 0 && manh_anc > k_max_h + W_RAD + 1) continue;
        if (rem_now > 0 && std::min(manh_ref, manh_anc) > k_max_h + W_RAD + 2) continue;

        std::string pred_mode = "aware";
        float eff_alpha = alpha;
        int first_dir = -1;
        if (filter_mode == "uniform") {
            pred_mode = "uniform";
            eff_alpha = 0.0f;
        } else if (filter_mode == "kinematic") {
            pred_mode = "kinematic";
            eff_alpha = 1.0f;
            first_dir = in_transit_at_tx ? dir_from_delta(dy_p - sy, dx_p - sx) : static_cast<int>(pkt.prev_act);
        } else {
            first_dir = in_transit_at_tx ? dir_from_delta(dy_p - sy, dx_p - sx) : static_cast<int>(pkt.prev_act);
        }

        const bool use_local = (k_max_h <= K_PATCH);
        const int GH = use_local ? PATCH : H;
        const int GW = use_local ? PATCH : W;
        const int off_y = use_local ? (ay - K_PATCH) : 0;
        const int off_x = use_local ? (ax - K_PATCH) : 0;
        const int cy = ay - off_y, cx = ax - off_x;
        const int eff_k = use_local ? k_max_h : std::min(k_max_h, H * W);

        std::vector<uint8_t> passable(GH * GW, 0);
        std::vector<float> inv_deg(GH * GW, 0.0f);
        for (int r = 0; r < GH; ++r) {
            int gy = r + off_y;
            if (gy < 0 || gy >= H) continue;
            for (int c = 0; c < GW; ++c) {
                int gx = c + off_x;
                if (gx >= 0 && gx < W && bmap[gy * W + gx] != 1) passable[r * GW + c] = 1;
            }
        }
        for (int r = 0; r < GH; ++r) {
            for (int c = 0; c < GW; ++c) {
                int idx = r * GW + c;
                if (!passable[idx]) continue;
                int deg = 1;
                if (r > 0 && passable[(r - 1) * GW + c]) ++deg;
                if (r + 1 < GH && passable[(r + 1) * GW + c]) ++deg;
                if (c > 0 && passable[r * GW + (c - 1)]) ++deg;
                if (c + 1 < GW && passable[r * GW + (c + 1)]) ++deg;
                inv_deg[idx] = 1.0f / static_cast<float>(deg);
            }
        }

        std::vector<std::vector<float>> beliefs(eff_k + 1, std::vector<float>(GH * GW, 0.0f));
        if (cy >= 0 && cy < GH && cx >= 0 && cx < GW && passable[cy * GW + cx]) {
            beliefs[0][cy * GW + cx] = 1.0f;
        }
        for (int s = 1; s <= eff_k; ++s) {
            const auto& cur = beliefs[s - 1];
            auto& nxt = beliefs[s];
            if (s == 1 && first_dir >= 0 && (pred_mode == "aware" || pred_mode == "kinematic") && eff_alpha > 0.0f) {
                int ir = cy + DY[first_dir], ic = cx + DX[first_dir];
                bool iok = (ir >= 0 && ir < GH && ic >= 0 && ic < GW && passable[ir * GW + ic]);
                if (pred_mode == "kinematic") {
                    if (iok) nxt[ir * GW + ic] = 1.0f;
                    else if (passable[cy * GW + cx]) nxt[cy * GW + cx] = 1.0f;
                } else {
                    float uw = iok ? (1.0f - eff_alpha) * inv_deg[cy * GW + cx] : inv_deg[cy * GW + cx];
                    if (iok) nxt[ir * GW + ic] += eff_alpha;
                    nxt[cy * GW + cx] += uw;
                    for (int d = 0; d < 4; ++d) {
                        int nr = cy + DY[d], nc = cx + DX[d];
                        if (nr >= 0 && nr < GH && nc >= 0 && nc < GW && passable[nr * GW + nc]) {
                            nxt[nr * GW + nc] += uw;
                        }
                    }
                }
            } else if (pred_mode == "kinematic") {
                int d_use = (first_dir >= 0) ? first_dir : 4;
                for (int r = 0; r < GH; ++r) {
                    for (int c = 0; c < GW; ++c) {
                        float val = cur[r * GW + c];
                        if (val <= 1e-7f) continue;
                        int nr = r + DY[d_use], nc = c + DX[d_use];
                        if (nr >= 0 && nr < GH && nc >= 0 && nc < GW && passable[nr * GW + nc]) {
                            nxt[nr * GW + nc] += val;
                        } else {
                            nxt[r * GW + c] += val;
                        }
                    }
                }
            } else {
                for (int r = 0; r < GH; ++r) {
                    for (int c = 0; c < GW; ++c) {
                        int idx = r * GW + c;
                        if (!passable[idx]) continue;
                        float mass = cur[idx] * inv_deg[idx];
                        if (r > 0 && passable[(r - 1) * GW + c]) mass += cur[(r - 1) * GW + c] * inv_deg[(r - 1) * GW + c];
                        if (r + 1 < GH && passable[(r + 1) * GW + c]) mass += cur[(r + 1) * GW + c] * inv_deg[(r + 1) * GW + c];
                        if (c > 0 && passable[r * GW + (c - 1)]) mass += cur[r * GW + (c - 1)] * inv_deg[r * GW + (c - 1)];
                        if (c + 1 < GW && passable[r * GW + (c + 1)]) mass += cur[r * GW + (c + 1)] * inv_deg[r * GW + (c + 1)];
                        nxt[idx] = mass;
                    }
                }
            }
        }

        auto get_b = [&](int step_idx, int gy, int gx) -> float {
            int sc = std::min(step_idx, eff_k);
            int r = gy - off_y, c = gx - off_x;
            if (r >= 0 && r < GH && c >= 0 && c < GW) return beliefs[sc][r * GW + c];
            return 0.0f;
        };
        auto get_inv_deg = [&](int gy, int gx) -> float {
            int r = gy - off_y, c = gx - off_x;
            if (r >= 0 && r < GH && c >= 0 && c < GW) return inv_deg[r * GW + c];
            return 0.0f;
        };

        // Accumulate into FoV occupancy belief channel
        for (int dr = -W_RAD; dr <= W_RAD; ++dr) {
            int gy = py + dr;
            if (gy < 0 || gy >= H) continue;
            for (int dc = -W_RAD; dc <= W_RAD; ++dc) {
                int gx = px + dc;
                if (gx < 0 || gx >= W) continue;
                float p_cell = 0.0f;
                for (int h = 1; h <= H_move; ++h) {
                    if (in_transit_at_tx && env.tick + h <= t_arr) {
                        if ((gy == dy_p && gx == dx_p) || ((env.tick + h < t_arr) && gy == sy && gx == sx)) {
                            p_cell = 1.0f;
                            break;
                        }
                    } else {
                        p_cell = std::max(p_cell, get_b(k_by_h[h], gy, gx));
                    }
                }
                if (p_cell > 1e-9f) prob_free[dr + W_RAD][dc + W_RAD] *= (1.0f - std::min(1.0f, p_cell));
            }
        }

        // Per-action multi-tick risk over [t, t + H_ego(a)]
        for (int a = 0; a < NUM_ACTIONS; ++a) {
            if (!hard_ok[a]) continue;
            int ny = py + DY[a], nx = px + DX[a];
            int h_ego = (a == 4) ? 1 : H_move;
            float p_hit_j = 0.0f;
            bool reach_hit = false;

            for (int h = 1; h <= h_ego; ++h) {
                int tick_h = env.tick + h;
                if (in_transit_at_tx && tick_h <= t_arr) {
                    bool holds_src_j = (tick_h < t_arr);
                    if ((ny == dy_p && nx == dx_p) || (a < 4 && holds_src_j && ny == sy && nx == sx)) {
                        p_hit_j = 1.0f; reach_hit = true; break;
                    }
                    if (a < 4 && h < h_ego && ((py == dy_p && px == dx_p) || (holds_src_j && py == sy && px == sx))) {
                        p_hit_j = 1.0f; reach_hit = true; break;
                    }
                    continue;
                }
                float w_dst_h = 1.0f;
                float w_src_h = (a < 4 && h < h_ego) ? 1.0f : 0.0f;
                if (a < 4 && d_max > d_min) {
                    float span = static_cast<float>(d_max - d_min + 1);
                    w_dst_h = std::clamp(static_cast<float>(d_max - std::max(h, d_min) + 1) / span, 0.0f, 1.0f);
                    w_src_h = (h < h_ego) ? std::clamp(static_cast<float>(d_max - h) / span, 0.0f, 1.0f) : 0.0f;
                }
                int k_h = k_by_h[h];
                float p_v_raw = get_b(k_h, ny, nx);
                if (p_v_raw > 0.0f) reach_hit = true;
                float p_v = w_dst_h * p_v_raw;

                float p_e = 0.0f;
                if (a < 4 && k_h >= 1) {
                    float p_prev = get_b(k_h - 1, ny, nx);
                    if (p_prev > 0.0f) {
                        reach_hit = true;
                        float t_back = get_inv_deg(ny, nx);
                        if (k_h == 1 && ny == ay && nx == ax && first_dir >= 0 && pred_mode == "aware") {
                            int ir_g = ay + DY[first_dir], ic_g = ax + DX[first_dir];
                            bool iok = (ir_g >= 0 && ir_g < H && ic_g >= 0 && ic_g < W && bmap[ir_g * W + ic_g] != 1);
                            float uw = iok ? (1.0f - eff_alpha) * t_back : t_back;
                            t_back = uw + ((iok && py == ir_g && px == ic_g) ? eff_alpha : 0.0f);
                        }
                        p_e = w_dst_h * std::clamp(p_prev * t_back, 0.0f, 1.0f);
                    }
                }
                float p_src = 0.0f;
                if (a < 4 && h < h_ego) {
                    float p_src_raw = get_b(k_h, py, px);
                    if (p_src_raw > 0.0f) reach_hit = true;
                    p_src = w_src_h * p_src_raw;
                }
                float p_h = 1.0f - (1.0f - p_v) * (1.0f - p_e) * (1.0f - p_src);
                p_hit_j = std::max(p_hit_j, p_h);
            }
            if (reach_hit) frs_blocked[a] = 1;
            p_hit_j = std::clamp(p_hit_j, 0.0f, 1.0f);
            free_prod[a] *= (1.0f - p_hit_j);
            risk_sum[a] = std::min(1.0f, risk_sum[a] + p_hit_j);
        }
    }

    env.unheard_neighbors[i] = unheard;

    std::sort(cands.begin(), cands.end(), [](const NbrCand& a, const NbrCand& b) {
        return (a.dist != b.dist) ? (a.dist < b.dist) : (a.j < b.j);
    });
    int write_nbrs = std::min(static_cast<int>(cands.size()), K_NBR);
    for (int k = 0; k < write_nbrs; ++k) {
        int j = cands[k].j;
        const Packet& pkt = env.last_rx[i * N + j];
        int dt = std::max(0, env.tick - pkt.tx_tick);
        int sy = pkt.src_y, sx = pkt.src_x, dy_p = pkt.dst_y, dx_p = pkt.dst_x;
        bool in_tr = (pkt.rem_transit > 0 && (dy_p != sy || dx_p != sx));
        int rem_now = in_tr ? std::max(0, (pkt.tx_tick + static_cast<int>(pkt.rem_transit)) - env.tick) : 0;
        int ey = (rem_now > 0) ? sy : (in_tr ? dy_p : sy);
        int ex = (rem_now > 0) ? sx : (in_tr ? dx_p : sx);
        int act_enc = (rem_now > 0) ? dir_from_delta(dy_p - sy, dx_p - sx) : static_cast<int>(pkt.prev_act);

        float* e = obs_nbr_i + k * NBR_DIM;
        e[0] = static_cast<float>(ey - py) / static_cast<float>(W_RAD);
        e[1] = static_cast<float>(ex - px) / static_cast<float>(W_RAD);
        e[2 + act_enc] = 1.0f;
        e[7] = static_cast<float>(rem_now) / d_max_f;
        e[8] = std::tanh(static_cast<float>(dt) / 5.0f);
        e[9] = env.ema_missing[i * N + j];
    }

    for (int r = 0; r < WIN; ++r) {
        for (int c = 0; c < WIN; ++c) {
            int idx = r * WIN + c;
            obs_grid_i[3 * WIN * WIN + idx] = 1.0f - prob_free[r][c];
            obs_grid_i[4 * WIN * WIN + idx] = static_cast<float>(hard_block[r][c]);
        }
    }

    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if (!hard_ok[a]) env.action_risks[i * NUM_ACTIONS + a] = 1.0f;
        else if (filter_mode == "hard_frs") env.action_risks[i * NUM_ACTIONS + a] = frs_blocked[a] ? 1.0f : 0.0f;
        else if (risk_agg == "union") env.action_risks[i * NUM_ACTIONS + a] = risk_sum[a];
        else env.action_risks[i * NUM_ACTIONS + a] = 1.0f - free_prod[a];
    }

    int hard_count = 0;
    for (int a = 0; a < NUM_ACTIONS; ++a) hard_count += hard_ok[a];

    if (hard_count == 0) {
        env.filter_status[i] = FILTER_STATUS_HARD_INFEASIBLE;
        ++env.stats.hard_infeasible_events;
        for (int a = 0; a < NUM_ACTIONS; ++a) action_mask_i[a] = 0;
        action_mask_i[4] = 1;
    } else {
        int safe_count = 0;
        float best_rho = 2.0f;
        int best_act = -1;
        for (int a = 0; a < NUM_ACTIONS; ++a) {
            float rho = env.action_risks[i * NUM_ACTIONS + a];
            bool allowed = false;
            if (filter_mode == "none") allowed = (hard_ok[a] != 0);
            else if (filter_mode == "hard_frs") allowed = (hard_ok[a] != 0) && (!frs_blocked[a]);
            else if (filter_mode == "blind") allowed = (hard_ok[a] != 0) && (rho < 0.5f);
            else allowed = (hard_ok[a] != 0) && (rho <= eta + 1e-7f);
            action_mask_i[a] = allowed ? 1 : 0;
            if (allowed) ++safe_count;
            if (hard_ok[a]) {
                if (best_act == -1 || rho < best_rho - 1e-6f || (std::abs(rho - best_rho) <= 1e-6f && a == 4)) {
                    best_rho = rho;
                    best_act = a;
                }
            }
        }
        if (safe_count > 0) {
            env.filter_status[i] = FILTER_STATUS_OK;
        } else {
            env.filter_status[i] = FILTER_STATUS_SOFT_RELAX;
            ++env.stats.soft_relax_events;
            for (int a = 0; a < NUM_ACTIONS; ++a) action_mask_i[a] = 0;
            action_mask_i[best_act] = 1;
        }
    }

    float dy = static_cast<float>(env.goal_y[i] - py);
    float dx = static_cast<float>(env.goal_x[i] - px);
    float norm = std::sqrt(dy * dy + dx * dx) + 1e-6f;
    obs_prop_i[0] = dy / norm;
    obs_prop_i[1] = dx / norm;
    obs_prop_i[2] = (std::abs(dy) + std::abs(dx)) / static_cast<float>(H + W);
    obs_prop_i[3] = static_cast<float>(env.rem_transit[i]) / d_max_f;
    obs_prop_i[4] = (py == env.goal_y[i] && px == env.goal_x[i]) ? 1.0f : 0.0f;
}

static void compute_privileged_critic_obs(
    const EnvState& env, int i, int d_max,
    const float* actor_grid_i, float* priv_grid_i, float* priv_nbr_i, float* gctx_i
) {
    const int H = env.H, W = env.W, N = env.N;
    const int py = env.pos_y[i], px = env.pos_x[i];
    const float d_max_f = std::max(1.0f, static_cast<float>(d_max));

    std::copy(actor_grid_i, actor_grid_i + 6 * WIN * WIN, priv_grid_i);
    std::fill(priv_grid_i + 6 * WIN * WIN, priv_grid_i + 9 * WIN * WIN, 0.0f);
    const float* odist = env.oracle_dist.data() + static_cast<size_t>(i) * H * W;
    const float h_ego = odist[py * W + px];

    for (int dr = -W_RAD; dr <= W_RAD; ++dr) {
        for (int dc = -W_RAD; dc <= W_RAD; ++dc) {
            int gy = py + dr, gx = px + dc;
            int idx = (dr + W_RAD) * WIN + (dc + W_RAD);
            if (gy < 0 || gy >= H || gx < 0 || gx >= W) { priv_grid_i[6 * WIN * WIN + idx] = 1.0f; continue; }
            int gidx = gy * W + gx;
            if (env.true_grid[gidx] == 1) priv_grid_i[6 * WIN * WIN + idx] = 1.0f;
            int16_t occ = env.cell_occ[gidx];
            if (occ != -1 && occ != i) priv_grid_i[7 * WIN * WIN + idx] = 1.0f;
            if (env.true_grid[gidx] == 0 && h_ego < INF_F * 0.5f && odist[gidx] < INF_F * 0.5f) {
                priv_grid_i[8 * WIN * WIN + idx] = std::clamp((h_ego - odist[gidx]) / static_cast<float>(W_RAD), -1.0f, 1.0f);
            }
        }
    }

    std::fill(priv_nbr_i, priv_nbr_i + K_NBR * NBR_DIM, 0.0f);
    struct NbrCand { int dist; int j; };
    std::vector<NbrCand> cands;
    cands.reserve(N);
    for (int j = 0; j < N; ++j) {
        if (j == i) continue;
        int manh = std::abs(env.pos_y[j] - py) + std::abs(env.pos_x[j] - px);
        if (manh <= 2 * W_RAD + K_PATCH) cands.push_back({manh, j});
    }
    std::sort(cands.begin(), cands.end(), [](const NbrCand& a, const NbrCand& b) {
        return (a.dist != b.dist) ? (a.dist < b.dist) : (a.j < b.j);
    });
    int write_nbrs = std::min(static_cast<int>(cands.size()), K_NBR);
    for (int k = 0; k < write_nbrs; ++k) {
        int j = cands[k].j;
        float* e = priv_nbr_i + k * NBR_DIM;
        e[0] = static_cast<float>(env.pos_y[j] - py) / static_cast<float>(W_RAD);
        e[1] = static_cast<float>(env.pos_x[j] - px) / static_cast<float>(W_RAD);
        e[2 + env.exec_action[j]] = 1.0f;
        e[7] = static_cast<float>(env.rem_transit[j]) / d_max_f;
        e[8] = 0.0f;
        e[9] = 0.0f;
    }

    int at_goal = 0;
    for (int j = 0; j < N; ++j)
        if (env.pos_y[j] == env.goal_y[j] && env.pos_x[j] == env.goal_x[j] && env.rem_transit[j] == 0) ++at_goal;
    gctx_i[0] = static_cast<float>(env.env_tau_max) / 5.0f;
    gctx_i[1] = env.env_p_drop;
    gctx_i[2] = static_cast<float>(d_max) / 3.0f;
    gctx_i[3] = static_cast<float>(at_goal) / static_cast<float>(N);
    gctx_i[4] = static_cast<float>(env.tick) / std::max(1.0f, static_cast<float>(env.max_ticks));
}

// =============================================================================
// 5. Vectorized Environment Class Exposed via nanobind
// =============================================================================
class VecMapfEnv {
public:
    int B, H, W, N;
    float p_drop, alpha, eta, gamma, beta_shaping;
    float r_first_goal, r_team_done, r_collision, c_move, c_wait;
    int tau_max, d_min, d_max, dstar_max_pops;
    bool use_shaping, terminate_on_collision, paired_event_keys, check_invariants;
    std::string filter_mode, risk_agg, broadcast_mode;
    bool horizon_aware;

    float obstacle_density = 0.20f;
    float known_frac = 0.0f;
    bool randomize_channel = false;
    int max_ticks = 256;
    float lambda_comm = 0.0f;
    std::vector<EnvState> envs;

    VecMapfEnv(
        int b, int h, int w, int n,
        float drop = 0.2f, int tau = 3, int dmin = 1, int dmax = 3,
        float a = 0.7f, float risk_eta = 0.15f, uint64_t seed = 42,
        float gam = 0.99f, float beta = 0.25f, bool shaping = true,
        float r_fg = 2.0f, float r_td = 5.0f, float r_col = -5.0f,
        float cm = -0.02f, float cw = -0.03f,
        bool term_coll = false,
        std::string f_mode = "aware", std::string r_agg = "noisy_or",
        bool h_aware = true, bool paired_keys = true,
        std::string b_mode = "decision", int ds_pops = 1024, bool chk_inv = true
    ) : B(b), H(h), W(w), N(n), p_drop(drop), alpha(a), eta(risk_eta),
        gamma(gam), beta_shaping(beta), r_first_goal(r_fg), r_team_done(r_td),
        r_collision(r_col), c_move(cm), c_wait(cw),
        tau_max(std::min(tau, MAX_DELAY_SUPPORTED - 1)), d_min(dmin), d_max(dmax),
        dstar_max_pops(ds_pops), use_shaping(shaping), terminate_on_collision(term_coll),
        paired_event_keys(paired_keys), check_invariants(chk_inv),
        filter_mode(std::move(f_mode)), risk_agg(std::move(r_agg)),
        broadcast_mode(std::move(b_mode)), horizon_aware(h_aware) {
        envs.resize(B);
        for (int i = 0; i < B; ++i) envs[i].allocate(H, W, N, seed + static_cast<uint64_t>(i) * 1009ULL);
    }

    void configure_stage(float obs_dens, float k_frac, bool rand_chan, int m_ticks) {
        obstacle_density = obs_dens; known_frac = k_frac;
        randomize_channel = rand_chan; max_ticks = m_ticks;
    }
    void set_lambda_comm(float lc) { lambda_comm = lc; }
    void set_channel_mode(int b, const std::string& mode) { envs[b].channel_mode = mode; }

    int draw_duration(EnvState& env, int tick_before, int i) {
        int64_t fk = (static_cast<int64_t>(tick_before) << 16) | static_cast<int64_t>(i);
        auto it = env.dur_fixture.find(fk);
        if (it != env.dur_fixture.end()) return std::max(1, it->second);
        if (d_min == d_max) return d_min;
        if (paired_event_keys) {
            return u64_to_randint(hash_key(env.episode_seed, STREAM_DUR, tick_before, i, 0), d_min, d_max);
        }
        return env.rng_dur.randint(d_min, d_max);
    }

    std::pair<bool, int> draw_channel_event(EnvState& env, int tx_tick, int rx_i, int tx_j) {
        int64_t fk = (static_cast<int64_t>(tx_tick) << 32) | (static_cast<int64_t>(rx_i) << 16) | static_cast<int64_t>(tx_j);
        auto it = env.chan_fixture.find(fk);
        if (it != env.chan_fixture.end()) return {it->second.first, std::max(0, it->second.second)};

        float pd = env.env_p_drop;
        int tm = env.env_tau_max;
        if (env.channel_mode == "asymmetric") {
            if (rx_i < tx_j) { pd = std::min(0.95f, pd * 1.5f); tm = std::min(MAX_DELAY_SUPPORTED - 1, tm + 2); }
            else pd *= 0.5f;
        } else if (env.channel_mode == "burst") {
            float ub = u64_to_unit_float(hash_key(env.episode_seed, STREAM_BURST, tx_tick, rx_i, tx_j));
            uint8_t& st = env.burst_bad_state[rx_i * N + tx_j];
            if (st == 0) { if (ub < 0.08f) st = 1; }
            else { if (ub < 0.25f) st = 0; }
            pd = (st == 1) ? 0.90f : std::max(0.0f, pd * 0.25f);
        }
        float u_drop = paired_event_keys
            ? u64_to_unit_float(hash_key(env.episode_seed, STREAM_CHAN_DROP, tx_tick, rx_i, tx_j))
            : env.rng_chan.uniform();
        uint64_t u_del = paired_event_keys
            ? hash_key(env.episode_seed, STREAM_CHAN_DELAY, tx_tick, rx_i, tx_j)
            : env.rng_chan.next_u64();
        if (u_drop < pd) return {true, 0};
        if (tm <= 0) return {false, 0};
        int del = (env.channel_mode == "out_of_order")
            ? ((u_del & 1ULL) ? tm : u64_to_randint(u_del >> 1, 0, std::max(0, tm / 2)))
            : u64_to_randint(u_del, 0, tm);
        return {false, del};
    }

    void enqueue_and_deliver_broadcasts(EnvState& env, const std::vector<uint8_t>& tx_flags, int tx_tick) {
        for (int j = 0; j < N; ++j) {
            if (!tx_flags[j]) continue;
            int32_t seq_j = ++env.tx_seq[j];
            ++env.stats.broadcasts_generated;
            env.stats.bytes_transmitted += PACKET_BYTES;
            Packet pkt{env.pos_y[j], env.pos_x[j], env.dst_y[j], env.dst_x[j],
                       env.rem_transit[j], env.exec_action[j], tx_tick, seq_j, 1};
            for (int i = 0; i < N; ++i) {
                if (i == j) continue;
                ++env.stats.link_attempts;
                auto [dropped, delay] = draw_channel_event(env, tx_tick, i, j);
                if (!dropped) {
                    env.inflight_queue[tx_tick + delay].push_back({static_cast<int16_t>(i), static_cast<int16_t>(j), pkt});
                }
            }
        }
        std::vector<uint8_t> received(N * N, 0);
        auto it = env.inflight_queue.find(tx_tick);
        if (it != env.inflight_queue.end()) {
            for (const auto& entry : it->second) {
                ++env.stats.packets_delivered;
                received[entry.rx_i * N + entry.tx_j] = 1;
                Packet& cur = env.last_rx[entry.rx_i * N + entry.tx_j];
                if (!cur.valid || entry.pkt.tx_tick > cur.tx_tick ||
                    (entry.pkt.tx_tick == cur.tx_tick && entry.pkt.seq > cur.seq)) {
                    cur = entry.pkt;
                    ++env.stats.fresh_updates_accepted;
                }
            }
            env.inflight_queue.erase(it);
        }
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (i == j) continue;
                float& e = env.ema_missing[i * N + j];
                e = received[i * N + j] ? (e * 0.9f) : (0.9f * e + 0.1f);
            }
        }
    }

    void ensure_dstar_valid(EnvState& env, int i) {
        int cur_idx = env.pos_y[i] * W + env.pos_x[i];
        auto& pl = env.planners[i];
        bool need = (env.map_dirty[i] != 0) || !pl.is_start_consistent(cur_idx) ||
                    (pl.get_g(cur_idx) >= INF_F * 0.5f && pl.heap_size > 0);
        if (need) {
            bool conv = pl.compute_shortest_path(cur_idx, env.belief_maps.data() + static_cast<size_t>(i) * H * W, dstar_max_pops);
            env.dstar_converged[i] = conv ? 1 : 0;
            env.map_dirty[i] = conv ? 0 : 1;
            env.stats.dstar_total_pops += pl.last_pops;
            if (!conv) ++env.stats.dstar_budget_exhausted;
        }
    }

    void finalize_env_reset(EnvState& env, float reveal_frac) {
        env.tick = 0;
        env.max_ticks = max_ticks;
        env.last_primary_conflicts = 0;
        env.last_primary_vertex_conflicts = 0;
        env.last_primary_edge_conflicts = 0;
        env.last_arbitration_cancellations = 0;
        env.last_wall_clips = 0;
        env.all_at_goal = 0;
        env.term_reason = TERM_NONE;
        std::fill(env.cell_occ.begin(), env.cell_occ.end(), -1);
        std::fill(env.primary_collided.begin(), env.primary_collided.end(), 0);
        std::fill(env.arb_cancelled.begin(), env.arb_cancelled.end(), 0);
        std::fill(env.tx_flag.begin(), env.tx_flag.end(), 0);
        std::fill(env.tx_seq.begin(), env.tx_seq.end(), 0);
        std::fill(env.ema_missing.begin(), env.ema_missing.end(), 0.0f);
        std::fill(env.burst_bad_state.begin(), env.burst_bad_state.end(), 0);
        std::fill(env.filter_status.begin(), env.filter_status.end(), 0);
        std::fill(env.action_risks.begin(), env.action_risks.end(), 0.0f);
        std::fill(env.unheard_neighbors.begin(), env.unheard_neighbors.end(), 0);
        std::fill(env.last_rx.begin(), env.last_rx.end(), Packet{});
        env.inflight_queue.clear();
        env.stats = EpisodeStats{};

        for (int i = 0; i < N; ++i) {
            env.dst_y[i] = env.pos_y[i];
            env.dst_x[i] = env.pos_x[i];
            env.exec_action[i] = 4;
            env.rem_transit[i] = 0;
            env.total_duration[i] = 1;
            env.map_dirty[i] = 0;
            bool at_g = (env.pos_y[i] == env.goal_y[i] && env.pos_x[i] == env.goal_x[i]);
            env.reached_goal_once[i] = at_g ? 1 : 0;
            env.final_arrival_tick[i] = at_g ? 0 : -1;
            env.cell_occ[env.pos_y[i] * W + env.pos_x[i]] = static_cast<int16_t>(i);

            uint8_t* bmap = env.belief_maps.data() + static_cast<size_t>(i) * H * W;
            for (int c = 0; c < H * W; ++c) {
                bmap[c] = (reveal_frac > 0.0f && env.rng_map.uniform() < reveal_frac) ? env.true_grid[c] : 2;
            }
            for (int dr = -W_RAD; dr <= W_RAD; ++dr) {
                for (int dc = -W_RAD; dc <= W_RAD; ++dc) {
                    int gy = env.pos_y[i] + dr, gx = env.pos_x[i] + dc;
                    if (gy >= 0 && gy < H && gx >= 0 && gx < W) bmap[gy * W + gx] = env.true_grid[gy * W + gx];
                }
            }
            int s_idx = env.pos_y[i] * W + env.pos_x[i];
            int g_idx = env.goal_y[i] * W + env.goal_x[i];
            env.planners[i].reset(s_idx, g_idx);
            bool conv = env.planners[i].compute_shortest_path(s_idx, bmap, std::max(dstar_max_pops, H * W * 2));
            env.dstar_converged[i] = conv ? 1 : 0;
            env.map_dirty[i] = conv ? 0 : 1;
            env.compute_oracle_bfs(i);
        }

        std::vector<uint8_t> init_tx(N, 1);
        enqueue_and_deliver_broadcasts(env, init_tx, 0);
    }

    void reset_procedural(int b) {
        EnvState& env = envs[b];
        ++env.episode_idx;
        env.episode_seed = hash_key(env.master_seed, STREAM_MAP, env.episode_idx, b, 0);
        env.rng_map = FastRNG(hash_key(env.episode_seed, STREAM_MAP, 1));
        env.rng_task = FastRNG(hash_key(env.episode_seed, STREAM_TASK, 1));
        env.rng_dur = FastRNG(hash_key(env.episode_seed, STREAM_DUR, 1));
        env.rng_chan = FastRNG(hash_key(env.episode_seed, STREAM_CHAN_DROP, 1));

        env.env_p_drop = randomize_channel ? (env.rng_chan.uniform() * p_drop) : p_drop;
        env.env_tau_max = (randomize_channel && tau_max > 0) ? env.rng_chan.randint(0, tau_max) : tau_max;

        std::vector<int32_t> best_comp, cur_comp;
        best_comp.reserve(H * W); cur_comp.reserve(H * W);
        for (int attempt = 0; attempt < 8; ++attempt) {
            float dens = (attempt < 6) ? obstacle_density : obstacle_density * 0.5f;
            for (int c = 0; c < H * W; ++c) env.true_grid[c] = (env.rng_map.uniform() < dens) ? 1 : 0;
            std::fill(env.bfs_vis.begin(), env.bfs_vis.end(), 0);
            best_comp.clear();
            for (int c = 0; c < H * W; ++c) {
                if (env.true_grid[c] != 0 || env.bfs_vis[c]) continue;
                cur_comp.clear();
                int head = 0, tail = 0;
                env.bfs_vis[c] = 1; env.bfs_queue[tail++] = c;
                while (head < tail) {
                    int u = env.bfs_queue[head++];
                    cur_comp.push_back(u);
                    int uy = u / W, ux = u % W;
                    for (int d = 0; d < 4; ++d) {
                        int ny = uy + DY[d], nx = ux + DX[d];
                        if (ny >= 0 && ny < H && nx >= 0 && nx < W) {
                            int v = ny * W + nx;
                            if (env.true_grid[v] == 0 && !env.bfs_vis[v]) { env.bfs_vis[v] = 1; env.bfs_queue[tail++] = v; }
                        }
                    }
                }
                if (cur_comp.size() > best_comp.size()) best_comp.swap(cur_comp);
            }
            if (static_cast<int>(best_comp.size()) >= 2 * N) break;
        }
        if (static_cast<int>(best_comp.size()) < N) {
            std::fill(env.true_grid.begin(), env.true_grid.end(), 0);
            best_comp.resize(H * W);
            for (int c = 0; c < H * W; ++c) best_comp[c] = c;
        }
        const int nf = static_cast<int>(best_comp.size());
        for (int i = 0; i < N && i < nf; ++i) {
            int j = env.rng_task.randint(i, nf - 1);
            std::swap(best_comp[i], best_comp[j]);
            env.pos_y[i] = static_cast<int16_t>(best_comp[i] / W);
            env.pos_x[i] = static_cast<int16_t>(best_comp[i] % W);
        }
        for (int i = 0; i < N && i < nf; ++i) {
            int j = env.rng_task.randint(i, nf - 1);
            std::swap(best_comp[i], best_comp[j]);
            env.goal_y[i] = static_cast<int16_t>(best_comp[i] / W);
            env.goal_x[i] = static_cast<int16_t>(best_comp[i] % W);
        }
        finalize_env_reset(env, known_frac);
    }

    void reset_all(
        nb::ndarray<float, nb::shape<-1, -1, 6, WIN, WIN>, nb::c_contig, nb::device::cpu> obs_grid,
        nb::ndarray<float, nb::shape<-1, -1, K_NBR, NBR_DIM>, nb::c_contig, nb::device::cpu> obs_nbr,
        nb::ndarray<float, nb::shape<-1, -1, PROP_DIM>, nb::c_contig, nb::device::cpu> obs_prop,
        nb::ndarray<float, nb::shape<-1, -1, 9, WIN, WIN>, nb::c_contig, nb::device::cpu> priv_grid,
        nb::ndarray<float, nb::shape<-1, -1, K_NBR, NBR_DIM>, nb::c_contig, nb::device::cpu> priv_nbr,
        nb::ndarray<float, nb::shape<-1, -1, GLOBAL_CTX_DIM>, nb::c_contig, nb::device::cpu> global_ctx,
        nb::ndarray<uint8_t, nb::shape<-1, -1, NUM_ACTIONS>, nb::c_contig, nb::device::cpu> action_mask
    ) {
        nb::gil_scoped_release release;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int b = 0; b < B; ++b) {
            reset_procedural(b);
            for (int i = 0; i < N; ++i) {
                size_t base = static_cast<size_t>(b * N + i);
                float* g_ptr = obs_grid.data() + base * 6 * WIN * WIN;
                compute_obs_and_shield(
                    envs[b], i, d_min, d_max, alpha, eta, g_ptr,
                    obs_nbr.data() + base * K_NBR * NBR_DIM,
                    obs_prop.data() + base * PROP_DIM,
                    action_mask.data() + base * NUM_ACTIONS,
                    filter_mode, risk_agg, horizon_aware
                );
                compute_privileged_critic_obs(
                    envs[b], i, d_max, g_ptr,
                    priv_grid.data() + base * 9 * WIN * WIN,
                    priv_nbr.data() + base * K_NBR * NBR_DIM,
                    global_ctx.data() + base * GLOBAL_CTX_DIM
                );
            }
        }
    }

    void reset_instance(
        int b,
        nb::ndarray<const uint8_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> grid,
        nb::ndarray<const int32_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> starts,
        nb::ndarray<const int32_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> goals,
        float drop, int tau, uint64_t seed,
        nb::ndarray<float, nb::shape<-1, -1, 6, WIN, WIN>, nb::c_contig, nb::device::cpu> obs_grid,
        nb::ndarray<float, nb::shape<-1, -1, K_NBR, NBR_DIM>, nb::c_contig, nb::device::cpu> obs_nbr,
        nb::ndarray<float, nb::shape<-1, -1, PROP_DIM>, nb::c_contig, nb::device::cpu> obs_prop,
        nb::ndarray<uint8_t, nb::shape<-1, -1, NUM_ACTIONS>, nb::c_contig, nb::device::cpu> action_mask
    ) {
        if (static_cast<int>(grid.shape(0)) != H || static_cast<int>(grid.shape(1)) != W) {
            throw std::invalid_argument("reset_instance: grid shape does not match VecMapfEnv (H, W)");
        }
        if (static_cast<int>(starts.shape(0)) != N || static_cast<int>(goals.shape(0)) != N) {
            throw std::invalid_argument("reset_instance: starts/goals length does not match VecMapfEnv N");
        }
        EnvState& env = envs[b];
        env.episode_seed = seed;
        env.rng_map = FastRNG(hash_key(seed, STREAM_MAP, 1));
        env.rng_task = FastRNG(hash_key(seed, STREAM_TASK, 1));
        env.rng_dur = FastRNG(hash_key(seed, STREAM_DUR, 1));
        env.rng_chan = FastRNG(hash_key(seed, STREAM_CHAN_DROP, 1));
        env.env_p_drop = drop;
        env.env_tau_max = std::min(tau, MAX_DELAY_SUPPORTED - 1);
        std::copy(grid.data(), grid.data() + H * W, env.true_grid.data());
        for (int i = 0; i < N; ++i) {
            env.pos_y[i] = static_cast<int16_t>(starts(i, 0));
            env.pos_x[i] = static_cast<int16_t>(starts(i, 1));
            env.goal_y[i] = static_cast<int16_t>(goals(i, 0));
            env.goal_x[i] = static_cast<int16_t>(goals(i, 1));
        }
        finalize_env_reset(env, 0.0f);
        for (int i = 0; i < N; ++i) {
            size_t base = static_cast<size_t>(b * N + i);
            compute_obs_and_shield(
                env, i, d_min, d_max, alpha, eta,
                obs_grid.data() + base * 6 * WIN * WIN,
                obs_nbr.data() + base * K_NBR * NBR_DIM,
                obs_prop.data() + base * PROP_DIM,
                action_mask.data() + base * NUM_ACTIONS,
                filter_mode, risk_agg, horizon_aware
            );
        }
    }

    nb::tuple get_state_snapshot(int b) {
        EnvState& env = envs[b];
        size_t shape[1] = {static_cast<size_t>(N)};
        auto py = nb::ndarray<nb::numpy, int16_t, nb::ndim<1>>(env.pos_y.data(), 1, shape, nb::handle());
        auto px = nb::ndarray<nb::numpy, int16_t, nb::ndim<1>>(env.pos_x.data(), 1, shape, nb::handle());
        return nb::make_tuple(py, px, env.last_primary_conflicts, static_cast<bool>(env.all_at_goal));
    }

    EnvState clone_env_state(int b) const { return envs[b]; }
    void restore_env_state(int b, const EnvState& saved) { envs[b] = saved; }

    nb::dict get_detailed_snapshot(int b) {
        EnvState& env = envs[b];
        nb::dict d;
        auto to_np_i16 = [&](std::vector<int16_t>& v) {
            size_t sh[1] = {static_cast<size_t>(N)};
            auto* copy = new int16_t[N];
            std::copy(v.begin(), v.end(), copy);
            nb::capsule owner(copy, [](void* p) noexcept { delete[] static_cast<int16_t*>(p); });
            return nb::ndarray<nb::numpy, int16_t, nb::ndim<1>>(copy, 1, sh, owner);
        };
        auto to_np_u8 = [&](std::vector<uint8_t>& v) {
            size_t sh[1] = {static_cast<size_t>(N)};
            auto* copy = new uint8_t[N];
            std::copy(v.begin(), v.end(), copy);
            nb::capsule owner(copy, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
            return nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(copy, 1, sh, owner);
        };
        auto to_np_i32 = [&](std::vector<int32_t>& v) {
            size_t sh[1] = {static_cast<size_t>(N)};
            auto* copy = new int32_t[N];
            std::copy(v.begin(), v.end(), copy);
            nb::capsule owner(copy, [](void* p) noexcept { delete[] static_cast<int32_t*>(p); });
            return nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>(copy, 1, sh, owner);
        };
        d["tick"] = env.tick;
        d["pos_y"] = to_np_i16(env.pos_y);
        d["pos_x"] = to_np_i16(env.pos_x);
        d["dst_y"] = to_np_i16(env.dst_y);
        d["dst_x"] = to_np_i16(env.dst_x);
        d["rem_transit"] = to_np_u8(env.rem_transit);
        d["exec_action"] = to_np_u8(env.exec_action);
        d["reached_goal_once"] = to_np_u8(env.reached_goal_once);
        d["final_arrival_tick"] = to_np_i32(env.final_arrival_tick);
        d["primary_conflicts"] = env.last_primary_conflicts;
        d["primary_vertex_conflicts"] = env.last_primary_vertex_conflicts;
        d["primary_edge_conflicts"] = env.last_primary_edge_conflicts;
        d["arbitration_cancellations"] = env.last_arbitration_cancellations;
        d["wall_clips"] = env.last_wall_clips;
        d["primary_collided"] = to_np_u8(env.primary_collided);
        d["arb_cancelled"] = to_np_u8(env.arb_cancelled);
        d["filter_status"] = to_np_u8(env.filter_status);
        d["unheard_neighbors"] = to_np_i32(env.unheard_neighbors);
        d["dstar_converged"] = to_np_u8(env.dstar_converged);
        d["all_at_goal"] = static_cast<bool>(env.all_at_goal);
        d["term_reason"] = static_cast<int>(env.term_reason);
        d["stats"] = env.stats;
        return d;
    }

    template <bool WritePriv, bool AutoReset>
    void step_impl(
        const int64_t* act_ptr, const int64_t* comm_ptr,
        float* grid_ptr, float* nbr_ptr, float* prop_ptr,
        float* pgrid_ptr, float* pnbr_ptr, float* gctx_ptr,
        uint8_t* mask_ptr, float* rew_ptr, uint8_t* rdy_ptr, uint8_t* done_ptr,
        uint8_t* tr_ptr,
        float* t_pgrid_ptr = nullptr, float* t_pnbr_ptr = nullptr,
        float* t_prop_ptr = nullptr, float* t_gctx_ptr = nullptr
    ) {
        nb::gil_scoped_release release;
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int b = 0; b < B; ++b) {
            EnvState& env = envs[b];
            int tick_before = env.tick;

            std::vector<int16_t> prop_dst_y = env.dst_y;
            std::vector<int16_t> prop_dst_x = env.dst_x;
            std::vector<uint8_t> prop_rem = env.rem_transit;
            std::vector<uint8_t> prop_act = env.exec_action;
            std::vector<uint8_t> is_new(N, 0);
            std::fill(env.tx_flag.begin(), env.tx_flag.end(), 0);
            int wall_clips = 0;

            for (int i = 0; i < N; ++i) {
                if (env.rem_transit[i] == 0) {
                    is_new[i] = 1;
                    uint8_t a = static_cast<uint8_t>(act_ptr[b * N + i]);
                    if (a >= NUM_ACTIONS) a = 4;
                    int ny = env.pos_y[i] + DY[a], nx = env.pos_x[i] + DX[a];
                    if (a != 4 && (ny < 0 || ny >= H || nx < 0 || nx >= W || env.true_grid[ny * W + nx] == 1)) {
                        ++wall_clips;
                        a = 4;
                        ny = env.pos_y[i]; nx = env.pos_x[i];
                    }
                    uint8_t dur = (a == 4) ? 1 : static_cast<uint8_t>(draw_duration(env, tick_before, i));
                    prop_act[i] = a;
                    prop_dst_y[i] = static_cast<int16_t>(ny);
                    prop_dst_x[i] = static_cast<int16_t>(nx);
                    prop_rem[i] = dur;
                    env.tx_flag[i] = (comm_ptr != nullptr) ? static_cast<uint8_t>(comm_ptr[b * N + i] != 0) : 1;
                } else if (broadcast_mode == "every_tick") {
                    env.tx_flag[i] = (comm_ptr != nullptr) ? static_cast<uint8_t>(comm_ptr[b * N + i] != 0) : 1;
                }
            }
            env.last_wall_clips = wall_clips;
            env.stats.wall_clip_attempts += wall_clips;

            auto [v_conf, e_conf] = detect_conflicts_pairwise(
                N, W, env.pos_y, env.pos_x, prop_dst_y, prop_dst_x, prop_rem, env.primary_collided
            );
            int primary_total = v_conf + e_conf;
            env.last_primary_conflicts = primary_total;
            env.last_primary_vertex_conflicts = v_conf;
            env.last_primary_edge_conflicts = e_conf;
            env.stats.primary_conflicts += primary_total;
            env.stats.primary_vertex_conflicts += v_conf;
            env.stats.primary_edge_conflicts += e_conf;

            if (terminate_on_collision && primary_total > 0) {
                ++env.tick;
                env.last_arbitration_cancellations = 0;
                std::fill(env.arb_cancelled.begin(), env.arb_cancelled.end(), 0);
                env.all_at_goal = 0;
                env.term_reason = TERM_SAFETY_FAILURE;
                for (int i = 0; i < N; ++i) {
                    float r_i = env.primary_collided[i] ? r_collision : 0.0f;
                    if (env.tx_flag[i] && lambda_comm > 0.0f) r_i -= lambda_comm;
                    rew_ptr[b * N + i] = r_i;
                    rdy_ptr[b * N + i] = 1;
                }
                done_ptr[b] = 1;
                if (tr_ptr != nullptr) tr_ptr[b] = TERM_SAFETY_FAILURE;
                if constexpr (WritePriv) {
                    if (t_pgrid_ptr != nullptr) {
                        for (int i = 0; i < N; ++i) {
                            size_t base = static_cast<size_t>(b * N + i);
                            compute_privileged_critic_obs(
                                env, i, d_max, grid_ptr + base * 6 * WIN * WIN,
                                t_pgrid_ptr + base * 9 * WIN * WIN,
                                t_pnbr_ptr + base * K_NBR * NBR_DIM,
                                t_gctx_ptr + base * GLOBAL_CTX_DIM
                            );
                            std::copy(prop_ptr + base * PROP_DIM, prop_ptr + (base + 1) * PROP_DIM,
                                      t_prop_ptr + base * PROP_DIM);
                        }
                    }
                }
                if constexpr (AutoReset) {
                    reset_procedural(b);
                    for (int i = 0; i < N; ++i) {
                        size_t base = static_cast<size_t>(b * N + i);
                        float* g_i = grid_ptr + base * 6 * WIN * WIN;
                        compute_obs_and_shield(
                            env, i, d_min, d_max, alpha, eta, g_i,
                            nbr_ptr + base * K_NBR * NBR_DIM, prop_ptr + base * PROP_DIM,
                            mask_ptr + base * NUM_ACTIONS, filter_mode, risk_agg, horizon_aware
                        );
                        if constexpr (WritePriv) {
                            compute_privileged_critic_obs(
                                env, i, d_max, g_i, pgrid_ptr + base * 9 * WIN * WIN,
                                pnbr_ptr + base * K_NBR * NBR_DIM, gctx_ptr + base * GLOBAL_CTX_DIM
                            );
                        }
                    }
                }
                continue;
            }

            std::fill(env.arb_cancelled.begin(), env.arb_cancelled.end(), 0);
            std::vector<uint8_t> conf_now(N, 0);
            while (true) {
                auto [vc, ec] = detect_conflicts_pairwise(N, W, env.pos_y, env.pos_x, prop_dst_y, prop_dst_x, prop_rem, conf_now);
                if (vc + ec == 0) break;
                bool changed = false;
                for (int i = 0; i < N; ++i) {
                    if (conf_now[i] && is_new[i] && (prop_dst_y[i] != env.pos_y[i] || prop_dst_x[i] != env.pos_x[i])) {
                        prop_dst_y[i] = env.pos_y[i];
                        prop_dst_x[i] = env.pos_x[i];
                        prop_rem[i] = 1;
                        prop_act[i] = 4;
                        env.arb_cancelled[i] = 1;
                        changed = true;
                    }
                }
                if (!changed) break;
            }
            int arb_cancels = 0;
            for (int i = 0; i < N; ++i) arb_cancels += env.arb_cancelled[i];
            env.last_arbitration_cancellations = arb_cancels;
            env.stats.arbitration_cancellations += arb_cancels;

            ++env.tick;
            for (int i = 0; i < N; ++i) {
                int py = env.pos_y[i], px = env.pos_x[i];
                int ny = prop_dst_y[i], nx = prop_dst_x[i];
                bool was_idle_at_goal = (py == env.goal_y[i] && px == env.goal_x[i] && env.rem_transit[i] == 0 && ny == py && nx == px);
                float r_i = was_idle_at_goal ? 0.0f : (prop_act[i] == 4 ? c_wait : c_move);
                if (env.tx_flag[i] && lambda_comm > 0.0f) r_i -= lambda_comm;
                if (env.primary_collided[i]) r_i += r_collision;

                if (is_new[i]) {
                    env.total_duration[i] = prop_rem[i];
                    env.exec_action[i] = prop_act[i];
                    if (use_shaping && (ny != py || nx != px)) {
                        float h_old = env.planners[i].get_g(py * W + px);
                        float h_new = env.planners[i].get_g(ny * W + nx);
                        if (h_old < INF_F * 0.5f && h_new < INF_F * 0.5f) {
                            float phi_old = 20.0f * std::exp(-h_old / 20.0f);
                            float phi_new = 20.0f * std::exp(-h_new / 20.0f);
                            r_i += beta_shaping * (std::pow(gamma, static_cast<float>(prop_rem[i])) * phi_new - phi_old);
                        }
                    }
                }
                env.dst_y[i] = static_cast<int16_t>(ny);
                env.dst_x[i] = static_cast<int16_t>(nx);
                env.rem_transit[i] = static_cast<uint8_t>(prop_rem[i] - 1);

                if (env.rem_transit[i] == 0) {
                    env.pos_y[i] = static_cast<int16_t>(ny);
                    env.pos_x[i] = static_cast<int16_t>(nx);
                    if (!env.reached_goal_once[i] && ny == env.goal_y[i] && nx == env.goal_x[i]) {
                        env.reached_goal_once[i] = 1;
                        r_i += r_first_goal;
                    }
                    uint8_t* bmap = env.belief_maps.data() + static_cast<size_t>(i) * H * W;
                    int cur_idx = ny * W + nx;
                    for (int dr = -W_RAD; dr <= W_RAD; ++dr) {
                        int gy = ny + dr;
                        if (gy < 0 || gy >= H) continue;
                        for (int dc = -W_RAD; dc <= W_RAD; ++dc) {
                            int gx = nx + dc;
                            if (gx < 0 || gx >= W) continue;
                            int idx = gy * W + gx;
                            if (bmap[idx] == 2) {
                                bmap[idx] = env.true_grid[idx];
                                if (bmap[idx] == 1) {
                                    env.planners[i].notify_new_wall(idx, cur_idx, bmap);
                                    env.map_dirty[i] = 1;
                                }
                            }
                        }
                    }
                }
                if (env.pos_y[i] == env.goal_y[i] && env.pos_x[i] == env.goal_x[i] && env.rem_transit[i] == 0) {
                    if (env.final_arrival_tick[i] == -1) env.final_arrival_tick[i] = env.tick;
                } else {
                    env.final_arrival_tick[i] = -1;
                }
                rew_ptr[b * N + i] = r_i;
                rdy_ptr[b * N + i] = (env.rem_transit[i] == 0) ? 1 : 0;
            }

            std::fill(env.cell_occ.begin(), env.cell_occ.end(), -1);
            for (int i = 0; i < N; ++i) env.cell_occ[env.pos_y[i] * W + env.pos_x[i]] = static_cast<int16_t>(i);

            bool task_completed = true;
            for (int i = 0; i < N; ++i) {
                if (env.pos_y[i] != env.goal_y[i] || env.pos_x[i] != env.goal_x[i] || env.rem_transit[i] != 0) {
                    task_completed = false;
                    break;
                }
            }
            env.all_at_goal = task_completed ? 1 : 0;
            if (task_completed) {
                for (int i = 0; i < N; ++i) rew_ptr[b * N + i] += r_team_done;
                env.term_reason = TERM_TASK_COMPLETED;
            } else if (env.tick >= env.max_ticks) {
                env.term_reason = TERM_TRUNCATED;
            } else {
                env.term_reason = TERM_NONE;
            }
            bool is_done = (env.term_reason != TERM_NONE);
            done_ptr[b] = is_done ? 1 : 0;
            if (tr_ptr != nullptr) tr_ptr[b] = env.term_reason;

            enqueue_and_deliver_broadcasts(env, env.tx_flag, env.tick);

            for (int i = 0; i < N; ++i) {
                ensure_dstar_valid(env, i);
                if (env.rem_transit[i] == 0 || is_done) {
                    size_t base = static_cast<size_t>(b * N + i);
                    float* g_i = grid_ptr + base * 6 * WIN * WIN;
                    compute_obs_and_shield(
                        env, i, d_min, d_max, alpha, eta, g_i,
                        nbr_ptr + base * K_NBR * NBR_DIM, prop_ptr + base * PROP_DIM,
                        mask_ptr + base * NUM_ACTIONS, filter_mode, risk_agg, horizon_aware
                    );
                    if constexpr (WritePriv) {
                        compute_privileged_critic_obs(
                            env, i, d_max, g_i, pgrid_ptr + base * 9 * WIN * WIN,
                            pnbr_ptr + base * K_NBR * NBR_DIM, gctx_ptr + base * GLOBAL_CTX_DIM
                        );
                    }
                }
            }

            if constexpr (WritePriv) {
                if (is_done && t_pgrid_ptr != nullptr) {
                    size_t b0 = static_cast<size_t>(b * N);
                    size_t b1 = static_cast<size_t>((b + 1) * N);
                    std::copy(pgrid_ptr + b0 * 9 * WIN * WIN, pgrid_ptr + b1 * 9 * WIN * WIN, t_pgrid_ptr + b0 * 9 * WIN * WIN);
                    std::copy(pnbr_ptr + b0 * K_NBR * NBR_DIM, pnbr_ptr + b1 * K_NBR * NBR_DIM, t_pnbr_ptr + b0 * K_NBR * NBR_DIM);
                    std::copy(prop_ptr + b0 * PROP_DIM, prop_ptr + b1 * PROP_DIM, t_prop_ptr + b0 * PROP_DIM);
                    std::copy(gctx_ptr + b0 * GLOBAL_CTX_DIM, gctx_ptr + b1 * GLOBAL_CTX_DIM, t_gctx_ptr + b0 * GLOBAL_CTX_DIM);
                }
            }

            if constexpr (AutoReset) {
                if (is_done) {
                    reset_procedural(b);
                    for (int i = 0; i < N; ++i) {
                        rdy_ptr[b * N + i] = 1;
                        size_t base = static_cast<size_t>(b * N + i);
                        float* g_i = grid_ptr + base * 6 * WIN * WIN;
                        compute_obs_and_shield(
                            env, i, d_min, d_max, alpha, eta, g_i,
                            nbr_ptr + base * K_NBR * NBR_DIM, prop_ptr + base * PROP_DIM,
                            mask_ptr + base * NUM_ACTIONS, filter_mode, risk_agg, horizon_aware
                        );
                        if constexpr (WritePriv) {
                            compute_privileged_critic_obs(
                                env, i, d_max, g_i, pgrid_ptr + base * 9 * WIN * WIN,
                                pnbr_ptr + base * K_NBR * NBR_DIM, gctx_ptr + base * GLOBAL_CTX_DIM
                            );
                        }
                    }
                }
            }
        }
    }

    void step(
        nb::ndarray<const int64_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> actions,
        nb::ndarray<float, nb::shape<-1, -1, 6, WIN, WIN>, nb::c_contig, nb::device::cpu> obs_grid,
        nb::ndarray<float, nb::shape<-1, -1, K_NBR, NBR_DIM>, nb::c_contig, nb::device::cpu> obs_nbr,
        nb::ndarray<float, nb::shape<-1, -1, PROP_DIM>, nb::c_contig, nb::device::cpu> obs_prop,
        nb::ndarray<uint8_t, nb::shape<-1, -1, NUM_ACTIONS>, nb::c_contig, nb::device::cpu> action_mask,
        nb::ndarray<float, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> rewards,
        nb::ndarray<uint8_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> ready_mask,
        nb::ndarray<uint8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> dones,
        std::optional<nb::ndarray<const int64_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>> comm_actions = std::nullopt,
        std::optional<nb::ndarray<uint8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>> term_reasons = std::nullopt
    ) {
        step_impl<false, false>(
            actions.data(), comm_actions ? comm_actions->data() : nullptr,
            obs_grid.data(), obs_nbr.data(), obs_prop.data(),
            nullptr, nullptr, nullptr, action_mask.data(), rewards.data(),
            ready_mask.data(), dones.data(), term_reasons ? term_reasons->data() : nullptr
        );
    }

    void step_with_priv(
        nb::ndarray<const int64_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> actions,
        nb::ndarray<float, nb::shape<-1, -1, 6, WIN, WIN>, nb::c_contig, nb::device::cpu> obs_grid,
        nb::ndarray<float, nb::shape<-1, -1, K_NBR, NBR_DIM>, nb::c_contig, nb::device::cpu> obs_nbr,
        nb::ndarray<float, nb::shape<-1, -1, PROP_DIM>, nb::c_contig, nb::device::cpu> obs_prop,
        nb::ndarray<float, nb::shape<-1, -1, 9, WIN, WIN>, nb::c_contig, nb::device::cpu> priv_grid,
        nb::ndarray<float, nb::shape<-1, -1, K_NBR, NBR_DIM>, nb::c_contig, nb::device::cpu> priv_nbr,
        nb::ndarray<float, nb::shape<-1, -1, GLOBAL_CTX_DIM>, nb::c_contig, nb::device::cpu> global_ctx,
        nb::ndarray<uint8_t, nb::shape<-1, -1, NUM_ACTIONS>, nb::c_contig, nb::device::cpu> action_mask,
        nb::ndarray<float, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> rewards,
        nb::ndarray<uint8_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> ready_mask,
        nb::ndarray<uint8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> dones,
        std::optional<nb::ndarray<const int64_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>> comm_actions = std::nullopt,
        std::optional<nb::ndarray<uint8_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>> term_reasons = std::nullopt,
        std::optional<nb::ndarray<float, nb::shape<-1, -1, 9, WIN, WIN>, nb::c_contig, nb::device::cpu>> terminal_priv_grid = std::nullopt,
        std::optional<nb::ndarray<float, nb::shape<-1, -1, K_NBR, NBR_DIM>, nb::c_contig, nb::device::cpu>> terminal_priv_nbr = std::nullopt,
        std::optional<nb::ndarray<float, nb::shape<-1, -1, PROP_DIM>, nb::c_contig, nb::device::cpu>> terminal_obs_prop = std::nullopt,
        std::optional<nb::ndarray<float, nb::shape<-1, -1, GLOBAL_CTX_DIM>, nb::c_contig, nb::device::cpu>> terminal_global_ctx = std::nullopt
    ) {
        step_impl<true, true>(
            actions.data(), comm_actions ? comm_actions->data() : nullptr,
            obs_grid.data(), obs_nbr.data(), obs_prop.data(),
            priv_grid.data(), priv_nbr.data(), global_ctx.data(),
            action_mask.data(), rewards.data(), ready_mask.data(), dones.data(),
            term_reasons ? term_reasons->data() : nullptr,
            terminal_priv_grid ? terminal_priv_grid->data() : nullptr,
            terminal_priv_nbr ? terminal_priv_nbr->data() : nullptr,
            terminal_obs_prop ? terminal_obs_prop->data() : nullptr,
            terminal_global_ctx ? terminal_global_ctx->data() : nullptr
        );
    }
};

NB_MODULE(vec_mapf_sim, m) {
    m.doc() = "C++20/OpenMP vectorized simulator (v2.0 specification parity)";

    nb::class_<EnvState>(m, "EnvState");

    nb::class_<EpisodeStats>(m, "EpisodeStats")
        .def_ro("primary_conflicts", &EpisodeStats::primary_conflicts)
        .def_ro("primary_vertex_conflicts", &EpisodeStats::primary_vertex_conflicts)
        .def_ro("primary_edge_conflicts", &EpisodeStats::primary_edge_conflicts)
        .def_ro("arbitration_cancellations", &EpisodeStats::arbitration_cancellations)
        .def_ro("wall_clip_attempts", &EpisodeStats::wall_clip_attempts)
        .def_ro("broadcasts_generated", &EpisodeStats::broadcasts_generated)
        .def_ro("link_attempts", &EpisodeStats::link_attempts)
        .def_ro("packets_delivered", &EpisodeStats::packets_delivered)
        .def_ro("fresh_updates_accepted", &EpisodeStats::fresh_updates_accepted)
        .def_ro("bytes_transmitted", &EpisodeStats::bytes_transmitted)
        .def_ro("soft_relax_events", &EpisodeStats::soft_relax_events)
        .def_ro("hard_infeasible_events", &EpisodeStats::hard_infeasible_events)
        .def_ro("dstar_budget_exhausted", &EpisodeStats::dstar_budget_exhausted)
        .def_ro("dstar_total_pops", &EpisodeStats::dstar_total_pops);

    nb::class_<VecMapfEnv>(m, "VecMapfEnv")
        .def(
            nb::init<int, int, int, int, float, int, int, int, float, float, uint64_t,
                     float, float, bool, float, float, float, float, float, bool,
                     std::string, std::string, bool, bool, std::string, int, bool>(),
            nb::arg("B"), nb::arg("H"), nb::arg("W"), nb::arg("N"),
            nb::arg("p_drop") = 0.2f, nb::arg("tau_max") = 3,
            nb::arg("d_min") = 1, nb::arg("d_max") = 3,
            nb::arg("alpha") = 0.7f, nb::arg("eta") = 0.15f, nb::arg("seed") = 42,
            nb::arg("gamma") = 0.99f, nb::arg("beta_shaping") = 0.25f, nb::arg("use_shaping") = true,
            nb::arg("r_first_goal") = 2.0f, nb::arg("r_team_done") = 5.0f, nb::arg("r_collision") = -5.0f,
            nb::arg("c_move") = -0.02f, nb::arg("c_wait") = -0.03f,
            nb::arg("terminate_on_collision") = false,
            nb::arg("filter_mode") = "aware", nb::arg("risk_agg") = "noisy_or",
            nb::arg("horizon_aware") = true, nb::arg("paired_event_keys") = true,
            nb::arg("broadcast_mode") = "decision", nb::arg("dstar_max_pops") = 1024,
            nb::arg("check_invariants") = true
        )
        .def_rw("filter_mode", &VecMapfEnv::filter_mode)
        .def_rw("risk_agg", &VecMapfEnv::risk_agg)
        .def_rw("horizon_aware", &VecMapfEnv::horizon_aware)
        .def_rw("alpha", &VecMapfEnv::alpha)
        .def_rw("eta", &VecMapfEnv::eta)
        .def_rw("max_ticks", &VecMapfEnv::max_ticks)
        .def_ro("d_min", &VecMapfEnv::d_min)
        .def_ro("d_max", &VecMapfEnv::d_max)
        .def("configure_stage", &VecMapfEnv::configure_stage)
        .def("set_lambda_comm", &VecMapfEnv::set_lambda_comm)
        .def("set_channel_mode", &VecMapfEnv::set_channel_mode)
        .def("reset_all", &VecMapfEnv::reset_all)
        .def("reset_instance", &VecMapfEnv::reset_instance)
        .def("get_state_snapshot", &VecMapfEnv::get_state_snapshot)
        .def("get_detailed_snapshot", &VecMapfEnv::get_detailed_snapshot)
        .def("clone_env_state", &VecMapfEnv::clone_env_state)
        .def("restore_env_state", &VecMapfEnv::restore_env_state)
        .def("step", &VecMapfEnv::step,
             nb::arg("actions"), nb::arg("obs_grid"), nb::arg("obs_nbr"),
             nb::arg("obs_prop"), nb::arg("action_mask"), nb::arg("rewards"),
             nb::arg("ready_mask"), nb::arg("dones"),
             nb::arg("comm_actions") = nb::none(), nb::arg("term_reasons") = nb::none())
        .def("step_with_priv", &VecMapfEnv::step_with_priv,
             nb::arg("actions"), nb::arg("obs_grid"), nb::arg("obs_nbr"),
             nb::arg("obs_prop"), nb::arg("priv_grid"), nb::arg("priv_nbr"),
             nb::arg("global_ctx"), nb::arg("action_mask"), nb::arg("rewards"),
             nb::arg("ready_mask"), nb::arg("dones"),
             nb::arg("comm_actions") = nb::none(), nb::arg("term_reasons") = nb::none(),
             nb::arg("terminal_priv_grid") = nb::none(), nb::arg("terminal_priv_nbr") = nb::none(),
             nb::arg("terminal_obs_prop") = nb::none(), nb::arg("terminal_global_ctx") = nb::none());

    nb::class_<DStarLiteSolver>(m, "DStarLiteSolver")
        .def(nb::init<>())
        .def("allocate", &DStarLiteSolver::allocate)
        .def("reset", &DStarLiteSolver::reset)
        .def("get_g", &DStarLiteSolver::get_g)
        .def("get_rhs", &DStarLiteSolver::get_rhs)
        .def_ro("last_converged", &DStarLiteSolver::last_converged)
        .def_ro("last_pops", &DStarLiteSolver::last_pops)
        .def_ro("budget_exhausted_count", &DStarLiteSolver::budget_exhausted_count)
        .def("notify_new_wall", [](DStarLiteSolver& s, int32_t wall_idx, int32_t cur_pos,
             nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> bmap) {
            s.notify_new_wall(wall_idx, cur_pos, bmap.data());
        })
        .def("compute_shortest_path", [](DStarLiteSolver& s, int32_t cur_pos,
             nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> bmap, int max_pops) {
            return s.compute_shortest_path(cur_pos, bmap.data(), max_pops);
        }, nb::arg("cur_pos"), nb::arg("bmap"), nb::arg("max_pops") = 1024);

    m.def("compute_max_transitions", &compute_max_transitions);
    m.def("eval_shield_once",
        [](int H, int W, int ego_y, int ego_x, int goal_y, int goal_x,
           int tick, int d_min, float alpha, float eta,
           nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> bmap,
           nb::ndarray<const int32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> nbr_pkts,
           nb::ndarray<float, nb::shape<6, WIN, WIN>, nb::c_contig, nb::device::cpu> obs_grid,
           nb::ndarray<float, nb::shape<K_NBR, NBR_DIM>, nb::c_contig, nb::device::cpu> obs_nbr,
           nb::ndarray<float, nb::shape<PROP_DIM>, nb::c_contig, nb::device::cpu> obs_prop,
           nb::ndarray<uint8_t, nb::shape<NUM_ACTIONS>, nb::c_contig, nb::device::cpu> action_mask,
           int d_max, std::string filter_mode, std::string risk_agg, bool horizon_aware) {
            const int K = static_cast<int>(nbr_pkts.shape(0));
            const int cols = (K > 0) ? static_cast<int>(nbr_pkts.shape(1)) : 0;
            EnvState env;
            env.allocate(H, W, K + 1, 1);
            env.tick = tick;
            env.pos_y[0] = env.dst_y[0] = static_cast<int16_t>(ego_y);
            env.pos_x[0] = env.dst_x[0] = static_cast<int16_t>(ego_x);
            env.goal_y[0] = static_cast<int16_t>(goal_y);
            env.goal_x[0] = static_cast<int16_t>(goal_x);
            std::copy(bmap.data(), bmap.data() + H * W, env.belief_maps.data());
            env.planners[0].reset(ego_y * W + ego_x, goal_y * W + goal_x);
            env.planners[0].compute_shortest_path(ego_y * W + ego_x, env.belief_maps.data(), H * W * 4);
            for (int k = 0; k < K; ++k) {
                Packet pkt;
                if (cols == 5) {
                    int sy = nbr_pkts(k, 0), sx = nbr_pkts(k, 1), act = nbr_pkts(k, 2), rem = nbr_pkts(k, 3), tx = nbr_pkts(k, 4);
                    int dy_p = sy, dx_p = sx;
                    if (rem > 0 && act < 4) {
                        int ny = sy + DY[act], nx = sx + DX[act];
                        if (ny >= 0 && ny < H && nx >= 0 && nx < W && bmap.data()[ny * W + nx] != 1) { dy_p = ny; dx_p = nx; }
                    }
                    pkt = Packet{static_cast<int16_t>(sy), static_cast<int16_t>(sx),
                                 static_cast<int16_t>(dy_p), static_cast<int16_t>(dx_p),
                                 static_cast<uint8_t>(rem), static_cast<uint8_t>(act), tx, tx, 1};
                } else {
                    pkt = Packet{static_cast<int16_t>(nbr_pkts(k, 0)), static_cast<int16_t>(nbr_pkts(k, 1)),
                                 static_cast<int16_t>(nbr_pkts(k, 2)), static_cast<int16_t>(nbr_pkts(k, 3)),
                                 static_cast<uint8_t>(nbr_pkts(k, 4)), static_cast<uint8_t>(nbr_pkts(k, 5)),
                                 nbr_pkts(k, 6), nbr_pkts(k, 6), 1};
                }
                env.last_rx[k + 1] = pkt;
            }
            compute_obs_and_shield(
                env, 0, d_min, d_max, alpha, eta,
                obs_grid.data(), obs_nbr.data(), obs_prop.data(), action_mask.data(),
                filter_mode, risk_agg, horizon_aware
            );
            return static_cast<int>(env.filter_status[0]);
        },
        nb::arg("H"), nb::arg("W"), nb::arg("ego_y"), nb::arg("ego_x"), nb::arg("goal_y"), nb::arg("goal_x"),
        nb::arg("tick"), nb::arg("d_min"), nb::arg("alpha"), nb::arg("eta"),
        nb::arg("bmap"), nb::arg("nbr_pkts"), nb::arg("obs_grid"), nb::arg("obs_nbr"),
        nb::arg("obs_prop"), nb::arg("action_mask"),
        nb::arg("d_max") = 3, nb::arg("filter_mode") = "aware",
        nb::arg("risk_agg") = "noisy_or", nb::arg("horizon_aware") = true
    );
}
