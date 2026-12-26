// C++20 pybind11 + OpenMP engine for PIT-Alpha Phase 3:
// 1. Exact bit-for-bit parity backtest vs. NumPy reference oracle (<= 1e-9).
// 2. High-throughput walk-forward strategy sweep (128,000+ configs, 8 weight modes,
//    execution delays, exponential decay, 1.0x/1.5x/2.0x cost stress, Newey-West 6-lag).
// 3. Combinatorial Purged Cross-Validation (CPCV, C(16,8)=12,870 splits) & PBO.
// 4. 20,000-draw 6-month Circular Block Bootstrap (tickforge METHOD.md pass bar).

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace {

inline double normal_cdf_upper(double z) {
    // One-sided upper tail P(Z >= z) = 0.5 * erfc(z / sqrt(2))
    return 0.5 * std::erfc(z * 0.70710678118654752440);
}

inline double compute_sharpe(const double* x, int start, int end) {
    int n = end - start;
    if (n < 2) return 0.0;
    double sum = 0.0;
    for (int i = start; i < end; ++i) sum += x[i];
    double mean = sum / static_cast<double>(n);
    double var = 0.0;
    for (int i = start; i < end; ++i) {
        double d = x[i] - mean;
        var += d * d;
    }
    var /= static_cast<double>(n - 1);
    double sd = std::sqrt(var);
    if (sd <= 1e-12) return 0.0;
    return (mean / sd) * std::sqrt(252.0);
}

inline double compute_newey_west_tstat(const double* x, int n, int max_lag = 6) {
    if (n < 10) return 0.0;
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= static_cast<double>(n);

    double gamma0 = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - mean;
        gamma0 += d * d;
    }
    gamma0 /= static_cast<double>(n);

    double lrv = gamma0;
    int L = std::min(max_lag, n - 2);
    for (int lag = 1; lag <= L; ++lag) {
        double w = 1.0 - static_cast<double>(lag) / static_cast<double>(L + 1);
        double cov = 0.0;
        for (int t = lag; t < n; ++t) {
            cov += (x[t] - mean) * (x[t - lag] - mean);
        }
        cov /= static_cast<double>(n);
        lrv += 2.0 * w * cov;
    }
    if (lrv <= 1e-18) return 0.0;
    double se = std::sqrt(lrv / static_cast<double>(n));
    return mean / se;
}

inline double compute_max_drawdown(const double* x, int n) {
    double eq = 1.0;
    double peak = 1.0;
    double max_dd = 0.0;
    for (int i = 0; i < n; ++i) {
        eq *= (1.0 + x[i]);
        if (eq > peak) peak = eq;
        double dd = (peak > 0.0) ? (peak - eq) / peak : 0.0;
        if (dd > max_dd) max_dd = dd;
    }
    return max_dd;
}

// Core exact parity backtest (matches build_cohort_weights_numpy + run_numpy_backtest <= 1e-9)
py::tuple run_backtest_cpp(
    py::array_t<double, py::array::c_style | py::array::forcecast> signals_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> returns_arr,
    int holding_days,
    double cost_bps,
    double quantile
) {
    auto s_buf = signals_arr.request();
    auto r_buf = returns_arr.request();
    if (s_buf.ndim != 2 || r_buf.ndim != 2 ||
        s_buf.shape[0] != r_buf.shape[0] || s_buf.shape[1] != r_buf.shape[1]) {
        throw std::invalid_argument("signals and returns must be matching 2D float64 arrays");
    }
    const int T = static_cast<int>(s_buf.shape[0]);
    const int N = static_cast<int>(s_buf.shape[1]);
    const int h = std::max(1, holding_days);
    const double* sig = static_cast<const double*>(s_buf.ptr);
    const double* ret = static_cast<const double*>(r_buf.ptr);

    std::vector<double> cohorts(static_cast<size_t>(T) * N, 0.0);
    std::vector<std::pair<double, int>> valid;
    valid.reserve(N);

    for (int t = 0; t < T; ++t) {
        valid.clear();
        const double* srow = sig + static_cast<size_t>(t) * N;
        for (int j = 0; j < N; ++j) {
            if (std::isfinite(srow[j])) {
                valid.emplace_back(srow[j], j);
            }
        }
        const int m = static_cast<int>(valid.size());
        if (m < 2) continue;
        int k = std::max(1, static_cast<int>(std::floor(static_cast<double>(m) * quantile)));
        if (2 * k > m) k = m / 2;
        if (k == 0) continue;

        std::stable_sort(valid.begin(), valid.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });

        double* crow = cohorts.data() + static_cast<size_t>(t) * N;
        const double inv_k = 1.0 / static_cast<double>(k);
        for (int i = 0; i < k; ++i) {
            crow[valid[i].second] = -inv_k;
            crow[valid[m - k + i].second] = inv_k;
        }
    }

    py::array_t<double> gross_arr(T);
    py::array_t<double> net_arr(T);
    py::array_t<double> turn_arr(T);
    double* gross = static_cast<double*>(gross_arr.request().ptr);
    double* net = static_cast<double*>(net_arr.request().ptr);
    double* turn = static_cast<double*>(turn_arr.request().ptr);

    std::vector<double> running(N, 0.0);
    std::vector<double> prev_w(N, 0.0);
    const double inv_h = 1.0 / static_cast<double>(h);
    const double cost_rate = cost_bps / 10000.0;

    for (int t = 0; t < T; ++t) {
        const double* c_add = cohorts.data() + static_cast<size_t>(t) * N;
        const double* c_sub = (t >= h) ? (cohorts.data() + static_cast<size_t>(t - h) * N) : nullptr;
        const double* rrow = ret + static_cast<size_t>(t) * N;

        double g = 0.0;
        double tr = 0.0;
        for (int j = 0; j < N; ++j) {
            running[j] += c_add[j];
            if (c_sub) running[j] -= c_sub[j];
            double w = running[j] * inv_h;
            tr += std::abs(w - prev_w[j]);
            double rv = std::isfinite(rrow[j]) ? rrow[j] : 0.0;
            g += w * rv;
            prev_w[j] = w;
        }
        tr *= 0.5;
        gross[t] = g;
        turn[t] = tr;
        net[t] = g - tr * cost_rate;
    }

    return py::make_tuple(gross_arr, net_arr, turn_arr);
}

// High-throughput OpenMP walk-forward strategy sweep for a shard of configs.
// Returns (metrics_2d [K x 14], block_sharpes_2d [K x S]) where S=16 contiguous blocks.
py::tuple run_sweep_shard_cpp(
    py::array_t<double, py::array::c_style | py::array::forcecast> signals_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> returns_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> vol20_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> mom52w_arr,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> sector_arr,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> year_idx_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> configs_arr,
    int n_blocks
) {
    auto s_buf = signals_arr.request();
    auto r_buf = returns_arr.request();
    auto v_buf = vol20_arr.request();
    auto m_buf = mom52w_arr.request();
    auto sec_buf = sector_arr.request();
    auto yr_buf = year_idx_arr.request();
    auto cfg_buf = configs_arr.request();

    const int T = static_cast<int>(s_buf.shape[0]);
    const int N = static_cast<int>(s_buf.shape[1]);
    const int K = static_cast<int>(cfg_buf.shape[0]);
    const int S = std::max(2, n_blocks);

    const double* sig = static_cast<const double*>(s_buf.ptr);
    const double* ret = static_cast<const double*>(r_buf.ptr);
    const double* vol20 = static_cast<const double*>(v_buf.ptr);
    const double* mom52 = static_cast<const double*>(m_buf.ptr);
    const int32_t* sector = static_cast<const int32_t*>(sec_buf.ptr);
    const int32_t* yr_idx = static_cast<const int32_t*>(yr_buf.ptr);
    const double* cfgs = static_cast<const double*>(cfg_buf.ptr);

    int max_yr = 0;
    for (int t = 0; t < T; ++t) max_yr = std::max(max_yr, static_cast<int>(yr_idx[t]));
    const int n_years = max_yr + 1;

    py::array_t<double> out_metrics({K, 14});
    py::array_t<double> out_blocks({K, S});
    double* metrics_ptr = static_cast<double*>(out_metrics.request().ptr);
    double* blocks_ptr = static_cast<double*>(out_blocks.request().ptr);

    // Precompute block boundaries [b_start, b_end)
    std::vector<int> b_edges(S + 1, 0);
    for (int b = 0; b <= S; ++b) {
        b_edges[b] = (b * T) / S;
    }

    // Group configs by (quantile, delay, weight_mode) to maximize cache locality
    #pragma omp parallel
    {
        std::vector<double> cohorts(static_cast<size_t>(T) * N, 0.0);
        std::vector<double> running(N, 0.0);
        std::vector<double> prev_w(N, 0.0);
        std::vector<double> gross(T, 0.0);
        std::vector<double> net(T, 0.0);
        std::vector<double> net15(T, 0.0);
        std::vector<double> net20(T, 0.0);
        std::vector<double> turn(T, 0.0);
        std::vector<std::pair<double, int>> valid;
        valid.reserve(N);
        std::vector<double> yr_ret(n_years, 0.0);

        #pragma omp for schedule(dynamic, 16)
        for (int ci = 0; ci < K; ++ci) {
            const double* c = cfgs + static_cast<size_t>(ci) * 6;
            const int h = std::max(1, static_cast<int>(std::llround(c[0])));
            const double q = c[1];
            const int delay = std::max(0, static_cast<int>(std::llround(c[2])));
            const int wmode = static_cast<int>(std::llround(c[3]));
            const double decay_hl = c[4];
            const double cost_bps = c[5];

            std::fill(cohorts.begin(), cohorts.end(), 0.0);

            for (int t = 0; t < T; ++t) {
                const int t_exec = t + delay;
                if (t_exec >= T) break;
                valid.clear();
                const double* srow = sig + static_cast<size_t>(t) * N;
                const double* vrow = vol20 + static_cast<size_t>(t) * N;
                const double* mrow = mom52 + static_cast<size_t>(t) * N;

                // Optional sector demean (wmode == 7)
                double sec_sum[32] = {0.0};
                int sec_cnt[32] = {0};
                if (wmode == 7) {
                    for (int j = 0; j < N; ++j) {
                        if (std::isfinite(srow[j])) {
                            int sid = std::clamp(static_cast<int>(sector[j]), 0, 31);
                            sec_sum[sid] += srow[j];
                            sec_cnt[sid] += 1;
                        }
                    }
                }

                // Optional vol filter threshold (wmode == 5: skip top-10% realized vol)
                double vol_cap = std::numeric_limits<double>::infinity();
                if (wmode == 5) {
                    std::vector<double> vs;
                    vs.reserve(64);
                    for (int j = 0; j < N; ++j) {
                        if (std::isfinite(srow[j]) && std::isfinite(vrow[j]) && vrow[j] > 0.0) {
                            vs.push_back(vrow[j]);
                        }
                    }
                    if (vs.size() >= 10) {
                        size_t idx90 = (vs.size() * 9) / 10;
                        std::nth_element(vs.begin(), vs.begin() + idx90, vs.end());
                        vol_cap = vs[idx90];
                    }
                }

                for (int j = 0; j < N; ++j) {
                    if (!std::isfinite(srow[j])) continue;
                    if (wmode == 5 && std::isfinite(vrow[j]) && vrow[j] > vol_cap) continue;
                    double val = srow[j];
                    if (wmode == 6 && std::isfinite(mrow[j])) {
                        // tickforge Round 66 52-week-high / momentum confirmation overlay
                        val = 0.65 * val + 0.35 * std::clamp(mrow[j], -1.0, 1.0);
                    } else if (wmode == 7) {
                        int sid = std::clamp(static_cast<int>(sector[j]), 0, 31);
                        if (sec_cnt[sid] > 1) val -= sec_sum[sid] / static_cast<double>(sec_cnt[sid]);
                    }
                    valid.emplace_back(val, j);
                }

                const int m = static_cast<int>(valid.size());
                if (m < 2) continue;
                int k = std::max(1, static_cast<int>(std::floor(static_cast<double>(m) * q)));
                if (2 * k > m) k = m / 2;
                if (k == 0) continue;

                std::stable_sort(valid.begin(), valid.end(),
                                 [](const auto& a, const auto& b) { return a.first < b.first; });

                double* crow = cohorts.data() + static_cast<size_t>(t_exec) * N;
                const double inv_k = 1.0 / static_cast<double>(k);

                if (wmode == 1) {
                    // Signal-proportional within top/bottom legs
                    double lsum = 0.0, ssum = 0.0;
                    for (int i = 0; i < k; ++i) {
                        ssum += std::abs(valid[i].first) + 0.05;
                        lsum += std::abs(valid[m - k + i].first) + 0.05;
                    }
                    for (int i = 0; i < k; ++i) {
                        crow[valid[i].second] -= (std::abs(valid[i].first) + 0.05) / ssum;
                        crow[valid[m - k + i].second] += (std::abs(valid[m - k + i].first) + 0.05) / lsum;
                    }
                } else if (wmode == 2) {
                    // Inverse 20d realized-volatility weighting
                    double lsum = 0.0, ssum = 0.0;
                    for (int i = 0; i < k; ++i) {
                        double vs = std::isfinite(vrow[valid[i].second]) ? std::max(0.005, vrow[valid[i].second]) : 0.02;
                        double vl = std::isfinite(vrow[valid[m - k + i].second]) ? std::max(0.005, vrow[valid[m - k + i].second]) : 0.02;
                        ssum += 1.0 / vs;
                        lsum += 1.0 / vl;
                    }
                    for (int i = 0; i < k; ++i) {
                        double vs = std::isfinite(vrow[valid[i].second]) ? std::max(0.005, vrow[valid[i].second]) : 0.02;
                        double vl = std::isfinite(vrow[valid[m - k + i].second]) ? std::max(0.005, vrow[valid[m - k + i].second]) : 0.02;
                        crow[valid[i].second] -= (1.0 / vs) / ssum;
                        crow[valid[m - k + i].second] += (1.0 / vl) / lsum;
                    }
                } else if (wmode == 3) {
                    // Long-only leg
                    for (int i = 0; i < k; ++i) crow[valid[m - k + i].second] += inv_k;
                } else if (wmode == 4) {
                    // Short-only leg
                    for (int i = 0; i < k; ++i) crow[valid[i].second] -= inv_k;
                } else {
                    // Equal-weight L/S (wmode 0, 5, 6, 7)
                    for (int i = 0; i < k; ++i) {
                        crow[valid[i].second] -= inv_k;
                        crow[valid[m - k + i].second] += inv_k;
                    }
                }
            }

            std::fill(running.begin(), running.end(), 0.0);
            std::fill(prev_w.begin(), prev_w.end(), 0.0);
            std::fill(yr_ret.begin(), yr_ret.end(), 0.0);

            const double inv_h = 1.0 / static_cast<double>(h);
            const double alpha = (decay_hl > 0.0) ? std::exp(-std::log(2.0) / decay_hl) : 1.0;
            const double norm_exp = (decay_hl > 0.0) ? (1.0 - alpha) / (1.0 - std::pow(alpha, h)) : inv_h;
            const double c_rate = cost_bps / 10000.0;

            double sum_turn = 0.0;
            for (int t = 0; t < T; ++t) {
                const double* c_add = cohorts.data() + static_cast<size_t>(t) * N;
                const double* c_sub = (decay_hl <= 0.0 && t >= h)
                    ? (cohorts.data() + static_cast<size_t>(t - h) * N)
                    : nullptr;
                const double* rrow = ret + static_cast<size_t>(t) * N;

                double g = 0.0;
                double tr = 0.0;
                for (int j = 0; j < N; ++j) {
                    if (decay_hl > 0.0) {
                        running[j] = running[j] * alpha + c_add[j];
                    } else {
                        running[j] += c_add[j];
                        if (c_sub) running[j] -= c_sub[j];
                    }
                    double w = running[j] * norm_exp;
                    tr += std::abs(w - prev_w[j]);
                    double rv = std::isfinite(rrow[j]) ? rrow[j] : 0.0;
                    g += w * rv;
                    prev_w[j] = w;
                }
                tr *= 0.5;
                sum_turn += tr;
                gross[t] = g;
                turn[t] = tr;
                net[t] = g - tr * c_rate;
                net15[t] = g - tr * (c_rate * 1.5);
                net20[t] = g - tr * (c_rate * 2.0);
                yr_ret[yr_idx[t]] += net[t];
            }

            double g_sh = compute_sharpe(gross.data(), 0, T);
            double n_sh = compute_sharpe(net.data(), 0, T);
            double n_sh15 = compute_sharpe(net15.data(), 0, T);
            double n_sh20 = compute_sharpe(net20.data(), 0, T);

            double mean_net = 0.0;
            for (int t = 0; t < T; ++t) mean_net += net[t];
            mean_net /= static_cast<double>(T);
            double var_net = 0.0;
            for (int t = 0; t < T; ++t) {
                double d = net[t] - mean_net;
                var_net += d * d;
            }
            var_net /= static_cast<double>(std::max(1, T - 1));
            double ann_ret = mean_net * 252.0;
            double ann_vol = std::sqrt(var_net) * std::sqrt(252.0);
            double max_dd = compute_max_drawdown(net.data(), T);
            double calmar = (max_dd > 1e-9) ? (ann_ret / max_dd) : 0.0;
            double ann_turn = (sum_turn / static_cast<double>(T)) * 252.0;
            double nw_t = compute_newey_west_tstat(net.data(), T, 6);
            double nw_p = normal_cdf_upper(nw_t);

            int pos_yrs = 0;
            for (int y = 0; y < n_years; ++y) {
                if (yr_ret[y] > 0.0) pos_yrs += 1;
            }
            double pct_pos_yrs = static_cast<double>(pos_yrs) / static_cast<double>(std::max(1, n_years));
            double h1_sh = compute_sharpe(net.data(), 0, T / 2);
            double h2_sh = compute_sharpe(net.data(), T / 2, T);

            double* mrow = metrics_ptr + static_cast<size_t>(ci) * 14;
            mrow[0] = g_sh;
            mrow[1] = n_sh;
            mrow[2] = n_sh15;
            mrow[3] = n_sh20;
            mrow[4] = ann_ret;
            mrow[5] = ann_vol;
            mrow[6] = max_dd;
            mrow[7] = ann_turn;
            mrow[8] = calmar;
            mrow[9] = nw_t;
            mrow[10] = nw_p;
            mrow[11] = pct_pos_yrs;
            mrow[12] = h1_sh;
            mrow[13] = h2_sh;

            double* brow = blocks_ptr + static_cast<size_t>(ci) * S;
            for (int b = 0; b < S; ++b) {
                // Purge boundary: trim min(h, 5) days from start of each block
                int b_start = std::min(b_edges[b] + std::min(h, 5), b_edges[b + 1]);
                brow[b] = compute_sharpe(net.data(), b_start, b_edges[b + 1]);
            }
        }
    }

    return py::make_tuple(out_metrics, out_blocks);
}

// Exact C(16, 8) = 12,870 Combinatorial Purged Cross-Validation (CPCV) & PBO in C++20 + OpenMP.
py::dict compute_cpcv_pbo_cpp(
    py::array_t<double, py::array::c_style | py::array::forcecast> block_sharpes_arr
) {
    auto buf = block_sharpes_arr.request();
    if (buf.ndim != 2) throw std::invalid_argument("block_sharpes must be 2D (K x S)");
    const int K = static_cast<int>(buf.shape[0]);
    const int S = static_cast<int>(buf.shape[1]);
    if (S != 16 || K < 2) {
        throw std::invalid_argument("CPCV expects S=16 contiguous blocks and K>=2 configs");
    }
    const double* B = static_cast<const double*>(buf.ptr);

    // Enumerate all C(16, 8) = 12,870 bitmasks with popcount == 8
    std::vector<uint16_t> masks;
    masks.reserve(12870);
    for (uint32_t m = 0; m < (1u << 16); ++m) {
        if (__builtin_popcount(m) == 8) {
            masks.push_back(static_cast<uint16_t>(m));
        }
    }
    const int n_splits = static_cast<int>(masks.size());

    // Precompute total sum per config so OOS mean = (total - IS_sum) / 8
    std::vector<double> row_total(K, 0.0);
    for (int i = 0; i < K; ++i) {
        double s = 0.0;
        const double* row = B + static_cast<size_t>(i) * 16;
        for (int b = 0; b < 16; ++b) s += row[b];
        row_total[i] = s;
    }

    std::vector<double> logits(n_splits, 0.0);
    std::vector<double> is_best_vec(n_splits, 0.0);
    std::vector<double> oos_best_vec(n_splits, 0.0);
    int pbo_hits = 0;
    int oos_loss_hits = 0;

    #pragma omp parallel for reduction(+:pbo_hits,oos_loss_hits) schedule(static)
    for (int sp = 0; sp < n_splits; ++sp) {
        const uint16_t mask = masks[sp];
        int is_idx[8];
        int cnt = 0;
        for (int b = 0; b < 16; ++b) {
            if (mask & (1u << b)) is_idx[cnt++] = b;
        }

        int best_i = 0;
        double best_is = -1e30;
        double best_oos = 0.0;

        // Pass 1: find IS-optimal configuration c*
        for (int i = 0; i < K; ++i) {
            const double* row = B + static_cast<size_t>(i) * 16;
            double is_sum = row[is_idx[0]] + row[is_idx[1]] + row[is_idx[2]] + row[is_idx[3]]
                          + row[is_idx[4]] + row[is_idx[5]] + row[is_idx[6]] + row[is_idx[7]];
            double is_mean = is_sum * 0.125;
            if (is_mean > best_is) {
                best_is = is_mean;
                best_i = i;
                best_oos = (row_total[i] - is_sum) * 0.125;
            }
        }

        // Pass 2: compute exact OOS relative rank omega_bar of c* across all K configs
        int n_worse = 0;
        int n_tie = 0;
        for (int i = 0; i < K; ++i) {
            const double* row = B + static_cast<size_t>(i) * 16;
            double is_sum = row[is_idx[0]] + row[is_idx[1]] + row[is_idx[2]] + row[is_idx[3]]
                          + row[is_idx[4]] + row[is_idx[5]] + row[is_idx[6]] + row[is_idx[7]];
            double oos_mean = (row_total[i] - is_sum) * 0.125;
            if (oos_mean < best_oos - 1e-12) n_worse += 1;
            else if (std::abs(oos_mean - best_oos) <= 1e-12) n_tie += 1;
        }
        double rank = (static_cast<double>(n_worse) + 0.5 * static_cast<double>(n_tie))
                    / static_cast<double>(K);
        double w_clamped = std::clamp(rank, 1.0 / (K + 1.0), 1.0 - 1.0 / (K + 1.0));
        double lam = std::log(w_clamped / (1.0 - w_clamped));

        logits[sp] = lam;
        is_best_vec[sp] = best_is;
        oos_best_vec[sp] = best_oos;
        if (lam <= 0.0) pbo_hits += 1;
        if (best_oos <= 0.0) oos_loss_hits += 1;
    }

    double mean_is = std::accumulate(is_best_vec.begin(), is_best_vec.end(), 0.0) / n_splits;
    double mean_oos = std::accumulate(oos_best_vec.begin(), oos_best_vec.end(), 0.0) / n_splits;

    // 20-bin histogram of logits in [-5.0, +5.0]
    const int n_bins = 20;
    std::vector<int> hist(n_bins, 0);
    for (double lam : logits) {
        double clamped = std::clamp(lam, -5.0, 4.9999);
        int bin = static_cast<int>((clamped + 5.0) / 10.0 * n_bins);
        hist[std::clamp(bin, 0, n_bins - 1)] += 1;
    }

    py::dict res;
    res["n_configs"] = K;
    res["n_splits"] = n_splits;
    res["total_evaluations"] = static_cast<int64_t>(K) * static_cast<int64_t>(n_splits);
    res["pbo"] = static_cast<double>(pbo_hits) / static_cast<double>(n_splits);
    res["prob_loss_oos"] = static_cast<double>(oos_loss_hits) / static_cast<double>(n_splits);
    res["mean_is_sharpe"] = mean_is;
    res["mean_oos_sharpe"] = mean_oos;
    res["sharpe_degradation"] = mean_is - mean_oos;
    res["logit_hist_bins"] = hist;
    res["logit_hist_min"] = -5.0;
    res["logit_hist_max"] = 5.0;
    return res;
}

// 20,000-draw 6-month Circular Block Bootstrap (tickforge METHOD.md Section 4)
py::dict circular_block_bootstrap_cpp(
    py::array_t<double, py::array::c_style | py::array::forcecast> daily_returns_arr,
    int block_len,
    int n_draws,
    uint64_t seed
) {
    auto buf = daily_returns_arr.request();
    const int T = static_cast<int>(buf.size);
    const double* r = static_cast<const double*>(buf.ptr);
    if (T < 10) {
        py::dict out;
        out["observed_mean"] = 0.0;
        out["p_value_one_sided"] = 1.0;
        out["n_draws"] = n_draws;
        return out;
    }

    double obs_mean = 0.0;
    for (int i = 0; i < T; ++i) obs_mean += r[i];
    obs_mean /= static_cast<double>(T);

    // Center returns under H0: mean == 0
    std::vector<double> centered(T);
    for (int i = 0; i < T; ++i) centered[i] = r[i] - obs_mean;

    const int B = std::clamp(block_len, 1, T);
    const int n_blocks_draw = (T + B - 1) / B;
    int ge_hits = 0;

    #pragma omp parallel for reduction(+:ge_hits) schedule(static)
    for (int d = 0; d < n_draws; ++d) {
        std::mt19937_64 rng(seed + static_cast<uint64_t>(d) * 0x9e3779b97f4a7c15ULL);
        double s = 0.0;
        int filled = 0;
        for (int blk = 0; blk < n_blocks_draw; ++blk) {
            int start = static_cast<int>(rng() % static_cast<uint64_t>(T));
            int take = std::min(B, T - filled);
            for (int j = 0; j < take; ++j) {
                s += centered[(start + j) % T];
            }
            filled += take;
        }
        double b_mean = s / static_cast<double>(T);
        if (b_mean >= obs_mean) ge_hits += 1;
    }

    py::dict out;
    out["observed_mean"] = obs_mean;
    out["p_value_one_sided"] = static_cast<double>(ge_hits + 1) / static_cast<double>(n_draws + 1);
    out["n_draws"] = n_draws;
    out["block_len"] = B;
    return out;
}

}  // namespace

PYBIND11_MODULE(pit_alpha_core, m) {
    m.doc() = "PIT-Alpha Phase 3 C++20 pybind11 + OpenMP backtest, CPCV/PBO, and bootstrap core";
    m.def("run_backtest_cpp", &run_backtest_cpp,
          py::arg("signals"), py::arg("returns"),
          py::arg("holding_days") = 21, py::arg("cost_bps") = 10.0, py::arg("quantile") = 0.20);
    m.def("run_sweep_shard_cpp", &run_sweep_shard_cpp,
          py::arg("signals"), py::arg("returns"), py::arg("vol20"),
          py::arg("mom52w"), py::arg("sector"), py::arg("year_idx"),
          py::arg("configs"), py::arg("n_blocks") = 16);
    m.def("compute_cpcv_pbo_cpp", &compute_cpcv_pbo_cpp, py::arg("block_sharpes"));
    m.def("circular_block_bootstrap_cpp", &circular_block_bootstrap_cpp,
          py::arg("daily_returns"), py::arg("block_len") = 126,
          py::arg("n_draws") = 20000, py::arg("seed") = 42);
}
