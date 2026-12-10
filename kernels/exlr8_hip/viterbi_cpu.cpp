// Portable C++17 CPU reference implementation of exlr8_rocm_enc.h.
//
// Shares exlr8_enc_common.h bit-for-bit with the ROCm/HIP backend so unit tests
// and CPU-only environments execute the exact same E4M3FN rounding, codebooks,
// tile permutation, tail-biting Viterbi search, Hadamard rotation, and block-16
// Cholesky LDLQ math without requiring libamdhip64.so on the host.
//
// Dual-licensed under MIT or Apache-2.0, at your option.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <utility>
#include <vector>

#include "exlr8_enc_common.h"
#include "exlr8_rocm_enc.h"

namespace {

constexpr float INF_COST = 1e30f;
constexpr int32_t RC_BAD_ALLOC = -3001;
constexpr int32_t RC_UNKNOWN_EXC = -3000;

void pack_stream_bits(const std::vector<uint32_t> &states, int n_steps, int step_bits, int k2, int16_t *out_codes) {
  const int nw32 = 4 * k2;
  std::vector<uint32_t> words(static_cast<size_t>(nw32), 0u);
  int bit_pos = 0;
  const uint32_t mask = (1u << step_bits) - 1u;
  for (int i = 0; i < n_steps; ++i) {
    const uint32_t emit = states[static_cast<size_t>(i)] & mask;
    for (int b = step_bits - 1; b >= 0; --b) {
      const uint32_t bit = (emit >> b) & 1u;
      const int w = bit_pos >> 5;
      const int shift = 31 - (bit_pos & 31);
      words[static_cast<size_t>(w)] |= (bit << shift);
      ++bit_pos;
    }
  }
  for (int w = 0; w < nw32; ++w) {
    out_codes[2 * w + 0] = static_cast<int16_t>(words[static_cast<size_t>(w)] & 0xFFFFu);
    out_codes[2 * w + 1] = static_cast<int16_t>((words[static_cast<size_t>(w)] >> 16) & 0xFFFFu);
  }
}

struct Single16Scratch {
  std::vector<float> lut;
  std::vector<float> cost_a;
  std::vector<float> cost_b;
  std::vector<uint8_t> backptr;

  void prepare(int cb) {
    if (lut.size() != 65536u) {
      lut.resize(65536u);
      cost_a.resize(65536u);
      cost_b.resize(65536u);
      backptr.resize(static_cast<size_t>(256) * 65536u);
    }
    for (int s = 0; s < 65536; ++s) {
      lut[static_cast<size_t>(s)] = exlr8::codebook_eval_single(static_cast<uint32_t>(s), cb);
    }
  }
};

void run_single16_beam_pass(const float *stream_target, int step_bits, const std::vector<float> &lut, int pin_state,
                            int beam_width, std::vector<uint32_t> &out_states) {
  const int n_emit = 1 << step_bits;
  const uint32_t state_mask = 0xFFFFu;
  const int tail_steps = (16 + step_bits - 1) / step_bits;

  struct Node {
    uint32_t state;
    float cost;
    int prev_idx;
  };

  std::vector<std::vector<Node>> layers(257);
  if (pin_state < 0) {
    const int init_n = std::min(beam_width, 512);
    layers[0].reserve(static_cast<size_t>(init_n));
    for (int i = 0; i < init_n; ++i) {
      layers[0].push_back({static_cast<uint32_t>((i * 40503u) & state_mask), 0.0f, -1});
    }
  } else {
    layers[0].push_back({static_cast<uint32_t>(pin_state) & state_mask, 0.0f, -1});
  }

  std::vector<Node> cands;
  for (int step = 0; step < 256; ++step) {
    const float tgt = stream_target[step];
    const int rem_after = 255 - step;
    const bool force_tail = (pin_state >= 0) && (rem_after < tail_steps);

    cands.clear();
    const auto &prev_layer = layers[static_cast<size_t>(step)];
    for (int pi = 0; pi < static_cast<int>(prev_layer.size()); ++pi) {
      const Node &pn = prev_layer[static_cast<size_t>(pi)];
      if (force_tail) {
        const int shift_from_end = rem_after * step_bits;
        const int fixed_bits = std::min(step_bits, 16 - shift_from_end);
        const int free_bits = step_bits - fixed_bits;
        const uint32_t fixed_mask = (1u << fixed_bits) - 1u;
        const uint32_t fixed_val = (static_cast<uint32_t>(pin_state) >> shift_from_end) & fixed_mask;
        const int n_free = 1 << free_bits;
        for (int hi = 0; hi < n_free; ++hi) {
          const uint32_t emit = (static_cast<uint32_t>(hi) << fixed_bits) | fixed_val;
          const uint32_t ns = ((pn.state << step_bits) | emit) & state_mask;
          const float diff = lut[ns] - tgt;
          cands.push_back({ns, pn.cost + diff * diff, pi});
        }
      } else {
        for (int emit = 0; emit < n_emit; ++emit) {
          const uint32_t ns = ((pn.state << step_bits) | static_cast<uint32_t>(emit)) & state_mask;
          const float diff = lut[ns] - tgt;
          cands.push_back({ns, pn.cost + diff * diff, pi});
        }
      }
    }

    std::sort(cands.begin(), cands.end(), [](const Node &a, const Node &b) {
      if (a.state != b.state) return a.state < b.state;
      return a.cost < b.cost;
    });
    size_t write_idx = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
      if (write_idx == 0 || cands[i].state != cands[write_idx - 1].state) cands[write_idx++] = cands[i];
    }
    cands.resize(write_idx);
    if (static_cast<int>(cands.size()) > beam_width) {
      std::nth_element(cands.begin(), cands.begin() + beam_width, cands.end(),
                       [](const Node &a, const Node &b) { return a.cost < b.cost; });
      cands.resize(static_cast<size_t>(beam_width));
    }
    layers[static_cast<size_t>(step + 1)] = cands;
  }

  const auto &last = layers[256];
  int best_i = 0;
  for (int i = 1; i < static_cast<int>(last.size()); ++i) {
    if (last[static_cast<size_t>(i)].cost < last[static_cast<size_t>(best_i)].cost) best_i = i;
  }
  if (pin_state < 0) {
    out_states.assign(1, last[static_cast<size_t>(best_i)].state);
    return;
  }
  out_states.assign(256, 0u);
  int idx = best_i;
  for (int step = 255; step >= 0; --step) {
    const Node &nd = layers[static_cast<size_t>(step + 1)][static_cast<size_t>(idx)];
    out_states[static_cast<size_t>(step)] = nd.state;
    idx = nd.prev_idx;
  }
}

void encode_tile_single16(const float *stream_target, int k2, int beam_width, Single16Scratch &sc, int16_t *out_codes,
                          float *out_decoded, float *out_mse) {
  const int step_bits = k2 / 2;
  const int n_preds = 1 << step_bits;
  const int shift_hi = 16 - step_bits;
  const auto &lut = sc.lut;

  std::vector<uint32_t> states(256, 0u);
  if (beam_width > 0) {
    std::vector<uint32_t> pin_vec;
    run_single16_beam_pass(stream_target, step_bits, lut, -1, beam_width, pin_vec);
    run_single16_beam_pass(stream_target, step_bits, lut, static_cast<int>(pin_vec[0]), beam_width, states);
  } else {
    auto &cost_a = sc.cost_a;
    auto &cost_b = sc.cost_b;
    auto &backptr = sc.backptr;
    std::fill(cost_a.begin(), cost_a.end(), 0.0f);

    // Pass 1: uniform start to select tail-biting ring pin state.
    for (int step = 0; step < 256; ++step) {
      const float tgt = stream_target[step];
      for (int s = 0; s < 65536; ++s) {
        const int base_prev = s >> step_bits;
        float best = INF_COST;
        for (int p = 0; p < n_preds; ++p) {
          const float c = cost_a[static_cast<size_t>(base_prev | (p << shift_hi))];
          if (c < best) best = c;
        }
        const float diff = lut[static_cast<size_t>(s)] - tgt;
        cost_b[static_cast<size_t>(s)] = best + diff * diff;
      }
      cost_a.swap(cost_b);
    }

    int pin_state = 0;
    float best_p1 = cost_a[0];
    for (int s = 1; s < 65536; ++s) {
      if (cost_a[static_cast<size_t>(s)] < best_p1) {
        best_p1 = cost_a[static_cast<size_t>(s)];
        pin_state = s;
      }
    }

    // Pass 2: pinned closed ring from pin_state back to pin_state.
    std::fill(cost_a.begin(), cost_a.end(), INF_COST);
    cost_a[static_cast<size_t>(pin_state)] = 0.0f;

    for (int step = 0; step < 256; ++step) {
      const float tgt = stream_target[step];
      uint8_t *bp_row = backptr.data() + static_cast<size_t>(step) * 65536u;
      for (int s = 0; s < 65536; ++s) {
        const int base_prev = s >> step_bits;
        float best = INF_COST;
        int best_p = 0;
        for (int p = 0; p < n_preds; ++p) {
          const float c = cost_a[static_cast<size_t>(base_prev | (p << shift_hi))];
          if (c < best) {
            best = c;
            best_p = p;
          }
        }
        const float diff = lut[static_cast<size_t>(s)] - tgt;
        cost_b[static_cast<size_t>(s)] = best + diff * diff;
        bp_row[s] = static_cast<uint8_t>(best_p);
      }
      cost_a.swap(cost_b);
    }

    int cur = pin_state;
    for (int step = 255; step >= 0; --step) {
      states[static_cast<size_t>(step)] = static_cast<uint32_t>(cur);
      const int p = static_cast<int>(backptr[static_cast<size_t>(step) * 65536u + static_cast<size_t>(cur)]);
      cur = (cur >> step_bits) | (p << shift_hi);
    }
  }

  pack_stream_bits(states, 256, step_bits, k2, out_codes);
  if (out_decoded || out_mse) {
    double sq_err = 0.0;
    for (int i = 0; i < 256; ++i) {
      const float v = lut[states[static_cast<size_t>(i)]];
      const double d = static_cast<double>(v) - static_cast<double>(stream_target[i]);
      sq_err += d * d;
      if (out_decoded) out_decoded[exlr8::tile_perm_index(i)] = v;
    }
    if (out_mse) *out_mse = static_cast<float>(sq_err);
  }
}

void run_pair20_full_pass(const float *stream_target, int k2, int cb, int start_step, int pin_state,
                          std::vector<uint32_t> &out_states, float &out_cost) {
  const int n_states = 1048576;
  const int step_bits = k2;
  const int n_preds = 1 << step_bits;
  const int shift_hi = 20 - step_bits;

  std::vector<float> cost_a(static_cast<size_t>(n_states), INF_COST);
  std::vector<float> cost_b(static_cast<size_t>(n_states), INF_COST);
  if (pin_state < 0) {
    std::fill(cost_a.begin(), cost_a.end(), 0.0f);
  } else {
    cost_a[static_cast<size_t>(pin_state)] = 0.0f;
  }

  std::vector<uint16_t> backptr;
  if (pin_state >= 0) {
    backptr.assign(static_cast<size_t>(128) * static_cast<size_t>(n_states), 0u);
  }

  for (int t = 0; t < 128; ++t) {
    const int step = (start_step + t) & 127;
    const float t0 = stream_target[2 * step];
    const float t1 = stream_target[2 * step + 1];
    uint16_t *bp_row = (pin_state >= 0) ? (backptr.data() + static_cast<size_t>(t) * n_states) : nullptr;
    for (int s = 0; s < n_states; ++s) {
      const int base_prev = s >> step_bits;
      float best = INF_COST;
      int best_p = 0;
      for (int p = 0; p < n_preds; ++p) {
        const float c = cost_a[static_cast<size_t>(base_prev | (p << shift_hi))];
        if (c < best) {
          best = c;
          best_p = p;
        }
      }
      float v0 = 0.0f, v1 = 0.0f;
      exlr8::codebook_eval_pair(static_cast<uint32_t>(s), cb, v0, v1);
      const float d0 = v0 - t0;
      const float d1 = v1 - t1;
      cost_b[static_cast<size_t>(s)] = best + d0 * d0 + d1 * d1;
      if (bp_row) bp_row[s] = static_cast<uint16_t>(best_p);
    }
    cost_a.swap(cost_b);
  }

  if (pin_state < 0) {
    int best_s = 0;
    float best_v = cost_a[0];
    for (int s = 1; s < n_states; ++s) {
      if (cost_a[static_cast<size_t>(s)] < best_v) {
        best_v = cost_a[static_cast<size_t>(s)];
        best_s = s;
      }
    }
    out_states.assign(1, static_cast<uint32_t>(best_s));
    out_cost = best_v;
    return;
  }

  out_cost = cost_a[static_cast<size_t>(pin_state)];
  out_states.assign(128, 0u);
  int cur = pin_state;
  for (int t = 127; t >= 0; --t) {
    const int step = (start_step + t) & 127;
    out_states[static_cast<size_t>(step)] = static_cast<uint32_t>(cur);
    const int p = static_cast<int>(backptr[static_cast<size_t>(t) * n_states + static_cast<size_t>(cur)]);
    cur = (cur >> step_bits) | (p << shift_hi);
  }
}

// Fast bounded-beam closed-ring Viterbi for 20-bit pair codebooks on CPU when beam_width > 0.
// Enforces exact ring closure on the final ceil(20 / step_bits) steps so decoded bits match
// the scored ring identically.
void run_pair20_beam_pass(const float *stream_target, int k2, int cb, int start_step, int pin_state, int beam_width,
                          std::vector<uint32_t> &out_states, float &out_cost) {
  const int step_bits = k2;
  const int n_emit = 1 << step_bits;
  const uint32_t state_mask = 0xFFFFFu;
  const int tail_steps = (20 + step_bits - 1) / step_bits;

  struct Node {
    uint32_t state;
    float cost;
    int prev_idx;
  };

  std::vector<std::vector<Node>> layers(129);
  if (pin_state < 0) {
    const int init_n = std::min(beam_width, 1024);
    layers[0].reserve(static_cast<size_t>(init_n));
    for (int i = 0; i < init_n; ++i) {
      uint32_t s = static_cast<uint32_t>((i * 2654435761u) & state_mask);
      layers[0].push_back({s, 0.0f, -1});
    }
  } else {
    layers[0].push_back({static_cast<uint32_t>(pin_state) & state_mask, 0.0f, -1});
  }

  std::vector<Node> cands;
  for (int t = 0; t < 128; ++t) {
    const int step = (start_step + t) & 127;
    const float t0 = stream_target[2 * step];
    const float t1 = stream_target[2 * step + 1];
    const int rem_after = 127 - t;
    const bool force_tail = (pin_state >= 0) && (rem_after < tail_steps);

    cands.clear();
    const auto &prev_layer = layers[static_cast<size_t>(t)];
    for (int pi = 0; pi < static_cast<int>(prev_layer.size()); ++pi) {
      const Node &pn = prev_layer[static_cast<size_t>(pi)];
      if (force_tail) {
        // Constrain only the bits that remain in the 20-bit state at t == 127;
        // any higher bits of this emission that shift out before t == 127 stay free.
        const int shift_from_end = rem_after * step_bits;
        const int fixed_bits = std::min(step_bits, 20 - shift_from_end);
        const int free_bits = step_bits - fixed_bits;
        const uint32_t fixed_mask = (1u << fixed_bits) - 1u;
        const uint32_t fixed_val = (static_cast<uint32_t>(pin_state) >> shift_from_end) & fixed_mask;
        const int n_free = 1 << free_bits;
        for (int hi = 0; hi < n_free; ++hi) {
          const uint32_t emit = (static_cast<uint32_t>(hi) << fixed_bits) | fixed_val;
          const uint32_t ns = ((pn.state << step_bits) | emit) & state_mask;
          float v0 = 0.0f, v1 = 0.0f;
          exlr8::codebook_eval_pair(ns, cb, v0, v1);
          const float d0 = v0 - t0;
          const float d1 = v1 - t1;
          cands.push_back({ns, pn.cost + d0 * d0 + d1 * d1, pi});
        }
      } else {
        for (int emit = 0; emit < n_emit; ++emit) {
          const uint32_t ns = ((pn.state << step_bits) | static_cast<uint32_t>(emit)) & state_mask;
          float v0 = 0.0f, v1 = 0.0f;
          exlr8::codebook_eval_pair(ns, cb, v0, v1);
          const float d0 = v0 - t0;
          const float d1 = v1 - t1;
          cands.push_back({ns, pn.cost + d0 * d0 + d1 * d1, pi});
        }
      }
    }

    // Deduplicate by state (keeping min cost) and keep top beam_width.
    std::sort(cands.begin(), cands.end(), [](const Node &a, const Node &b) {
      if (a.state != b.state) return a.state < b.state;
      return a.cost < b.cost;
    });
    size_t write_idx = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
      if (write_idx == 0 || cands[i].state != cands[write_idx - 1].state) {
        cands[write_idx++] = cands[i];
      }
    }
    cands.resize(write_idx);

    if (static_cast<int>(cands.size()) > beam_width) {
      std::nth_element(cands.begin(), cands.begin() + beam_width, cands.end(),
                       [](const Node &a, const Node &b) { return a.cost < b.cost; });
      cands.resize(static_cast<size_t>(beam_width));
    }
    layers[static_cast<size_t>(t + 1)] = cands;
  }

  const auto &last = layers[128];
  if (last.empty()) {
    out_states.assign(128, 0u);
    out_cost = INF_COST;
    return;
  }
  int best_i = 0;
  for (int i = 1; i < static_cast<int>(last.size()); ++i) {
    if (last[static_cast<size_t>(i)].cost < last[static_cast<size_t>(best_i)].cost) best_i = i;
  }
  out_cost = last[static_cast<size_t>(best_i)].cost;
  if (pin_state < 0) {
    out_states.assign(1, last[static_cast<size_t>(best_i)].state);
    return;
  }
  out_states.assign(128, 0u);
  int idx = best_i;
  for (int t = 127; t >= 0; --t) {
    const int step = (start_step + t) & 127;
    const Node &nd = layers[static_cast<size_t>(t + 1)][static_cast<size_t>(idx)];
    out_states[static_cast<size_t>(step)] = nd.state;
    idx = nd.prev_idx;
  }
}

void encode_tile_pair20(const float *stream_target, int k2, int cb, const int32_t *refine_steps, int n_refine,
                        int beam_width, int16_t *out_codes, float *out_decoded, float *out_mse) {
  std::vector<uint32_t> pin_vec;
  float dummy_cost = 0.0f;
  if (beam_width > 0) {
    run_pair20_beam_pass(stream_target, k2, cb, 0, -1, beam_width, pin_vec, dummy_cost);
  } else {
    run_pair20_full_pass(stream_target, k2, cb, 0, -1, pin_vec, dummy_cost);
  }
  const int pin_state = static_cast<int>(pin_vec[0]);

  std::vector<uint32_t> best_states;
  float best_cost = INF_COST;
  if (beam_width > 0) {
    run_pair20_beam_pass(stream_target, k2, cb, 0, pin_state, beam_width, best_states, best_cost);
  } else {
    run_pair20_full_pass(stream_target, k2, cb, 0, pin_state, best_states, best_cost);
  }

  if (refine_steps && n_refine > 0) {
    std::vector<uint32_t> cand_states;
    for (int ri = 0; ri < n_refine; ++ri) {
      const int r = refine_steps[ri];
      if (r <= 0 || r >= 128) continue;
      const int cut_pin = static_cast<int>(best_states[static_cast<size_t>((r + 127) & 127)]);
      float cand_cost = INF_COST;
      if (beam_width > 0) {
        run_pair20_beam_pass(stream_target, k2, cb, r, cut_pin, beam_width, cand_states, cand_cost);
      } else {
        run_pair20_full_pass(stream_target, k2, cb, r, cut_pin, cand_states, cand_cost);
      }
      if (cand_cost < best_cost) {
        best_cost = cand_cost;
        best_states.swap(cand_states);
      }
    }
  }

  pack_stream_bits(best_states, 128, k2, k2, out_codes);
  if (out_decoded || out_mse) {
    double sq_err = 0.0;
    for (int p = 0; p < 128; ++p) {
      float v0 = 0.0f, v1 = 0.0f;
      exlr8::codebook_eval_pair(best_states[static_cast<size_t>(p)], cb, v0, v1);
      const double d0 = static_cast<double>(v0) - static_cast<double>(stream_target[2 * p]);
      const double d1 = static_cast<double>(v1) - static_cast<double>(stream_target[2 * p + 1]);
      sq_err += d0 * d0 + d1 * d1;
      if (out_decoded) {
        out_decoded[exlr8::tile_perm_index(2 * p)] = v0;
        out_decoded[exlr8::tile_perm_index(2 * p + 1)] = v1;
      }
    }
    if (out_mse) *out_mse = static_cast<float>(sq_err);
  }
}

bool cholesky_lower_f32(std::vector<float> &a, int dim) {
  for (int j = 0; j < dim; ++j) {
    double sum = static_cast<double>(a[static_cast<size_t>(j) * dim + j]);
    for (int k = 0; k < j; ++k) {
      const double v = static_cast<double>(a[static_cast<size_t>(j) * dim + k]);
      sum -= v * v;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return false;
    const float diag = static_cast<float>(std::sqrt(sum));
    a[static_cast<size_t>(j) * dim + j] = diag;
    const double inv_diag = 1.0 / static_cast<double>(diag);
    for (int i = j + 1; i < dim; ++i) {
      double s = static_cast<double>(a[static_cast<size_t>(i) * dim + j]);
      for (int k = 0; k < j; ++k) {
        s -= static_cast<double>(a[static_cast<size_t>(i) * dim + k]) *
             static_cast<double>(a[static_cast<size_t>(j) * dim + k]);
      }
      a[static_cast<size_t>(i) * dim + j] = static_cast<float>(s * inv_diag);
    }
    for (int i = 0; i < j; ++i) {
      a[static_cast<size_t>(i) * dim + j] = 0.0f;
    }
  }
  return true;
}

}  // namespace

extern "C" {

int32_t exlr8_enc_backend_info(exlr8_backend_info_t *out_info) {
  try {
    if (!out_info) return -1;
    std::memset(out_info, 0, sizeof(*out_info));
    std::snprintf(out_info->backend, sizeof(out_info->backend), "%s", "cpu");
    std::snprintf(out_info->device, sizeof(out_info->device), "%s", "CPU reference");
    std::snprintf(out_info->arch, sizeof(out_info->arch), "%s", "host");
    out_info->warp_size = 0;
    out_info->compute_units = 1;
    return 0;
  } catch (const std::bad_alloc &) {
    return RC_BAD_ALLOC;
  } catch (...) {
    return RC_UNKNOWN_EXC;
  }
}

int32_t exlr8_enc_decode_tiles(const uint8_t *codes, int32_t n_tiles, int32_t k2, int32_t codebook,
                               float *out_tiles) {
  try {
    if (!codes || !out_tiles || n_tiles < 0 || !exlr8::width_valid(k2, codebook)) return -1;
    if (n_tiles == 0) return 0;
    const bool pair = exlr8::codebook_is_pair(codebook);
    const int nw = 4 * k2;
    const int total = 32 * nw;
    const int width = pair ? 20 : 16;
    const int step = pair ? k2 : (k2 / 2);
    const int ns = pair ? 4 : 8;

    std::vector<uint32_t> tile_words(static_cast<size_t>(nw));
    for (int tile = 0; tile < n_tiles; ++tile) {
      std::memcpy(tile_words.data(), codes + static_cast<size_t>(tile) * static_cast<size_t>(16 * k2),
                  static_cast<size_t>(nw) * sizeof(uint32_t));
      float *dst = out_tiles + static_cast<size_t>(tile) * 256u;
      for (int lane = 0; lane < 32; ++lane) {
        int first = (step * (ns * lane + 1) - width) % total;
        if (first < 0) first += total;
        const int a = first >> 5;
        const int b0 = first & 31;
        const uint32_t w0 = tile_words[static_cast<size_t>(a)];
        const uint32_t w1 = tile_words[static_cast<size_t>((a + 1) % nw)];
        const uint32_t w2 = tile_words[static_cast<size_t>((a + 2) % nw)];
        float v[8];
        for (int q = 0; q < ns; ++q) {
          const int o = b0 + step * q;
          const uint32_t hi = o < 32 ? w0 : (o < 64 ? w1 : w2);
          const uint32_t lo = o < 32 ? w1 : (o < 64 ? w2 : 0u);
          const uint32_t state = exlr8::funnelshift_l_u32(lo, hi, o & 31) >> (32 - width);
          if (!pair) {
            v[q] = exlr8::codebook_eval_single(state, codebook);
          } else {
            exlr8::codebook_eval_pair(state, codebook, v[2 * q], v[2 * q + 1]);
          }
        }
        for (int i = 0; i < 8; ++i) {
          dst[exlr8::tile_perm_index(8 * lane + i)] = v[i];
        }
      }
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return RC_BAD_ALLOC;
  } catch (...) {
    return RC_UNKNOWN_EXC;
  }
}

int32_t exlr8_enc_hadamard_128(const float *x, int64_t rows, int64_t cols, const float *pre, const float *post,
                               float *out) {
  try {
    if (!x || !out || rows < 0 || cols <= 0 || (cols % 128) != 0) return -1;
    if (rows == 0) return 0;
    float buf[128];
    for (int64_t r = 0; r < rows; ++r) {
      const float *xrow = x + r * cols;
      float *orow = out + r * cols;
      for (int64_t c0 = 0; c0 < cols; c0 += 128) {
        for (int i = 0; i < 128; ++i) {
          buf[i] = xrow[c0 + i] * (pre ? pre[c0 + i] : 1.0f);
        }
        for (int h = 1; h < 128; h <<= 1) {
          for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
              const float u = buf[i + j];
              const float v = buf[i + j + h];
              buf[i + j] = u + v;
              buf[i + j + h] = u - v;
            }
          }
        }
        for (int i = 0; i < 128; ++i) {
          orow[c0 + i] = buf[i] * exlr8::HAD128_SCALE * (post ? post[c0 + i] : 1.0f);
        }
      }
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return RC_BAD_ALLOC;
  } catch (...) {
    return RC_UNKNOWN_EXC;
  }
}

int32_t exlr8_enc_encode_tiles(const float *target_tiles, int32_t n_tiles, int32_t k2, int32_t codebook,
                               const int32_t *refine_steps, int32_t n_refine, int32_t beam_width,
                               int16_t *out_codes, float *out_decoded, float *out_mse) {
  try {
    if (!target_tiles || !out_codes || n_tiles < 0 || n_refine < 0 || (n_refine > 0 && !refine_steps) ||
        !exlr8::width_valid(k2, codebook)) {
      return -1;
    }
    if (n_tiles == 0) return 0;
    const bool pair = exlr8::codebook_is_pair(codebook);
    Single16Scratch scratch;
    if (!pair) scratch.prepare(codebook);
    float stream_target[256];
    for (int tile = 0; tile < n_tiles; ++tile) {
      const float *in_tile = target_tiles + static_cast<size_t>(tile) * 256u;
      for (int j = 0; j < 256; ++j) {
        stream_target[j] = in_tile[exlr8::tile_perm_index(j)];
      }
      int16_t *dst_codes = out_codes + static_cast<size_t>(tile) * static_cast<size_t>(8 * k2);
      float *dst_dec = out_decoded ? (out_decoded + static_cast<size_t>(tile) * 256u) : nullptr;
      float *dst_mse = out_mse ? (out_mse + tile) : nullptr;
      if (!pair) {
        encode_tile_single16(stream_target, k2, beam_width, scratch, dst_codes, dst_dec, dst_mse);
      } else {
        encode_tile_pair20(stream_target, k2, codebook, refine_steps, n_refine, beam_width, dst_codes, dst_dec,
                           dst_mse);
      }
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return RC_BAD_ALLOC;
  } catch (...) {
    return RC_UNKNOWN_EXC;
  }
}

int32_t exlr8_enc_cholesky_ldlq_factor(const float *h_in, int32_t dim, float sigma_init, float *out_l_tilde,
                                       float *out_sigma_used) {
  try {
    if (!h_in || !out_l_tilde || dim <= 0 || (dim % 16) != 0) return -1;
    const size_t dim_sz = static_cast<size_t>(dim);
    double diag_sum = 0.0;
    for (size_t i = 0; i < dim_sz; ++i) {
      const float dval = h_in[i * dim_sz + i];
      if (!std::isfinite(dval)) return -2004;
      diag_sum += static_cast<double>(dval);
    }
    const float diag_mean = static_cast<float>(diag_sum / static_cast<double>(dim));
    if (!(diag_mean > 0.0f) || !std::isfinite(diag_mean)) {
      return -2004;
    }

    std::vector<float> l_mat(dim_sz * dim_sz);
    float sigma = (sigma_init >= 0.0f) ? sigma_init : 0.025f;
    bool ok = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
      std::memcpy(l_mat.data(), h_in, l_mat.size() * sizeof(float));
      const float damp = sigma * diag_mean;
      for (size_t i = 0; i < dim_sz; ++i) l_mat[i * dim_sz + i] += damp;
      if (cholesky_lower_f32(l_mat, dim)) {
        ok = true;
        break;
      }
      sigma = (sigma <= 0.0f) ? 1e-4f : sigma * 2.0f;
    }
    if (!ok) return -2003;

    // Solve X * L_kk = L_below for each 16x16 lower-triangular diagonal block L_kk.
    const int n_blocks = dim / 16;
    for (int k = 0; k < n_blocks; ++k) {
      const size_t col0 = static_cast<size_t>(k) * 16u;
      for (size_t row = col0 + 16u; row < dim_sz; ++row) {
        float *x = l_mat.data() + row * dim_sz + col0;
        for (int c = 15; c >= 0; --c) {
          double s = static_cast<double>(x[c]);
          for (int j = c + 1; j < 16; ++j) {
            s -= static_cast<double>(x[j]) *
                 static_cast<double>(l_mat[(col0 + static_cast<size_t>(j)) * dim_sz + (col0 + static_cast<size_t>(c))]);
          }
          x[c] = static_cast<float>(
              s / static_cast<double>(l_mat[(col0 + static_cast<size_t>(c)) * dim_sz + (col0 + static_cast<size_t>(c))]));
        }
      }
      for (size_t r = 0; r < 16u; ++r) {
        for (size_t c = 0; c < 16u; ++c) {
          l_mat[(col0 + r) * dim_sz + (col0 + c)] = (r == c) ? 1.0f : 0.0f;
        }
      }
    }
    std::memcpy(out_l_tilde, l_mat.data(), l_mat.size() * sizeof(float));
    if (out_sigma_used) *out_sigma_used = sigma;
    return 0;
  } catch (const std::bad_alloc &) {
    return RC_BAD_ALLOC;
  } catch (...) {
    return RC_UNKNOWN_EXC;
  }
}

int32_t exlr8_enc_ldlq_quantize(const float *t_orig, const float *l_tilde, int32_t k_in, int32_t n_out,
                                int32_t k2, int32_t codebook, const int32_t *refine_steps, int32_t n_refine,
                                int32_t beam_width, int16_t *out_codes, float *out_t_hat) {
  try {
    if (!t_orig || !out_codes || !out_t_hat || k_in <= 0 || n_out <= 0 || (k_in % 16) != 0 || (n_out % 16) != 0 ||
        n_refine < 0 || (n_refine > 0 && !refine_steps) || !exlr8::width_valid(k2, codebook)) {
      return -1;
    }

    const int n_row_blocks = k_in / 16;
    const int n_col_blocks = n_out / 16;
    const size_t k_in_sz = static_cast<size_t>(k_in);
    const size_t n_out_sz = static_cast<size_t>(n_out);
    const size_t words_per_tile = static_cast<size_t>(8 * k2);
    std::vector<float> t_eff(t_orig, t_orig + k_in_sz * n_out_sz);
    std::vector<float> block_tiles(static_cast<size_t>(n_col_blocks) * 256u);
    std::vector<float> decoded_tiles(static_cast<size_t>(n_col_blocks) * 256u);
    std::vector<float> delta_block(16u * n_out_sz);

    for (int blk = n_row_blocks - 1; blk >= 0; --blk) {
      const size_t row0 = static_cast<size_t>(blk) * 16u;
      for (int cblk = 0; cblk < n_col_blocks; ++cblk) {
        const size_t col0 = static_cast<size_t>(cblk) * 16u;
        float *dst = block_tiles.data() + static_cast<size_t>(cblk) * 256u;
        for (size_t r = 0; r < 16u; ++r) {
          std::memcpy(dst + r * 16u, t_eff.data() + (row0 + r) * n_out_sz + col0, 16u * sizeof(float));
        }
      }

      int16_t *dst_codes = out_codes + static_cast<size_t>(blk) * static_cast<size_t>(n_col_blocks) * words_per_tile;
      int32_t rc = exlr8_enc_encode_tiles(block_tiles.data(), n_col_blocks, k2, codebook, refine_steps, n_refine,
                                          beam_width, dst_codes, decoded_tiles.data(), nullptr);
      if (rc != 0) return rc;

      for (int cblk = 0; cblk < n_col_blocks; ++cblk) {
        const size_t col0 = static_cast<size_t>(cblk) * 16u;
        const float *src = decoded_tiles.data() + static_cast<size_t>(cblk) * 256u;
        for (size_t r = 0; r < 16u; ++r) {
          float *hat_row = out_t_hat + (row0 + r) * n_out_sz + col0;
          const float *orig_row = t_orig + (row0 + r) * n_out_sz + col0;
          float *delta_row = delta_block.data() + r * n_out_sz + col0;
          for (size_t c = 0; c < 16u; ++c) {
            hat_row[c] = src[r * 16u + c];
            delta_row[c] = orig_row[c] - hat_row[c];
          }
        }
      }

      if (l_tilde != nullptr && row0 > 0u) {
        for (size_t r = 0; r < row0; ++r) {
          float *eff_row = t_eff.data() + r * n_out_sz;
          for (size_t s = 0; s < 16u; ++s) {
            const float coeff = l_tilde[(row0 + s) * k_in_sz + r];
            if (coeff == 0.0f) continue;
            const float *delta_row = delta_block.data() + s * n_out_sz;
            for (size_t c = 0; c < n_out_sz; ++c) {
              eff_row[c] += coeff * delta_row[c];
            }
          }
        }
      }
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return RC_BAD_ALLOC;
  } catch (...) {
    return RC_UNKNOWN_EXC;
  }
}

}  // extern "C"
