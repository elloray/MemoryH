// Little-endian (rows, width) frames. (0, width) sets a ranker prefix and
// (0, 0) returns the pending group. Data frames carry lengths followed by valid IDs.
#include <torch/script.h>
#include <ATen/Context.h>
#include <cstdint>
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr std::array<uint32_t, 21> widths{32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640, 704, 768, 896, 1024, 1280, 1536, 2048};
constexpr std::array<uint32_t, 6> row_counts{1, 2, 4, 8, 16, 32};
constexpr uint32_t token_budget = 4096;

template <size_t N>
uint32_t bucket(uint32_t value, const std::array<uint32_t,N>& choices) {
  auto it = std::lower_bound(choices.begin(), choices.end(), value);
  if (it == choices.end()) throw std::runtime_error("unsupported embedding shape");
  return *it;
}

void read_exact(void* data, size_t bytes) {
  if (!std::cin.read(static_cast<char*>(data), bytes))
    throw std::runtime_error("incomplete Yuanbao frame");
}
}

int main(int argc, char** argv) {
  try {
    if (argc != 2 || !at::hasMPS()) throw std::runtime_error("expected a model and Metal GPU");
    c10::InferenceMode inference;
    const torch::Device gpu(torch::kMPS);
    auto model = torch::jit::load(argv[1]);
    model.to(gpu);
    model.eval();
    const bool embedding = model.find_method("forward").has_value() && !model.find_method("score_suffix").has_value();
    for (const auto& p : model.parameters()) {
      if (!p.is_mps()) throw std::runtime_error("model parameter outside MPS");
    }
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    if (embedding) {
      auto opts = torch::TensorOptions().device(gpu).dtype(torch::kLong);
      for (auto width : widths) {
        for (auto rows : row_counts) {
          if (rows * width > token_budget) continue;
          auto ids = torch::zeros({rows,width},opts);
          auto lengths = torch::full({rows},width,opts);
          model.forward({ids,lengths}).toTensor().cpu();
        }
      }
    }
    std::cout.write(embedding ? "EMB2" : "MPS3", 4).flush();
    torch::jit::IValue prefix;
    uint32_t prefix_width = 0;
    std::vector<torch::Tensor> pending;
    std::vector<torch::Tensor> host_inputs;
    // Fixed staging avoids a size-dependent cat graph for each embedding window.
    auto window = embedding ? torch::empty({512, 1024},
        torch::TensorOptions().device(gpu).dtype(torch::kFloat32)) : torch::Tensor{};
    uint32_t used = 0;
    while (std::cin.peek() != std::char_traits<char>::eof()) {
      uint32_t header[2];
      read_exact(header, sizeof(header));
      const auto rows = header[0], width = header[1];
      if (!rows && !width) {
        if (embedding ? used == 0 : pending.empty()) throw std::runtime_error("empty response group");
        auto result = (embedding ? window.narrow(0, 0, used) : torch::cat(pending)).cpu().contiguous();
        std::cout.write(reinterpret_cast<const char*>(result.const_data_ptr<float>()),
                        result.numel() * sizeof(float)).flush();
        if (!std::cout) return 1;
        pending.clear();
        host_inputs.clear();
        used = 0;
        continue;
      }
      if (rows > 32 || !width || width > (embedding ? 2048u : 512u)) throw std::runtime_error("invalid batch shape");
      if (!rows && !embedding) {
        if (!pending.empty()) throw std::runtime_error("unread prefix scores");
        auto ids = torch::empty({1, width}, torch::kInt32);
        read_exact(ids.data_ptr(), width * 4);
        prefix = model.get_method("prefill")({ids.to(gpu, torch::kLong)});
        prefix_width = width;
        continue;
      }
      if (!rows || (!embedding && (!prefix_width || width + prefix_width > 512))) throw std::runtime_error("invalid prefix");
      const auto padded_rows = embedding ? bucket(rows,row_counts) : rows;
      const auto padded_width = embedding ? bucket(width,widths) : width;
      if (embedding && padded_rows * padded_width > token_budget) throw std::runtime_error("embedding token budget exceeded");
      auto lengths = torch::ones({padded_rows}, torch::kInt32);
      read_exact(lengths.data_ptr(), rows * 4);
      auto ids = torch::zeros({padded_rows, padded_width}, torch::kInt32);
      for (uint32_t row = 0; row < rows; ++row) {
        const auto len = lengths.data_ptr<int32_t>()[row];
        if (len <= 0 || static_cast<uint32_t>(len) > width) throw std::runtime_error("invalid row length");
        read_exact(ids.data_ptr<int32_t>() + row * padded_width, len * 4);
      }
      // Widen on the host so the embedding worker only enqueues a nonblocking copy.
      if (embedding) {
        // MPS consumes shared host storage asynchronously. Keep every source
        // allocation live until the final device-to-host copy has completed.
        ids = ids.to(torch::kLong);
        lengths = lengths.to(torch::kLong);
        host_inputs.push_back(ids);
        host_inputs.push_back(lengths);
      }
      auto input = ids.to(gpu, torch::kLong, /*non_blocking=*/embedding);
      auto sizes = lengths.to(gpu, torch::kLong, /*non_blocking=*/embedding);
      auto logits = embedding ? model.forward({input, sizes}).toTensor()
                              : model.get_method("score_suffix")({input, sizes, prefix}).toTensor();
      const int columns = embedding ? 1024 : 2;
      if (!logits.is_mps() || logits.scalar_type() != torch::kFloat32 ||
          logits.dim() != 2 || logits.size(0) != padded_rows || logits.size(1) != columns)
        throw std::runtime_error("unexpected MPS output shape or dtype");
      if (embedding) {
        if (rows > 512 - used) throw std::runtime_error("embedding response group exceeds 512 rows");
        window.narrow(0, used, rows).copy_(logits.narrow(0, 0, rows));
        used += rows;
      } else {
        pending.push_back(logits);
      }
    }
    return std::cin.eof() ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "Yuanbao MPS: " << e.what() << '\n';
    return 1;
  }
}
