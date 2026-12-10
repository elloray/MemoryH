#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <thread>

#include "scann/scann_ops/cc/scann.h"
#include "scann_core/config_builder.h"

using research_scann::ScannInterface;

namespace {
void error_message(char* out, size_t capacity, const std::string& message) {
  std::snprintf(out, capacity, "%s", message.c_str());
}
}  // namespace

// Fixed ABI: row-major, unit-normalized float32 vectors; callers own the output buffers.
extern "C" __attribute__((visibility("default"))) void* memoryh_scann_build_v2(
    const float* rows, uint32_t count, uint32_t dim, uint32_t limit,
    uint32_t exact_threshold, uint32_t probes, char* error, size_t capacity) noexcept {
  try {
    const int k = std::min(limit, count);
    scann_core::ConfigBuilder builder(k, scann_core::DistanceMeasure::kDotProduct, dim);
    if (count > exact_threshold && count > 1) {
      scann_core::TreeOptions tree;
      tree.num_leaves = std::max(2, static_cast<int>(std::sqrt(count)));
      tree.num_leaves_to_search = probes ? std::min<uint32_t>(probes, tree.num_leaves)
                                        : (tree.num_leaves + 1) / 2;
      tree.min_partition_size = 1;
      tree.random_init = false;
      builder.Tree(tree);
    }
    // Keep exhaustive probes exact. On large approximate partitions, use AH for
    // candidate generation and rerank an oversampled set with the original metric.
    if (count >= 100000 && count > exact_threshold && dim >= 8 &&
        probes < static_cast<uint32_t>(std::sqrt(count))) {
      scann_core::AhOptions ah;
      ah.dimensions_per_block = 2;
      ah.anisotropic_quantization_threshold = 0.2;
      scann_core::ReorderOptions reorder;
      reorder.reordering_num_neighbors = std::min<int64_t>(count, int64_t(k) * 16);
      reorder.quantize = scann_core::Quantization::kBfloat16;
      builder.ScoreAh(ah).Reorder(reorder);
    } else {
      builder.ScoreBruteForce();
    }
    auto config = builder.BuildText(count);
    if (!config.ok()) {
      error_message(error, capacity, config.status().ToString());
      return nullptr;
    }
    auto index = std::make_unique<ScannInterface>();
    auto status = index->Initialize(absl::Span<const float>(rows, size_t(count) * dim),
                                    count, *config, count > exact_threshold ? std::max(1u, std::thread::hardware_concurrency()) : 1);
    if (!status.ok()) {
      error_message(error, capacity, status.ToString());
      return nullptr;
    }
    return index.release();
  } catch (const std::exception& ex) {
    error_message(error, capacity, ex.what());
    return nullptr;
  } catch (...) {
    error_message(error, capacity, "ScaNN build failed");
    return nullptr;
  }
}

extern "C" __attribute__((visibility("default"))) int memoryh_scann_search_v2(
    const void* handle, const float* query, uint32_t dim, int k,
    uint32_t* ids, float* scores, char* error, size_t capacity) noexcept {
  try {
    const auto* index = static_cast<const ScannInterface*>(handle);
    research_scann::DatapointPtr<float> point(nullptr, query, dim, dim);
    research_scann::NNResultsVector hits;
    auto status = index->Search(point, &hits, k, -1, -1);
    if (!status.ok() || hits.size() > static_cast<size_t>(k)) {
      error_message(error, capacity, status.ok() ? "invalid ScaNN result size" : status.ToString());
      return -1;
    }
    if (scores) {
      index->ReshapeNNResult(hits, ids, scores);
    } else {
      for (size_t i = 0; i < hits.size(); ++i) ids[i] = hits[i].first;
    }
    return static_cast<int>(hits.size());
  } catch (const std::exception& ex) {
    error_message(error, capacity, ex.what());
    return -1;
  } catch (...) {
    error_message(error, capacity, "ScaNN search failed");
    return -1;
  }
}

// Retain the ID-only ABI for already-built clients.
extern "C" __attribute__((visibility("default"))) int memoryh_scann_search_v1(
    const void* handle, const float* query, uint32_t dim, int k,
    uint32_t* ids, char* error, size_t capacity) noexcept {
  return memoryh_scann_search_v2(handle, query, dim, k, ids, nullptr, error, capacity);
}

extern "C" __attribute__((visibility("default"))) void memoryh_scann_drop_v1(void* handle) noexcept {
  delete static_cast<ScannInterface*>(handle);
}

extern "C" __attribute__((visibility("default"))) int memoryh_scann_save_v1(
    void* handle, const char* dir, char* error, size_t capacity) noexcept {
  try {
    auto status = static_cast<ScannInterface*>(handle)->SerializeToDirectory(dir, true);
    if (status.ok()) return 0;
    error_message(error, capacity, status.ToString());
  } catch (const std::exception& ex) {
    error_message(error, capacity, ex.what());
  } catch (...) {
    error_message(error, capacity, "ScaNN serialization failed");
  }
  return -1;
}

extern "C" __attribute__((visibility("default"))) void* memoryh_scann_load_v1(
    const char* dir, char* error, size_t capacity) noexcept {
  try {
    auto artifacts = ScannInterface::LoadArtifacts(dir);
    if (!artifacts.ok()) {
      error_message(error, capacity, artifacts.status().ToString());
      return nullptr;
    }
    auto index = std::make_unique<ScannInterface>();
    auto status = index->Initialize(std::move(*artifacts));
    if (status.ok()) return index.release();
    error_message(error, capacity, status.ToString());
  } catch (const std::exception& ex) {
    error_message(error, capacity, ex.what());
  } catch (...) {
    error_message(error, capacity, "ScaNN restore failed");
  }
  return nullptr;
}
