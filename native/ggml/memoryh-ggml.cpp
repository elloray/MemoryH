// Ragged Qwen3 embedding and shared-prefix Yuanbao scoring on ggml-metal.
// stdin carries the same valid-token frames as EMB2/MPS3. A zero frame drains
// the results. A ranker can switch prefixes within a response group.
#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <array>
#include <mutex>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int setting(const char *name, int fallback, int minimum, int maximum) {
    auto value = std::getenv(name);
    if (!value) return fallback;
    size_t end = 0;
    int n = std::stoi(value, &end);
    if (value[end] || n < minimum || n > maximum) throw std::runtime_error(std::string("invalid ") + name);
    return n;
}

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
template<class T> void read(T *dst, size_t count) {
    require(bool(std::cin.read(reinterpret_cast<char *>(dst), sizeof(T) * count)), "incomplete request");
}

class Inference {
    using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
    using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;
    Model model{nullptr, llama_model_free};
    Context ctx{nullptr, llama_free};
    Batch batch{nullptr, llama_batch_ext_free};
    bool embedding;
    int max_rows, token_budget;
    int prefix = 0;
    int shared_rows = 1;
    std::vector<llama_token> cached;
    bool quantized = false;
    std::array<std::array<float, 1024>, 2> decision_head{};

    void read_head(const char *path) {
        using File = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
        File file(gguf_init_from_file(path, {true, nullptr}), gguf_free);
        require(bool(file), "invalid GGUF metadata");
        auto token_table = gguf_find_tensor(file.get(), "token_embd.weight");
        require(token_table >= 0, "missing vocabulary embeddings");
        // Report the model quantization, independent of any individual tensor override.
        char type[16]{};
        require(llama_model_meta_val_str(model.get(), "general.file_type", type, sizeof(type)) > 0,
                "missing GGUF file type");
        int format = std::stoi(type);
        quantized = format == LLAMA_FTYPE_MOSTLY_Q8_0;
        require(quantized || format == LLAMA_FTYPE_MOSTLY_F16, "expected Q8_0 or F16 model");
        if (embedding) return;
        auto table = gguf_find_tensor(file.get(), "output.weight");
        if (table < 0) table = token_table;  // Qwen's tied input/output weights
        auto dtype = gguf_get_tensor_type(file.get(), table);
        size_t stride = ggml_row_size(dtype, 1024);
        auto vocab = llama_model_get_vocab(model.get());
        require(gguf_get_tensor_size(file.get(), table) == stride * llama_vocab_n_tokens(vocab),
                "invalid output projection shape");
        std::ifstream input(path, std::ios::binary);
        const char *words[] = {"no", "yes"};
        for (int i = 0; i < 2; ++i) {
            llama_token id;
            require(llama_tokenize(vocab, words[i], i + 2, &id, 1, false, false) == 1,
                    "invalid decision vocabulary");
            input.seekg(gguf_get_data_offset(file.get()) + gguf_get_tensor_offset(file.get(), table) + stride * id);
            std::vector<uint8_t> packed(stride);
            require(bool(input.read(reinterpret_cast<char *>(packed.data()), stride)), "missing decision weights");
            auto convert = ggml_get_type_traits(dtype)->to_float;
            if (dtype == GGML_TYPE_F32) std::memcpy(decision_head[i].data(), packed.data(), stride);
            else {
                require(convert, "unsupported decision weight type");
                convert(packed.data(), decision_head[i].data(), 1024);
            }
        }
    }
    std::vector<float> pending;

    int append(int sequence, int position, llama_token token, bool output) {
        int idx = llama_batch_ext_add_token(batch.get(), sequence, token);
        require(idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &position)
                && llama_batch_ext_set_output_logits(batch.get(), idx, output), "invalid batch entry");
        return idx;
    }

    void decode() {
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "ggml decode failed");
    }

public:
    bool is_embedding() const {return embedding;}
    bool q8() const { return quantized; }

    void set_prefix(const llama_token *tokens, size_t width) {
        require(!embedding && width && width < 512, "invalid rank prefix");
        auto mem = llama_get_memory(ctx.get());
        size_t keep = 0;
        while (keep < width && keep < cached.size() && tokens[keep] == cached[keep]) ++keep;
        if (keep == width && width == cached.size()) return;
        require(llama_memory_seq_rm(mem, -1, keep, -1), "could not reset query prefix");
        // Drop sequence aliases before extending sequence zero with the new query.
        for (int seq = 1; seq < shared_rows; ++seq)
            require(llama_memory_seq_rm(mem, seq, 0, -1), "could not release prefix alias");
        shared_rows = 1;
        if (keep < width) {
            llama_batch_ext_clear(batch.get());
            for (size_t i = keep; i < width; ++i) append(0, i, tokens[i], false);
            decode();
        }
        cached.assign(tokens, tokens + width);
        prefix = width;
    }

    void score(const llama_token *const *rows, const uint32_t *lengths, size_t first, size_t end) {
        auto mem = llama_get_memory(ctx.get());
        if (embedding) llama_memory_clear(mem, false);
        else {
            require(llama_memory_seq_rm(mem, -1, prefix, -1), "could not reset suffixes");
            for (; shared_rows < static_cast<int>(end - first); ++shared_rows)
                llama_memory_seq_cp(mem, 0, shared_rows, 0, prefix);
        }
        llama_batch_ext_clear(batch.get());
        std::vector<int> ends;
        for (size_t r = first; r < end; ++r) {
            const auto *row = rows[r];
            for (size_t i = 0; i < lengths[r]; ++i) {
                bool last = i + 1 == lengths[r];
                int idx = append(r - first, prefix + i, row[i], last);
                if (last) ends.push_back(idx);
            }
        }
        decode();
        for (size_t r = 0; r < ends.size(); ++r) {
            const float *v = llama_get_embeddings_ith(ctx.get(), ends[r]);
            require(v, "missing final hidden state");
            if (embedding) {
                double norm = 0;
                for (int i = 0; i < 1024; ++i) norm += double(v[i]) * v[i];
                require(norm > 0 && std::isfinite(norm), "invalid embedding norm");
                float scale = 1.0 / std::sqrt(norm);
                for (int i = 0; i < 1024; ++i) pending.push_back(v[i] * scale);
            } else {
                for (const auto &weights : decision_head) {
                    pending.push_back(std::inner_product(weights.begin(), weights.end(), v, 0.0f));
                }
            }
        }
    }

public:
    Inference(const char *path, bool is_embedding) : embedding(is_embedding) {
        static std::once_flag initialized;
        std::call_once(initialized, [] {
            auto log = [](ggml_log_level level, const char *message, void *) {
                if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) std::fputs(message, stderr);
            };
            llama_log_set(log, nullptr);
            ggml_log_set(log, nullptr);
            llama_backend_init();
            ggml_backend_load_all();
        });
        auto backend = ggml_backend_reg_by_name("CUDA");
        bool cuda = backend && ggml_backend_reg_dev_count(backend);
        if (!cuda) backend = ggml_backend_reg_by_name("MTL");
        require(backend && ggml_backend_reg_dev_count(backend), "no CUDA or Metal device available");
        max_rows = setting("MEMORYH_GGML_MAX_ROWS", cuda ? 128 : 32, 1, 256);
        token_budget = setting("MEMORYH_GGML_TOKEN_BUDGET", cuda ? 8192 : 4096, 2048, 65536);
        ggml_backend_dev_t devices[] = {ggml_backend_reg_dev_get(backend, 0), nullptr};
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = 100;
        model.reset(llama_model_load_from_file(path, mp));
        require(model && llama_model_n_embd(model.get()) == 1024, "expected Qwen3-0.6B GGUF");
        auto cp = llama_context_default_params();
        cp.n_ctx = token_budget + (embedding ? 0 : 512);
        cp.n_batch = token_budget;
        cp.n_ubatch = setting("MEMORYH_GGML_UBATCH", cuda ? 2048 : (embedding ? 1024 : 512), 32, token_budget);
        if (embedding) cp.n_ubatch = setting("MEMORYH_EMBED_UBATCH", cp.n_ubatch, 32, token_budget);
        cp.n_seq_max = max_rows;
        cp.kv_unified = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        ctx.reset(llama_init_from_model(model.get(), cp));
        require(bool(ctx), "could not create GPU context");
        batch.reset(llama_batch_ext_init(ctx.get()));
        require(bool(batch), "could not create batch");
        read_head(path);
    }

    void evaluate(const llama_token *const *rows, const uint32_t *lengths, uint32_t count) {
        require(rows && lengths && count, "invalid rows");
        size_t first = 0;
        unsigned used = 0;
        for (uint32_t r = 0; r < count; ++r) {
            auto n = lengths[r];
            require(rows[r] && n && n <= (embedding ? 2048u : 512u - prefix) &&
                    (embedding || prefix), "invalid row length or prefix");
            if (used + n > token_budget || r - first >= static_cast<size_t>(max_rows)) {
                score(rows, lengths, first, r);
                first = r;
                used = 0;
            }
            used += n;
        }
        score(rows, lengths, first, count);
    }

    void drain(float *out, size_t count) {
        require(count == pending.size(), "incorrect output buffer size");
        std::copy(pending.begin(), pending.end(), out);
        pending.clear();
    }

    void run() {
        std::cout.write(embedding ? (quantized ? "GGEQ" : "GGE1") : "GGR1", 4).flush();
        while (std::cin.peek() != std::char_traits<char>::eof()) {
            uint32_t shape[2];
            read(shape, 2);
            auto rows = shape[0], width = shape[1];
            if (!rows && !width) {
                require(!pending.empty(), "empty response group");
                std::cout.write(reinterpret_cast<const char*>(pending.data()), pending.size() * sizeof(float)).flush();
                require(bool(std::cout), "response write failed");
                pending.clear();
                continue;
            }
            require(width && width <= (embedding ? 2048 : 512) && rows <= max_rows, "invalid frame shape");
            if (!rows) {
                require(!embedding, "unexpected embedding prefix");
                std::vector<llama_token> ids(width);
                read(ids.data(), width);
                set_prefix(ids.data(), width);
                continue;
            }
            require(embedding || (prefix && prefix + width <= 512), "invalid decision context");
            std::vector<uint32_t> lengths(rows);
            read(lengths.data(), rows);
            std::vector<std::vector<llama_token>> tokens(rows);
            std::vector<const llama_token*> pointers;
            for (size_t r = 0; r < rows; ++r) {
                require(lengths[r] && lengths[r] <= width, "invalid sequence length");
                tokens[r].resize(lengths[r]);
                read(tokens[r].data(), lengths[r]);
                pointers.push_back(tokens[r].data());
            }
            evaluate(pointers.data(), lengths.data(), rows);
        }
    }
};
}

namespace {
template<class F> int checked(char *error, size_t size, F fn) noexcept {
    try { fn(); return 0; }
    catch (const std::exception &e) { if (error && size) std::snprintf(error, size, "%s", e.what()); }
    catch (...) { if (error && size) std::snprintf(error, size, "unknown ggml failure"); }
    return -1;
}
}
extern "C" {
int memoryh_ggml_open_v1(const char *path, bool embed, void **handle, bool *q8, char *error, size_t size) noexcept {
    return checked(error, size, [&] {
        require(path && handle && q8, "invalid model handle");
        *handle = nullptr;
        auto model = std::make_unique<Inference>(path, embed);
        *q8 = model->q8();
        *handle = model.release();
    });
}
int memoryh_ggml_prefix_v1(void *handle, const llama_token *ids, size_t count, char *error, size_t size) noexcept {
    return checked(error, size, [&] { static_cast<Inference*>(handle)->set_prefix(ids, count); });
}
int memoryh_ggml_batch_v1(void *handle, const llama_token *const *rows, const uint32_t *lengths, uint32_t count,
                          float *out, size_t capacity, char *error, size_t size) noexcept {
    return checked(error, size, [&] {
        auto *model = static_cast<Inference*>(handle);
        model->evaluate(rows, lengths, count);
        model->drain(out, capacity);
    });
}
void memoryh_ggml_close_v1(void *handle) noexcept { delete static_cast<Inference*>(handle); }
// Borrowed token buffers remain owned by the caller for the duration of the call.
struct memoryh_group {
    const llama_token *prefix;
    size_t prefix_len;
    const llama_token *const *rows;
    const uint32_t *lengths;
    uint32_t count;
};
int memoryh_ggml_open(const char *path, bool embed, void **handle, bool *q8, char *error, size_t size) noexcept {
    return memoryh_ggml_open_v1(path, embed, handle, q8, error, size);
}
int memoryh_ggml_embed(void *handle, const llama_token *const *rows, const uint32_t *lengths, uint32_t count,
                      float *out, size_t capacity, char *error, size_t size) noexcept {
    return checked(error, size, [&] {
        auto *model = static_cast<Inference*>(handle);
        require(model && model->is_embedding() && out && capacity == size_t(count) * 1024, "invalid embed call");
        model->evaluate(rows, lengths, count);
        model->drain(out, capacity);
    });
}
int memoryh_ggml_score_grouped(void *handle, const memoryh_group *groups, size_t n,
                               float *out, size_t capacity, char *error, size_t size) noexcept {
    return checked(error, size, [&] {
        auto *model = static_cast<Inference*>(handle);
        require(model && !model->is_embedding() && out && groups, "invalid grouped score call");
        for (size_t i = 0; i < n; ++i) {
            const auto &g = groups[i];
            size_t values = size_t(g.count) * 2;
            require(g.prefix && values <= capacity, "invalid grouped score buffers");
            model->set_prefix(g.prefix, g.prefix_len);
            model->evaluate(g.rows, g.lengths, g.count);
            model->drain(out, values);
            out += values;
            capacity -= values;
        }
        require(!capacity, "incorrect grouped output size");
    });
}
void memoryh_ggml_close(void *handle) noexcept { memoryh_ggml_close_v1(handle); }

}

int main(int argc, char **argv) {
    try {
        require(argc == 3, "expected GGUF path and embedding or rank mode");
        std::string mode = argv[2];
        require(mode == "embedding" || mode == "rank", "invalid GGUF mode");
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        Inference(argv[1], mode == "embedding").run();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "MemoryH ggml-metal: " << e.what() << '\n';
        return 1;
    }
}
