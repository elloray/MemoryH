// Ragged Qwen3 embedding and shared-prefix Yuanbao scoring on ggml-metal.
// stdin carries the same valid-token frames as EMB2/MPS3. A zero frame drains
// the results. A ranker can switch prefixes within a response group.
#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <array>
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
constexpr int max_rows = 32;
constexpr int token_budget = 2048;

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
    int prefix = 0;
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

    void set_prefix(uint32_t width) {
        std::vector<llama_token> tokens(width);
        read(tokens.data(), width);
        auto mem = llama_get_memory(ctx.get());
        llama_memory_clear(mem, false);
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = 0; i < width; ++i) append(0, i, tokens[i], false);
        decode();
        for (int i = 1; i < max_rows; ++i) llama_memory_seq_cp(mem, 0, i, 0, width);
        prefix = width;
    }

    void score(const std::vector<std::vector<llama_token>>& rows, size_t first, size_t end) {
        auto mem = llama_get_memory(ctx.get());
        if (embedding) llama_memory_clear(mem, false);
        else require(llama_memory_seq_rm(mem, -1, prefix, -1), "could not reset suffixes");
        llama_batch_ext_clear(batch.get());
        std::vector<int> ends;
        for (size_t r = first; r < end; ++r) {
            const auto& row = rows[r];
            for (size_t i = 0; i < row.size(); ++i) {
                bool last = i + 1 == row.size();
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
        auto log = [](ggml_log_level level, const char *message, void *) {
            if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) std::fputs(message, stderr);
        };
        llama_log_set(log, nullptr);
        ggml_log_set(log, nullptr);
        llama_backend_init();
        ggml_backend_load_all();
        auto metal = ggml_backend_reg_by_name("MTL");
        require(metal && ggml_backend_reg_dev_count(metal), "ggml-metal device unavailable");
        ggml_backend_dev_t devices[] = {ggml_backend_reg_dev_get(metal, 0), nullptr};
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = 100;
        model.reset(llama_model_load_from_file(path, mp));
        require(model && llama_model_n_embd(model.get()) == 1024, "expected Qwen3-0.6B GGUF");
        auto cp = llama_context_default_params();
        cp.n_ctx = token_budget + (embedding ? 0 : 512);
        cp.n_batch = token_budget;
        cp.n_ubatch = embedding ? 512 : token_budget;
        cp.n_seq_max = max_rows;
        cp.kv_unified = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        ctx.reset(llama_init_from_model(model.get(), cp));
        require(bool(ctx), "could not create Metal context");
        batch.reset(llama_batch_ext_init(ctx.get()));
        require(bool(batch), "could not create batch");
        read_head(path);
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
                set_prefix(width);
                continue;
            }
            require(embedding || (prefix && prefix + width <= 512), "invalid decision context");
            std::vector<uint32_t> lengths(rows);
            read(lengths.data(), rows);
            std::vector<std::vector<llama_token>> tokens(rows);
            size_t first = 0;
            uint32_t used = 0;
            for (size_t r = 0; r < rows; ++r) {
                auto n = lengths[r];
                require(n && n <= width, "invalid sequence length");
                if (used + n > token_budget) {
                    score(tokens, first, r);
                    first = r;
                    used = 0;
                }
                tokens[r].resize(n);
                read(tokens[r].data(), n);
                used += n;
            }
            score(tokens, first, rows);
        }
    }
};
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
