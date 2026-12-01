// ingine-serve: the OpenAI-compatible chat completions server (flags and defaults of `python -m ingine.server`).
#include "engine/fake_generator.h"
#include "engine/log.h"
#include "image/image.h"
#include "ingine/generator.h"
#include "serve/chat_server.h"
#include "serve/cli.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>
#ifdef INGINE_WITH_MODEL
#include "tp_control.h"
#endif
#include <spdlog/spdlog.h>

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>

namespace {

int g_stop_pipe[2] = {-1, -1};

void handle_signal(int) {
  const char c = 's';
  (void)!::write(g_stop_pipe[1], &c, 1);
}

// tokenizer_config.json "model_max_length" (the Python server's fallback context limit), else 1 << 20.
int tokenizer_max_length(const std::filesystem::path& model_dir) {
  std::ifstream in(model_dir / "tokenizer_config.json");
  if (!in) return 1 << 20;
  try {
    const auto cfg = nlohmann::json::parse(in);
    if (auto it = cfg.find("model_max_length"); it != cfg.end() && it->is_number()) {
      return int(std::min<double>(it->get<double>(), 2147483647.0));
    }
  } catch (const nlohmann::json::exception&) {
  }
  return 1 << 20;
}

// Sampling of requests that omit temperature / top_p / top_k: generation_config.json's values where present,
// else ingine's defaults (temperature 1, no top-p, no top-k).
ingine::model::Sampling generation_defaults(const std::filesystem::path& model_dir) {
  ingine::model::Sampling s;
  std::ifstream in(model_dir / "generation_config.json");
  if (!in) return s;
  try {
    const auto cfg = nlohmann::json::parse(in);
    if (auto it = cfg.find("temperature"); it != cfg.end() && it->is_number()) s.temperature = it->get<float>();
    if (auto it = cfg.find("top_p"); it != cfg.end() && it->is_number()) s.top_p = it->get<float>();
    if (auto it = cfg.find("top_k"); it != cfg.end() && it->is_number_integer()) s.top_k = std::max(0, it->get<int>());
  } catch (const nlohmann::json::exception&) {
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir, host = "127.0.0.1", ablation, backend = "fast", model_id, log_level = "INFO";
  int port = 8003, max_ctx = 65536, max_queue = 4, max_batch = 1, max_model_len = 0, park_mb = -1;
  int prefill_chunk = 0;
  int batch_ctx = 32768, batch_spec = 0, batch_spec_min = 2;
  double batch_spec_threshold = 0.50;
  bool engine = false, fake = false, spec = false, no_vision = false;
  bool dense_fp8 = false, dense_pico12 = false, kv_fp8 = false, kv_ring_fp8 = false, kv_q4 = false, kv_12 = false;
  int image_max_tokens = 4096, max_images = 16, max_image_tokens = 32768;
  bool draft_nvfp4 = false, head_nvfp4 = false, cert_head = false;
  bool tp_profile = false;
  int tp_size = -1, tp_rank = -1;
  std::string tp_wire;
  bool prompt_lookup = false;
  int prompt_lookup_min_match = 16;
  std::string spec_widths = "coarse", loopcd = "off";
  double loopcd_omega = 0.0;
  int loopcd_ref = 1;
  double hybrid_dflash2_threshold = 0.50;
  int dflash2_max_ctx = 1536;
  bool dflash2_adaptive = false;
  std::string draft_type = "dspark", batch_draft_type, dflash2_dir;
  double spec_threshold = 0.8, fake_delay = 0.02;
  // sampling defaults; negative: from generation_config.json
  double temperature = -1, top_p = -1;
  int top_k = -1;

  ingine::serve::ArgParser ap("ingine-serve", "OpenAI-compatible chat completions server for ingine.");
  ap.option("--model-dir", "", "checkpoint dir (tokenizer + chat template)", &model_dir, {}, true);
  ap.option("--host", "", "", &host);
  ap.option("--port", "", "", &port);
  ap.flag("--engine", "serve the model with ingine", &engine);
  ap.flag("--fake", "serve canned outputs (FakeGenerator)", &fake);
  ap.exclusive({"--engine", "--fake"}, true);
  ap.option("--ablation", "", "ablation file (safetensors) applied at every visit", &ablation);
  ap.option("--max-ctx", "", "positions held by the full-attention caches", &max_ctx);
  ap.option("--prefill-chunk", "", "tokens per solo prefill chunk (1..8192; default 3072)", &prefill_chunk);
  ap.option("--backend", "{fast}", "decode step implementation", &backend, {"fast"});
  ap.flag("--dense-fp8", "FP8 E4M3 dense projections and head (row scales)", &dense_fp8);
  ap.flag("--dense-pico12", "Bit-exact PICO12 dense projections and head", &dense_pico12);
  ap.flag("--spec", "DSpark speculative decoding (mtp.safetensors drafter)", &spec);
  ap.flag("--kv-fp8", "FP8 E4M3 full-attention KV caches (half the memory; needed for 262144 positions on 32 GB)",
          &kv_fp8);
  ap.flag("--kv-ring-fp8", "FP8 E4M3 sliding-attention KV rings", &kv_ring_fp8);
  ap.flag("--kv-q4", "Q4_G64 INT4 full-attention KV caches", &kv_q4);
  ap.flag("--kv-12", "Bit-exact KV12 full-attention KV caches", &kv_12);
  ap.option("--loopcd", "{off,hidden,logits,adaptive,auto}", "LoopCD contrastive decoding (auto uses hidden when thinking is off, default off)", &loopcd,
            {"off", "hidden", "logits", "adaptive", "auto"});
  ap.option("--loopcd-omega", "<float>", "LoopCD weight (default 0.3 for hidden/logits/auto, 0.5 for adaptive)", &loopcd_omega);
  ap.option("--loopcd-ref", "<int>", "Reference loop pass (1 or 2, default 1)", &loopcd_ref);
  ap.option("--spec-widths", "{coarse,fine,fine2,wide16}", "verify widths: 2/4/8, 1..8, 2..8 or 2/4/6/8/12/16",
            &spec_widths, {"coarse", "fine", "fine2", "wide16"});
  ap.flag("--prompt-lookup", "reuse repeated prompt tokens during greedy --spec decoding", &prompt_lookup);
  ap.option("--prompt-lookup-min-match", "", "minimum exact prompt lookup match length", &prompt_lookup_min_match);
  ap.option("--draft-type", "", "Drafter implementation", &draft_type, {"dspark", "dflash2", "hybrid"});
  ap.flag("--dflash2-adaptive", "Choose verify width using DFlash2 selector confidence", &dflash2_adaptive);
  ap.option("--dflash2-threshold", "", "Adaptive DFlash2 confidence threshold in hybrid mode", &hybrid_dflash2_threshold);
  ap.option("--dflash2-max-ctx", "", "Maximum prompt tokens for DFlash2 in hybrid mode", &dflash2_max_ctx);
  ap.option("--dflash2-dir", "", "DFlash2 checkpoint directory", &dflash2_dir);
  ap.flag("--draft-nvfp4", "Use packed NVFP4 for the DSpark MLPs", &draft_nvfp4);
  ap.option("--spec-threshold", "", "verify the leading drafts whose draft probability exceeds this (0 = always all 7)",
            &spec_threshold);
  ap.option("--park-mb", "",
            "device memory (MiB) for conversations displaced by another one, released when memory runs short, "
            "0 = off (default: min(3072, free memory after start-up - 4096))",
            &park_mb);
  ap.flag("--no-vision", "text only: do not load the vision tower (saves 0.6 GB) and reject requests with images",
          &no_vision);
  ap.option("--image-max-tokens", "",
            "tokens of one image (one per 40x40 pixels); a larger image is reduced to fit (at most 10609)",
            &image_max_tokens);
  ap.option("--max-images", "", "images accepted in one request", &max_images);
  ap.option("--max-image-tokens", "", "image tokens accepted in one request", &max_image_tokens);
  ap.option("--fake-delay", "", "seconds per fake token", &fake_delay);
  ap.option("--model-id", "", "model name reported by the API (default: generator.model_id)", &model_id);
  ap.option("--max-batch", "", "maximum active requests (1..8, or 1..128 with --batch-spec)", &max_batch);
  ap.option("--batch-ctx", "", "context length per slot in --batch-spec mode (default 32768)", &batch_ctx);
  ap.option("--batch-spec", "", "batched DSpark speculative drafts per step (0=off, 1..7)", &batch_spec);
  ap.option("--batch-spec-threshold", "", "cumulative draft confidence threshold for --batch-spec (default 0.50)",
            &batch_spec_threshold);
  ap.option("--batch-spec-min", "", "minimum drafts verified per sequence in --batch-spec (default 2)", &batch_spec_min);
  ap.option("--batch-draft-type", "{dspark,dflash2,hybrid}",
            "batched drafter implementation (default INGINE_BATCH_DRAFT_TYPE or dspark)",
            &batch_draft_type, {"dspark", "dflash2", "hybrid"});
  ap.option("--max-queue", "", "requests allowed to wait behind the running one", &max_queue);
  ap.option("--max-model-len", "",
            "context limit (default: generator.max_model_len or tokenizer model_max_length)", &max_model_len);
  ap.option("--log-level", "", "", &log_level);
  ap.option("--temperature", "", "temperature of requests that omit it (default: generation_config.json, else 1)",
            &temperature);
  ap.option("--top-p", "", "top_p of requests that omit it (default: generation_config.json, else 1)", &top_p);
  ap.option("--top-k", "", "top_k of requests that omit it, 0 = off (default: generation_config.json, else 0)",
            &top_k);
  ap.flag("--cert-head", "Certified TP=1 greedy head (automatic for PICO12, INGINE_CERT_HEAD=0/1 overrides)", &cert_head);
  ap.flag("--head-nvfp4", "Packed NVFP4 unembedding", &head_nvfp4);
  ap.option("--tp-size", "", "Tensor parallel size (default INKLING_TP_SIZE or 1)", &tp_size);
  ap.option("--tp-rank", "", "Tensor parallel rank (default INKLING_TP_RANK or 0)", &tp_rank);
  ap.option("--tp-wire", "{fp32,bf16,bf16-moe}", "Reduction precision (default INKLING_TP_WIRE or fp32)",
            &tp_wire, {"fp32", "bf16", "bf16-moe"});
  ap.flag("--tp-profile", "Time TP collectives and speculative decisions", &tp_profile);
  ap.parse(argc, argv);
  const int batch_limit = batch_spec > 0 ? 128 : 8;
  if (batch_spec < 0 || batch_spec > 7 || batch_spec_min < 0 || batch_spec_min > 7 ||
      !(batch_spec_threshold >= 0.0 && batch_spec_threshold < 1.0)) {
    std::cerr << "ingine-serve: invalid --batch-spec / --batch-spec-min / --batch-spec-threshold\n";
    return 2;
  }
  if (max_batch < 1 || max_batch > batch_limit || (fake && max_batch != 1)) {
    std::cerr << "ingine-serve: --max-batch must be in [1, " << batch_limit << "] and requires the model backend above 1\n";
    return 2;
  }
  if (image_max_tokens < 1 || image_max_tokens > ingine::image::MAX_TOKENS || max_images < 0 || max_image_tokens < 0) {
    std::cerr << "ingine-serve: error: --image-max-tokens must be in [1, " << ingine::image::MAX_TOKENS
              << "] and --max-images, --max-image-tokens at least 0\n";
    return 2;
  }
  if (temperature > 2 || top_p == 0 || top_p > 1) {
    std::cerr << "ingine-serve: error: --temperature must be in [0, 2] and --top-p in (0, 1]\n";
    return 2;
  }

  auto& log = ingine::engine::server_log();
  if (!ingine::engine::set_log_level(log_level)) {
    std::cerr << "ingine-serve: error: unknown level: '" << log_level << "'\n";
    return 2;
  }
  std::signal(SIGPIPE, SIG_IGN);

  try {
    ingine::model::validate_dense_formats(dense_fp8, dense_pico12);
    ingine::model::validate_kv_formats(kv_fp8, kv_q4, kv_12);
    ingine::model::RuntimeOptions options;
    ingine::model::set_loopcd_options(options, loopcd,
                                     ap.given("--loopcd-omega") ? std::optional(loopcd_omega) : std::nullopt,
                                     loopcd_ref);
    std::unique_ptr<ingine::model::Generator> generator;
    std::optional<ingine::text::ChatFormat> format;
    if (fake) {
      format.emplace(ingine::text::ChatFormat::load(model_dir));
      generator = std::make_unique<ingine::engine::FakeGenerator>(
          format->tokenizer(), "Inkling-2-Mini-fake", tokenizer_max_length(model_dir), ingine::engine::FakeGenerator::Responder{},
          fake_delay);
    } else {
#ifdef INGINE_WITH_MODEL
      options.model_dir = model_dir;
      options.ablation = ablation;
      options.max_ctx = max_ctx;
      if (prefill_chunk > 0) options.prefill_chunk = prefill_chunk;
      options.max_batch = max_batch;
      options.batch_ctx = batch_ctx;
      options.batch_spec = batch_spec;
      options.batch_spec_threshold = float(batch_spec_threshold);
      options.batch_spec_min = batch_spec_min;
      options.batch_draft_type = batch_draft_type;
      options.dense_fp8 = dense_fp8;
      options.dense_pico12 = dense_pico12;
      options.kv_fp8 = kv_fp8;
      options.kv_ring_fp8 = kv_ring_fp8;
      options.kv_q4 = kv_q4;
      options.kv_12 = kv_12;
      options.spec = spec;
      options.spec_threshold = float(spec_threshold);
      options.prompt_lookup = prompt_lookup;
      options.prompt_lookup_min_match = prompt_lookup_min_match;
      options.spec_widths = ingine::model::parse_spec_widths(
          draft_type == "hybrid" && !ap.given("--spec-widths") ? "fine2" : spec_widths);
      options.draft_nvfp4 = draft_nvfp4;
      options.draft_type = draft_type;
      options.dflash2_adaptive = dflash2_adaptive;
      options.hybrid_dflash2_threshold = float(hybrid_dflash2_threshold);
      options.dflash2_max_ctx = dflash2_max_ctx;
      options.dflash2_dir = dflash2_dir;
      options.park_mb = park_mb;
      options.tp = ingine::model::tp_options(ap.given("--tp-size") ? std::optional<int>(tp_size) : std::nullopt,
                                             ap.given("--tp-rank") ? std::optional<int>(tp_rank) : std::nullopt, tp_wire);
      options.tp.profile = tp_profile;
      options.tp.serve = options.tp.size > 1;
      if (options.tp.serve) no_vision = true;
      options.head_nvfp4 = head_nvfp4;
      options.cert_head = cert_head;
      options.vision = !no_vision;
      std::unique_ptr<ingine::serve::TpControl> control;
      if (options.tp.serve && std::getenv("INKLING_SERVE_CTRL_STDIO")) {
        if (options.tp.size != 2) throw std::invalid_argument("INKLING_SERVE_CTRL_STDIO requires TP=2");
        if (options.tp.rank != 0) {
          control = std::make_unique<ingine::serve::TpControl>(STDIN_FILENO, STDOUT_FILENO);
          if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
            throw std::runtime_error("cannot redirect worker logs");
        } else {
          control = std::make_unique<ingine::serve::TpControl>(3, 4);
          close(3);
          close(4);
        }
      }
      generator = ingine::model::make_generator(options);
      if (options.tp.serve) {
        if (!control) control = ingine::serve::connect_tp_control(options.tp.rank, options.tp.size);
        if (options.tp.rank != 0) {
          ingine::serve::run_tp_worker(*generator, *control);
          return 0;
        }
        generator = std::make_unique<ingine::serve::TpGenerator>(std::move(generator), std::move(control));
      }
#else
      log.critical("--engine: this ingine-serve was built without ingine_model (src/model)");
      return 1;
#endif
    }

    if (!format) format.emplace(ingine::text::ChatFormat::load(model_dir));
    const auto& fmt = *format;
    ingine::serve::ServerOptions server_options;
    server_options.max_queue = max_queue;
    server_options.max_batch = max_batch;
    server_options.max_model_len = max_model_len;
    server_options.model_id = model_id;
    server_options.sampling = generation_defaults(model_dir);
    if (temperature >= 0) server_options.sampling.temperature = float(temperature);
    if (top_p >= 0) server_options.sampling.top_p = float(top_p);
    if (top_k >= 0) server_options.sampling.top_k = top_k;
    server_options.images.enabled = !no_vision;
    server_options.images.limits.max_tokens = image_max_tokens;
    server_options.images.max_images = max_images;
    server_options.images.max_total_tokens = max_image_tokens;
    log.info("default sampling: temperature {} top_p {} top_k {}", server_options.sampling.temperature,
             server_options.sampling.top_p, server_options.sampling.top_k);
    ingine::serve::ChatServer server(*generator, fmt, server_options);
    if (!server.bind(host, port)) {
      log.critical("cannot bind {}:{}", host, port);
      return 1;
    }

    if (::pipe(g_stop_pipe) != 0) throw std::runtime_error("pipe() failed");
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    log.info("image input: {}", !no_vision && generator->supports_images()
                                    ? fmt::format("on (at most {} tokens per image, {} images and {} image tokens per request)",
                                                  image_max_tokens, max_images, max_image_tokens)
                                    : std::string("off"));
    log.info("serving {} on http://{}:{}/v1", server.model_id(), host, server.port());
    bool listened = true;
    std::thread listener([&] {
      listened = server.listen();
      handle_signal(0);  // the accept loop ended on its own: wake the main thread
    });
    char c;
    while (::read(g_stop_pipe[0], &c, 1) < 0 && errno == EINTR) {
    }
    server.stop();
    listener.join();
    if (!listened) {
      log.critical("listen failed on {}:{}", host, server.port());
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    log.critical("{}", e.what());
    return 1;
  }
}
