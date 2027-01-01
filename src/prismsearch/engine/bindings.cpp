#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "search_env.hpp"

namespace py = pybind11;
using namespace prismsearch;

PYBIND11_MODULE(_core, m) {
  m.doc() = "Native C++17 search engine with adaptive posting codecs, AVX2 uint8 ANN, extractive summarization, and trajectory attribution.";

  py::class_<SearchHit>(m, "SearchHit")
      .def_readonly("doc_id", &SearchHit::doc_id)
      .def_readonly("title", &SearchHit::title)
      .def_readonly("snippet", &SearchHit::snippet)
      .def_readonly("score", &SearchHit::score)
      .def_readonly("year", &SearchHit::year)
      .def_readonly("category", &SearchHit::category)
      .def_readonly("raw_chars", &SearchHit::raw_chars)
      .def_readonly("snippet_chars", &SearchHit::snippet_chars)
      .def_readonly("rank_features", &SearchHit::rank_features);

  py::class_<QueryDiagnostics>(m, "QueryDiagnostics")
      .def_readonly("terms", &QueryDiagnostics::terms)
      .def_readonly("term_weights", &QueryDiagnostics::term_weights)
      .def_readonly("phrase", &QueryDiagnostics::phrase)
      .def_readonly("phrase_quoted", &QueryDiagnostics::phrase_quoted)
      .def_readonly("filter_active", &QueryDiagnostics::filter_active)
      .def_readonly("filter_min_year", &QueryDiagnostics::filter_min_year)
      .def_readonly("filter_max_year", &QueryDiagnostics::filter_max_year)
      .def_readonly("filter_category", &QueryDiagnostics::filter_category)
      .def_readonly("candidate_window", &QueryDiagnostics::candidate_window)
      .def_readonly("lexical_candidates", &QueryDiagnostics::lexical_candidates)
      .def_readonly("vector_candidates", &QueryDiagnostics::vector_candidates)
      .def_readonly("fused_candidates", &QueryDiagnostics::fused_candidates);

  py::class_<SearchResponse>(m, "SearchResponse")
      .def_readonly("hits", &SearchResponse::hits)
      .def_readonly("latency_us", &SearchResponse::latency_us)
      .def_readonly("route_used", &SearchResponse::route_used)
      .def_readonly("candidates_scored", &SearchResponse::candidates_scored)
      .def_readonly("query_features", &SearchResponse::query_features);

  py::class_<ReadResponse>(m, "ReadResponse")
      .def_readonly("found", &ReadResponse::found)
      .def_readonly("doc_id", &ReadResponse::doc_id)
      .def_readonly("title", &ReadResponse::title)
      .def_readonly("content", &ReadResponse::content)
      .def_readonly("year", &ReadResponse::year)
      .def_readonly("category", &ReadResponse::category)
      .def_readonly("latency_us", &ReadResponse::latency_us);

  py::class_<TrajectoryStep>(m, "TrajectoryStep")
      .def(py::init<>())
      .def_readwrite("action", &TrajectoryStep::action)
      .def_readwrite("query", &TrajectoryStep::query)
      .def_readwrite("mode", &TrajectoryStep::mode)
      .def_readwrite("filter", &TrajectoryStep::filter)
      .def_readwrite("doc_id", &TrajectoryStep::doc_id)
      .def_readwrite("returned_doc_ids", &TrajectoryStep::returned_doc_ids)
      .def_readwrite("returned_snippets", &TrajectoryStep::returned_snippets)
      .def_readwrite("query_vec", &TrajectoryStep::query_vec);

  py::class_<ExplainDocTrace>(m, "ExplainDocTrace")
      .def_readonly("gold_doc_id", &ExplainDocTrace::gold_doc_id)
      .def_readonly("in_corpus", &ExplainDocTrace::in_corpus)
      .def_readonly("best_unfiltered_rank", &ExplainDocTrace::best_unfiltered_rank)
      .def_readonly("best_filtered_rank", &ExplainDocTrace::best_filtered_rank)
      .def_readonly("deep_unfiltered_rank", &ExplainDocTrace::deep_unfiltered_rank)
      .def_readonly("deep_filtered_rank", &ExplainDocTrace::deep_filtered_rank)
      .def_readonly("returned_in_topk", &ExplainDocTrace::returned_in_topk)
      .def_readonly("answer_in_snippet", &ExplainDocTrace::answer_in_snippet)
      .def_readonly("read_called", &ExplainDocTrace::read_called)
      .def_readonly("doc_stage_cause", &ExplainDocTrace::doc_stage_cause);

  py::class_<ExplainResult>(m, "ExplainResult")
      .def_readonly("root_cause", &ExplainResult::root_cause)
      .def_readonly("diagnostic_hint", &ExplainResult::diagnostic_hint)
      .def_readonly("doc_traces", &ExplainResult::doc_traces);

  py::class_<EngineStats>(m, "EngineStats")
      .def_readonly("doc_count", &EngineStats::doc_count)
      .def_readonly("vocab_size", &EngineStats::vocab_size)
      .def_readonly("total_postings", &EngineStats::total_postings)
      .def_readonly("raw_posting_bytes", &EngineStats::raw_posting_bytes)
      .def_readonly("compressed_posting_bytes", &EngineStats::compressed_posting_bytes)
      .def_readonly("vector_dim", &EngineStats::vector_dim)
      .def_readonly("vector_uint8_bytes", &EngineStats::vector_uint8_bytes)
      .def_readonly("count_dgap", &EngineStats::count_dgap)
      .def_readonly("count_simdbp", &EngineStats::count_simdbp)
      .def_readonly("count_bitmap", &EngineStats::count_bitmap);

  py::class_<SearchEngine>(m, "SearchEngine")
      .def(py::init<size_t, size_t, float, float, float, float>(),
           py::arg("vec_dim") = 128, py::arg("ivf_nlist") = 64,
           py::arg("title_weight") = 2.0f, py::arg("phrase_boost") = 0.35f,
           py::arg("hash_rrf_weight") = 0.15f, py::arg("dense_rrf_weight") = 0.85f)
      .def("add_document", &SearchEngine::AddDocument,
           py::arg("doc_id"), py::arg("title"), py::arg("text"),
           py::arg("year") = 0, py::arg("category") = "")
      .def("build_index", [](SearchEngine& self, bool build_vectors) {
             py::gil_scoped_release release;
             self.BuildIndex(build_vectors);
           }, py::arg("build_vectors") = true)
      .def("set_external_embeddings",
           [](SearchEngine& self, py::array_t<float, py::array::c_style | py::array::forcecast> arr) {
             auto info = arr.request();
             if (info.ndim != 2) throw std::runtime_error("Expected 2D float32 array [N, D]");
             py::gil_scoped_release release;
             self.SetExternalEmbeddings(static_cast<const float*>(info.ptr), info.shape[0], info.shape[1]);
           })
      .def("save_index", [](const SearchEngine& self, const std::string& path) {
             py::gil_scoped_release release;
             self.SaveIndex(path);
           }, py::arg("path"))
      .def("load_index", [](SearchEngine& self, const std::string& path) {
             py::gil_scoped_release release;
             self.LoadIndex(path);
           }, py::arg("path"))
      .def("has_external_embeddings", &SearchEngine::HasExternalEmbeddings)
      .def("search",
           [](const SearchEngine& self, const std::string& query, const std::string& mode,
              const std::string& filter_expr, size_t top_k, int summary_sents,
              int summary_words, bool enable_summary, const std::vector<float>& query_vec) {
             py::gil_scoped_release release;
             return self.Search(query, mode, filter_expr, top_k, summary_sents, summary_words,
                                enable_summary, query_vec);
           },
           py::arg("query"), py::arg("mode") = "bm25", py::arg("filter") = "",
           py::arg("top_k") = 5, py::arg("summary_sents") = 2,
           py::arg("summary_words") = 45, py::arg("enable_summary") = true,
           py::arg("query_vec") = std::vector<float>{})
      .def("batch_search",
           [](const SearchEngine& self, const std::vector<std::string>& queries,
              const std::vector<std::string>& modes, const std::vector<std::string>& filters,
              size_t top_k, int summary_sents, int summary_words, bool enable_summary,
              int num_threads, const std::vector<std::vector<float>>& query_vecs) {
             py::gil_scoped_release release;
             return self.BatchSearch(queries, modes, filters, top_k, summary_sents, summary_words,
                                     enable_summary, num_threads, query_vecs);
           },
           py::arg("queries"), py::arg("modes") = std::vector<std::string>{},
           py::arg("filters") = std::vector<std::string>{}, py::arg("top_k") = 5,
           py::arg("summary_sents") = 2, py::arg("summary_words") = 45,
           py::arg("enable_summary") = true, py::arg("num_threads") = 0,
           py::arg("query_vecs") = std::vector<std::vector<float>>{})
      .def("read_doc",
           [](const SearchEngine& self, const std::string& doc_id,
              const std::string& focus_query, int max_words) {
             py::gil_scoped_release release;
             return self.ReadDoc(doc_id, focus_query, max_words);
           },
           py::arg("doc_id"), py::arg("focus_query") = "", py::arg("max_words") = 120)
      .def("explain_trajectory", &SearchEngine::ExplainTrajectory,
           "Replay without the GIL. Keep the index read-only during concurrent calls.",
           py::arg("steps"), py::arg("gold_doc_ids"), py::arg("gold_answer"), py::arg("top_k") = 5,
           py::call_guard<py::gil_scoped_release>())
      .def("stats", &SearchEngine::GetStats)
      .def("num_docs", &SearchEngine::NumDocs);
}
