#pragma once

#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tokenizer.hpp"

namespace prismsearch {

struct DocRecord {
  std::string doc_id;
  std::string title;
  std::string text;
  int year = 0;
  std::string category;
};

struct TrajectoryStep {
  std::string action;
  std::string query;
  std::string mode;
  std::string filter;
  std::string doc_id;
  std::vector<std::string> returned_doc_ids;
  std::vector<std::string> returned_snippets;
  std::vector<float> query_vec;
};

struct ExplainDocTrace {
  std::string gold_doc_id;
  bool in_corpus = false;
  int best_unfiltered_rank = -1;
  int best_filtered_rank = -1;
  bool returned_in_topk = false;
  bool answer_in_snippet = false;
  bool read_called = false;
  std::string doc_stage_cause;
};

struct ExplainResult {
  std::string root_cause;
  std::string diagnostic_hint;
  std::vector<ExplainDocTrace> doc_traces;
};

template <typename ReplayRankFn>
ExplainResult RunExplainTrajectory(const std::vector<DocRecord>& docs,
                                   const std::unordered_map<std::string, uint32_t>& doc_id_to_lid,
                                   ReplayRankFn&& replay_rank,
                                   const std::vector<TrajectoryStep>& steps,
                                   const std::vector<std::string>& gold_doc_ids,
                                   const std::string& gold_answer, size_t top_k) {
  ExplainResult res;
  std::string ans_low = ToLowerAscii(gold_answer);

  std::vector<std::pair<std::string, std::string>> gold_titles_low;
  for (const auto& gid : gold_doc_ids) {
    auto it = doc_id_to_lid.find(gid);
    if (it != doc_id_to_lid.end()) {
      std::string t = docs[it->second].title;
      size_t par = t.find(" (");
      if (par != std::string::npos && par >= 3) t = t.substr(0, par);
      gold_titles_low.push_back({gid, ToLowerAscii(t)});
    }
  }

  std::vector<std::string> miss_docs;
  std::vector<std::string> filter_cut_details;
  std::vector<std::string> rank_cutoff_details;
  std::vector<std::string> compress_loss_docs;
  std::vector<std::string> halluc_docs;

  for (const auto& gid : gold_doc_ids) {
    ExplainDocTrace tr;
    tr.gold_doc_id = gid;
    auto it = doc_id_to_lid.find(gid);
    if (it == doc_id_to_lid.end()) {
      tr.in_corpus = false;
      tr.doc_stage_cause = "NOT_IN_CORPUS";
      res.doc_traces.push_back(tr);
      continue;
    }
    tr.in_corpus = true;
    uint32_t glid = it->second;
    std::string full_low = ToLowerAscii(docs[glid].text);

    std::vector<std::string> required_spans;
    if (ContainsSpanSafe(full_low, ans_low)) required_spans.push_back(ans_low);
    for (const auto& [other_gid, other_title_low] : gold_titles_low) {
      if (other_gid != gid && ContainsSpanSafe(full_low, other_title_low)) {
        required_spans.push_back(other_title_low);
      }
    }

    std::string offending_filter;
    for (const auto& st : steps) {
      if (st.action == "read" && st.doc_id == gid) {
        tr.read_called = true;
        tr.returned_in_topk = true;
        tr.answer_in_snippet = true;
        continue;
      }
      if (st.action != "search") continue;

      for (size_t idx = 0; idx < st.returned_doc_ids.size(); ++idx) {
        if (st.returned_doc_ids[idx] == gid) {
          tr.returned_in_topk = true;
          if (idx < st.returned_snippets.size()) {
            std::string snip_low = ToLowerAscii(st.returned_snippets[idx]);
            if (required_spans.empty()) {
              tr.answer_in_snippet = true;
            } else {
              bool all_preserved = true;
              for (const auto& sp : required_spans) {
                if (!ContainsSpanSafe(snip_low, sp)) {
                  all_preserved = false;
                  break;
                }
              }
              if (all_preserved) tr.answer_in_snippet = true;
            }
          }
        }
      }

      FilterSpec empty_fs;
      int rk_unfilt = replay_rank(st, empty_fs, glid);
      if (rk_unfilt != -1 && (tr.best_unfiltered_rank == -1 || rk_unfilt < tr.best_unfiltered_rank)) {
        tr.best_unfiltered_rank = rk_unfilt;
      }
      FilterSpec fs = ParseFilter(st.filter);
      if (fs.active) {
        int rk_filt = replay_rank(st, fs, glid);
        if (rk_filt != -1 && (tr.best_filtered_rank == -1 || rk_filt < tr.best_filtered_rank)) {
          tr.best_filtered_rank = rk_filt;
        }
        if (rk_unfilt != -1 && rk_filt == -1 && offending_filter.empty()) {
          offending_filter = st.filter;
        }
      } else {
        if (rk_unfilt != -1 && (tr.best_filtered_rank == -1 || rk_unfilt < tr.best_filtered_rank)) {
          tr.best_filtered_rank = rk_unfilt;
        }
      }
    }

    if (tr.returned_in_topk) {
      if (tr.answer_in_snippet || tr.read_called) {
        tr.doc_stage_cause = "E5_REASON_HALLUCINATION";
        halluc_docs.push_back(gid);
      } else {
        tr.doc_stage_cause = "E4_COMPRESS_LOSS";
        compress_loss_docs.push_back(gid);
      }
    } else if (tr.best_unfiltered_rank != -1 && tr.best_filtered_rank == -1) {
      tr.doc_stage_cause = "E2_FILTER_CUT";
      std::ostringstream oss;
      oss << "filter=\"" << offending_filter
          << "\" eliminated a relevant document (unfiltered rank #" << tr.best_unfiltered_rank << ")";
      filter_cut_details.push_back(oss.str());
    } else if (tr.best_filtered_rank > static_cast<int>(top_k)) {
      tr.doc_stage_cause = "E3_RANK_CUTOFF";
      std::ostringstream oss;
      oss << "rank #" << tr.best_filtered_rank << " (below Top-" << top_k << ")";
      rank_cutoff_details.push_back(oss.str());
    } else {
      tr.doc_stage_cause = "E1_QUERY_MISS";
      miss_docs.push_back(gid);
    }
    res.doc_traces.push_back(tr);
  }

  if (!compress_loss_docs.empty() && !miss_docs.empty()) {
    res.root_cause = "E4_COMPRESS_LOSS";
    std::ostringstream oss;
    oss << "Retrieved document " << compress_loss_docs[0] << " appeared in Top-" << top_k
        << ", but its compressed snippet omitted key bridge entity details needed for the next hop. "
        << "Call <read doc_id=\"" << compress_loss_docs[0]
        << "\"> with targeted focus keywords first, then search the discovered bridge entity.";
    res.diagnostic_hint = oss.str();
  } else if (!miss_docs.empty()) {
    res.root_cause = "E1_QUERY_MISS";
    std::ostringstream oss;
    oss << miss_docs.size() << " of " << gold_doc_ids.size()
        << " supporting document(s) were not recalled. Decompose the question into distinct entity hops, "
        << "search the intermediate bridge entity without filler words, and try mode=\"hybrid\" for paraphrases.";
    res.diagnostic_hint = oss.str();
  } else if (!filter_cut_details.empty()) {
    res.root_cause = "E2_FILTER_CUT";
    res.diagnostic_hint = "Your " + filter_cut_details[0] +
                          ". Relax or remove the filter expression and re-run the search.";
  } else if (!rank_cutoff_details.empty()) {
    res.root_cause = "E3_RANK_CUTOFF";
    res.diagnostic_hint = "A relevant supporting document ranked at " + rank_cutoff_details[0] +
                          ". Refine the query with more specific entity keywords or switch to mode=\"hybrid\".";
  } else if (!compress_loss_docs.empty()) {
    res.root_cause = "E4_COMPRESS_LOSS";
    std::ostringstream oss;
    oss << "Retrieved document " << compress_loss_docs[0] << " appeared in Top-" << top_k
        << ", but its compressed snippet truncated the exact answer details. "
        << "Call <read doc_id=\"" << compress_loss_docs[0]
        << "\"> with targeted focus keywords before answering.";
    res.diagnostic_hint = oss.str();
  } else {
    res.root_cause = "E5_REASON_HALLUCINATION";
    std::ostringstream oss;
    oss << "All supporting evidence was present in retrieved context (";
    for (size_t i = 0; i < halluc_docs.size(); ++i) {
      if (i > 0) oss << ",";
      oss << halluc_docs[i];
    }
    oss << "), yet the final answer was incorrect. Re-verify entity relations against retrieved text and output only the concise answer.";
    res.diagnostic_hint = oss.str();
  }
  return res;
}

}  // namespace prismsearch
