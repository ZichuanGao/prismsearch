#pragma once

#include <algorithm>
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

struct ReplayRanks {
  int online = -1;
  int deep = -1;
};

struct ExplainDocTrace {
  std::string gold_doc_id;
  bool in_corpus = false;
  int best_unfiltered_rank = -1;
  int best_filtered_rank = -1;
  int deep_unfiltered_rank = -1;
  int deep_filtered_rank = -1;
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
  // A Boolean label in ordinary prose does not establish the requested relation.
  // ContainsSpanSafe already excludes yes/no and true/false.
  ans_low.erase(0, ans_low.find_first_not_of(" \t\r\n"));
  if (!ans_low.empty()) ans_low.erase(ans_low.find_last_not_of(" \t\r\n") + 1);
  if (ans_low == "是" || ans_low == "否" || ans_low == "对" || ans_low == "错")
    ans_low.clear();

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
  bool missing_document = false;
  bool unverifiable = gold_doc_ids.empty();
  bool answer_observed = false;

  for (const auto& gid : gold_doc_ids) {
    ExplainDocTrace tr;
    tr.gold_doc_id = gid;
    auto it = doc_id_to_lid.find(gid);
    if (it == doc_id_to_lid.end()) {
      missing_document = true;
      tr.in_corpus = false;
      tr.doc_stage_cause = "NOT_IN_CORPUS";
      res.doc_traces.push_back(tr);
      continue;
    }
    tr.in_corpus = true;
    uint32_t glid = it->second;
    std::string full_low = ToLowerAscii(docs[glid].text);

    std::vector<std::string> required_spans;
    const bool has_answer_span = ContainsSpanSafe(full_low, ans_low);
    if (has_answer_span) required_spans.push_back(ans_low);
    for (const auto& [other_gid, other_title_low] : gold_titles_low) {
      if (other_gid != gid && ContainsSpanSafe(full_low, other_title_low)) {
        required_spans.push_back(other_title_low);
      }
    }

    std::string offending_filter;
    bool has_text = false;
    std::vector<bool> observed(required_spans.size(), false);
    for (const auto& st : steps) {
      if (st.action == "read" && st.doc_id == gid) tr.read_called = true;
      if (st.action != "search" && st.action != "read") continue;
      if (st.action == "read" && st.doc_id != gid) continue;

      // A focused read can itself be truncated. Only credit literal spans in
      // the returned content, taking the union over all visible observations.
      for (size_t idx = 0; idx < st.returned_doc_ids.size(); ++idx) {
        if (st.returned_doc_ids[idx] != gid) continue;
        tr.returned_in_topk = true;
        if (idx >= st.returned_snippets.size()) continue;
        const auto fragment = ToLowerAscii(st.returned_snippets[idx]);
        if (fragment.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        has_text = true;
        for (size_t j = 0; j < required_spans.size(); ++j) {
          if (ContainsSpanSafe(fragment, required_spans[j])) observed[j] = true;
        }
      }
      if (st.action != "search") continue;
      auto update_best = [](int& best, int rank) {
        if (rank > 0 && (best < 0 || rank < best)) best = rank;
      };
      const auto before = replay_rank(st, FilterSpec{}, glid);
      const auto fs = ParseFilter(st.filter);
      const auto after = fs.active ? replay_rank(st, fs, glid) : before;
      update_best(tr.best_unfiltered_rank, before.online);
      update_best(tr.best_filtered_rank, after.online);
      update_best(tr.deep_unfiltered_rank, before.deep);
      update_best(tr.deep_filtered_rank, after.deep);
      if (fs.active && (before.online > 0 || before.deep > 0) && after.online < 0 &&
          after.deep < 0 && offending_filter.empty())
        offending_filter = st.filter;
    }

    // The answer, when present, is the first span. Seeing a bridge alone
    // cannot establish that the answer was visible to the model.
    tr.answer_in_snippet = has_answer_span && observed.front();
    answer_observed |= tr.answer_in_snippet;
    if (tr.returned_in_topk) {
      if (!has_text || required_spans.empty()) {
        tr.doc_stage_cause = "INSUFFICIENT_EVIDENCE";
        unverifiable = true;
      } else if (!std::all_of(observed.begin(), observed.end(), [](bool v) { return v; })) {
        tr.doc_stage_cause = "E4_COMPRESS_LOSS";
        compress_loss_docs.push_back(gid);
      } else {
        tr.doc_stage_cause = "EVIDENCE_OBSERVED";
      }
    } else if (!offending_filter.empty() && tr.best_filtered_rank < 0 &&
               tr.deep_filtered_rank < 0) {
      tr.doc_stage_cause = "E2_FILTER_CUT";
      std::ostringstream oss;
      oss << "filter=\"" << offending_filter << "\" eliminated a relevant document";
      filter_cut_details.push_back(oss.str());
    } else if (tr.best_filtered_rank < 0 && tr.deep_filtered_rank > 0) {
      tr.doc_stage_cause = "E3_RANK_CUTOFF";
      rank_cutoff_details.push_back("outside the online candidate window");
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

  // Preserve all per-document traces. Data issues get no model-facing hint.
  if (missing_document) {
    res.root_cause = "NOT_IN_CORPUS";
  } else if (!compress_loss_docs.empty() && !miss_docs.empty()) {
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
  } else if (unverifiable || !answer_observed) {
    res.root_cause = "INSUFFICIENT_EVIDENCE";
  } else {
    res.root_cause = "E5_REASON_HALLUCINATION";
    res.diagnostic_hint = "Check that the visible passages support each relation before answering.";
  }
  return res;
}

}  // namespace prismsearch
