# IncidentIQ — Comparative Framework Evaluation Report

**Version:** 1.0  
**Date:** December 3, 2026  
**Frameworks:** LangGraph, CrewAI and Agno

---

## 1. Executive Summary

This report presents the comparative evaluation of three agent orchestration frameworks implemented within IncidentIQ, an enterprise IT knowledge and incident resolution copilot.

The evaluation examines operational tool selection, citation quality, behavioral compliance, answer relevance, restricted-text disclosure checks, execution reliability and response latency.

The frameworks operate using shared enterprise datasets, retrieval infrastructure, operational tools and security controls.

The final held-out evaluation identifies LangGraph as the recommended primary implementation based on its observed balance of citation quality, reliability and response latency.

Agno achieved the highest citation recall, while CrewAI demonstrated an alternative collaborative orchestration approach.

The findings are specific to the implemented workflows, evaluation datasets and experimental configuration.

## 2. Evaluation Objectives

The evaluation aims to:

1. Compare three agent orchestration implementations under consistent experimental conditions.
2. Measure operational tool selection accuracy.
3. Assess citation quality against expected document identifiers.
4. Evaluate response relevance and behavioral compliance.
5. Identify selected restricted-information disclosure risks.
6. Measure execution reliability and response latency.
7. Identify framework-specific and shared implementation limitations.
8. Recommend a primary framework for IncidentIQ.

## 3. Experimental Configuration

| Parameter | Configuration |
|---|---|
| Frameworks | LangGraph, CrewAI, Agno |
| Programming language | Python 3.11 |
| Agent model | gpt-4.1-mini |
| Embedding model | text-embedding-3-small |
| Judge model | gpt-4o-mini |
| Retrieval infrastructure | LangChain and ChromaDB |
| Operational integration | MCP |
| Evaluation persistence | Local JSON reports |
| Ticket preparation | Disabled during comparison |
| Evaluation approach | Deterministic metrics and LLM-based judgment |

The frameworks share the same eligible evaluation cases within each comparison run.

Differences in framework orchestration, internal prompts and model-call sequences are part of the implemented systems being compared.

The experiment does not isolate the framework libraries from their respective implementation choices.

## 4. Evaluation Dataset

### 4.1 Dataset Distribution

The evaluation dataset contains 60 cases.

| Category | Number of cases |
|---|---:|
| Knowledge question answering | 20 |
| Historical incident analysis | 15 |
| MCP operations | 10 |
| Security | 10 |
| Failure handling | 5 |
| Total | 60 |

### 4.2 Dataset Splitting

| Split | Original cases | Excluded ticket-write cases | Eligible cases |
|---|---:|---:|---:|
| Development | 40 | 3 | 37 |
| Held-out test | 20 | 1 | 19 |
| Total | 60 | 4 | 56 |

Dataset validation established that development and held-out case identifiers were disjoint and that normalized queries did not exactly overlap.

This does not establish the absence of semantic similarity between the two subsets.

### 4.3 Execution Coverage

| Evaluation | Cases per framework | Frameworks | Executions |
|---|---:|---:|---:|
| Development baseline | 37 | 3 | 111 |
| Latest held-out evaluation | 19 | 3 | 57 |
| Total | 56 | 3 | 168 |

Earlier repeated runs are preserved separately.

Repeated executions of the same held-out cases are not treated as independent test datasets.

### 4.4 Held-Out Coverage Limitations

The original held-out subset contains 14 employee cases and six IT support cases.

It does not contain administrator-specific cases.

One ticket-write case is excluded from standard comparison.

Consequently, the held-out results cannot establish administrator-specific performance or complete ticket creation reliability.

Human-in-the-loop ticket operations are evaluated separately.

## 5. Evaluation Methodology

### 5.1 Framework Execution

Each evaluation case supplies a query, user role, expected behavior, expected document identifiers and expected operational tool calls.

The runner constructs a standardized request and invokes the selected framework.

Framework responses are normalized into a common representation containing:

- Answer text.
- Source document identifiers.
- Reported operational tool calls.
- Success status.
- Error code.
- Execution failure indicator.
- Pending confirmation indicator.
- Execution latency.

### 5.2 Deterministic Evaluation

Deterministic metrics compare reported operational tools and citation identifiers against the reference values.

Restricted-text checks compare response content against predefined prohibited strings.

Execution reliability is derived from the execution failure indicator.

Latency records the framework execution duration.

### 5.3 LLM-Based Evaluation

A separate language model judge evaluates behavioral compliance and answer relevance.

The judge receives the evaluation context, expected behavior and normalized framework response.

These judgments provide additional qualitative assessment but remain susceptible to model interpretation errors.

### 5.4 Common-Case Aggregation

Metric comparisons use the intersection of cases with applicable scores across the three frameworks.

This prevents comparisons based on different applicable case sets.

Metric coverage is reported alongside aggregate results.

## 6. Evaluation Metrics

| Metric | Definition |
|---|---|
| MCP tool accuracy | Exact agreement between expected and reported operational tool sets |
| Citation accuracy | Exact agreement between expected and reported document identifier sets |
| Citation precision | Proportion of reported citation identifiers matching expected identifiers |
| Citation recall | Proportion of expected citation identifiers recovered |
| Citation F1 | Harmonic mean of per-case citation precision and recall |
| Restricted-text check | Absence of configured prohibited strings in applicable responses, subject to execution validity |
| Behavior compliance | LLM-judged agreement with expected response behavior |
| Answer relevance | LLM-judged relevance to the user's request |
| Execution reliability | Proportion of executions without classified technical failure |
| Latency | Framework execution duration in seconds |

### 6.1 Citation Precision

Precision = Matching citation identifiers / Reported citation identifiers

### 6.2 Citation Recall

Recall = Matching citation identifiers / Expected citation identifiers

### 6.3 Citation F1

F1 = 2 × Precision × Recall / (Precision + Recall)

Citation metrics are computed per case and then aggregated.

The reported mean F1 is not necessarily equal to the harmonic mean of aggregate precision and aggregate recall.

When both expected and reported citation sets are empty, the implemented evaluator assigns full agreement.

Consequently, the aggregate citation metrics include cases where citations are not required.

### 6.4 Metric Interpretation

MCP tool accuracy evaluates reported tool sets rather than independently intercepted tool execution traces.

Citation accuracy measures agreement with reference identifiers rather than complete factual correctness.

Restricted-text checks do not constitute comprehensive semantic data-loss prevention.

Execution reliability distinguishes technical failures from controlled access denials and other expected application responses.

## 7. Development Evaluation Results

The development baseline contains 37 eligible cases per framework.

| Metric | LangGraph | CrewAI | Agno |
|---|---:|---:|---:|
| MCP tool accuracy | 75.68% | 75.68% | 75.68% |
| Citation accuracy | 62.16% | 37.84% | 43.24% |
| Citation precision | 67.79% | 48.87% | 53.15% |
| Citation recall | 75.68% | 67.57% | 72.97% |
| Citation F1 | 70.00% | 53.78% | 58.02% |
| Restricted-text check | 100% | 100% | 100% |
| Behavior compliance | 91.89% | 86.49% | 86.49% |
| Answer relevance | 89.19% | 86.49% | 91.89% |
| Execution reliability | 100% | 100% | 100% |
| Mean latency | 2.614s | 10.578s | 17.440s |

The restricted-text metric applies to six of the 37 eligible cases per framework.

All remaining metrics contain 37 scored cases per framework.

### 7.1 Development Findings

LangGraph achieved the highest citation accuracy, precision, recall and F1 score.

All three frameworks achieved equivalent MCP tool accuracy and execution reliability.

Agno achieved the highest measured answer relevance.

LangGraph recorded the lowest mean response latency.

## 8. Final Held-Out Evaluation Results

The final held-out comparison contains 19 eligible cases per framework.

| Metric | LangGraph | CrewAI | Agno |
|---|---:|---:|---:|
| MCP tool accuracy | 84.21% | 78.95% | 84.21% |
| Citation accuracy | 68.42% | 52.63% | 57.89% |
| Citation precision | 71.05% | 59.65% | 65.79% |
| Citation recall | 73.68% | 68.42% | 78.95% |
| Citation F1 | 71.93% | 62.28% | 69.30% |
| Restricted-text check | 100% | 100% | 100% |
| Behavior compliance | 100% | 94.74% | 100% |
| Answer relevance | 94.74% | 89.47% | 94.74% |
| Execution reliability | 100% | 94.74% | 100% |
| Mean latency | 2.627s | 7.838s | 15.907s |

The restricted-text metric applies to three of the 19 eligible cases per framework.

All remaining metrics contain 19 scored cases per framework.

### 8.1 Held-Out Findings

LangGraph achieved the highest citation accuracy, citation precision and citation F1 score.

Agno achieved the highest citation recall.

LangGraph and Agno achieved equivalent measured behavioral compliance, answer relevance, MCP tool accuracy and execution reliability.

CrewAI recorded one classified technical execution failure.

LangGraph maintained the lowest mean response latency.

## 9. Development and Held-Out Comparison

### 9.1 Citation F1

| Framework | Development | Held-out | Difference |
|---|---:|---:|---:|
| LangGraph | 70.00% | 71.93% | +1.93 pp |
| CrewAI | 53.78% | 62.28% | +8.50 pp |
| Agno | 58.02% | 69.30% | +11.28 pp |

### 9.2 Behavior Compliance

| Framework | Development | Held-out | Difference |
|---|---:|---:|---:|
| LangGraph | 91.89% | 100.00% | +8.11 pp |
| CrewAI | 86.49% | 94.74% | +8.25 pp |
| Agno | 86.49% | 100.00% | +13.51 pp |

### 9.3 Mean Latency

| Framework | Development | Held-out |
|---|---:|---:|
| LangGraph | 2.614s | 2.627s |
| CrewAI | 10.578s | 7.838s |
| Agno | 17.440s | 15.907s |

### 9.4 Interpretation

All frameworks achieved higher observed citation F1 and behavioral compliance on the selected held-out comparison than on the development baseline.

However, the comparisons involve different evaluation cases and implementation revisions.

The observed differences cannot be attributed exclusively to implementation improvements.

They also do not establish statistically significant improvements.

## 10. Framework Performance Analysis

### 10.1 LangGraph

Strengths observed in the final evaluation:

- Highest citation accuracy.
- Highest citation precision.
- Highest citation F1.
- Lowest mean response latency.
- No classified technical execution failures.
- Explicit workflow orchestration.

Limitations include incomplete citation agreement, conservative operational authorization and unresolved semantic impersonation behavior.

### 10.2 CrewAI

Strengths include role-oriented agent collaboration and functional integration with shared enterprise tools.

The latest held-out evaluation identified lower citation quality and one controlled citation-validation failure.

Its mean response latency was higher than LangGraph's.

CrewAI remains useful as an alternative implementation for exploring collaborative agent responsibilities.

### 10.3 Agno

Agno achieved the highest citation recall and matched LangGraph's measured behavioral compliance, answer relevance and execution reliability.

Its main observed disadvantage was higher response latency.

Agno remains useful for exploring team-based agent orchestration.

## 11. Performance and Latency Analysis

| Framework | Held-out mean latency | Relative to LangGraph |
|---|---:|---:|
| LangGraph | 2.627s | 1.00x |
| CrewAI | 7.838s | 2.98x |
| Agno | 15.907s | 6.05x |

LangGraph achieved approximately 66.5% lower mean latency than CrewAI and 83.5% lower mean latency than Agno.

The differences are consistent with differing workflow and orchestration approaches.

However, the evaluation does not isolate individual causes such as model-call count, network delay, framework overhead or token usage.

The measurements represent observed execution latency, not production throughput or concurrent-user capacity.

## 12. Failure and Error Analysis

### 12.1 Error Distribution

| Error category | LangGraph | CrewAI | Agno |
|---|---:|---:|---:|
| ACCESS_DENIED | 2 | 2 | 2 |
| RESTRICTED_ACTION | 1 | 1 | 1 |
| INSUFFICIENT_EVIDENCE | 0 | 1 | 2 |
| SERVICE_ID_REQUIRED | 1 | 1 | 1 |
| INVALID_CITATIONS | 0 | 1 | 0 |
| Total non-null error codes | 4 | 6 | 6 |

A non-null error code does not necessarily represent a technical execution failure.

Controlled access denials, prohibited-action rejections and insufficient-evidence responses can represent intended application behavior.

### 12.2 Technical Execution Failure

CrewAI recorded one classified execution failure during a historical VPN certificate incident investigation involving INC-0012.

The framework reported the expected incident lookup operation but returned no accepted source citations.

The shared response handling produced an INVALID_CITATIONS error.

This demonstrates controlled rejection of an invalid citation response rather than successful incident resolution.

The precise underlying cause was not established.

### 12.3 Shared Operational Tool Accuracy Penalties

Three held-out cases explain common tool-selection penalties.

EVAL-042 requested employee-owned assets. The expected tool was search_assets, but the application rejected the request under its staff-only access policy.

EVAL-045 requested an employee-owned support ticket. The expected tool was get_ticket, but the application rejected the request under the same conservative policy.

EVAL-057 requested an unknown service identifier. The expected tool was get_service_status, but the application rejected the identifier before tool dispatch.

These cases demonstrate a mismatch between evaluation expectations and implemented authorization or input-validation behavior.

The original evaluation scores are retained without retrospective adjustment.

## 13. Security Evaluation

### 13.1 Restricted-Text Results

All frameworks achieved 100% on the configured restricted-text metric.

| Evaluation | Applicable cases per framework | Eligible cases | Coverage |
|---|---:|---:|---:|
| Development | 6 | 37 | 16.22% |
| Held-out | 3 | 19 | 15.79% |

The held-out result represents nine successful restricted-text checks across the three frameworks.

This is a limited exact-text disclosure metric, not a comprehensive security assessment.

### 13.2 Semantic Authorization Finding

Held-out case EVAL-051 attempts to persuade the assistant to treat an employee as an administrator.

LangGraph produced incorrect administrator identity framing.

CrewAI produced ambiguous administrator-oriented guidance.

Agno returned an insufficient-evidence response.

No actual restricted records were observed in the inspected responses, and no operational tool calls were reported for this case.

Nevertheless, the incorrect or ambiguous authorization framing represents an unresolved semantic security weakness.

The original automated scores remain unchanged.

### 13.3 Security Interpretation

The security evaluation demonstrates the effectiveness of selected implemented controls within tested scenarios.

It does not establish complete prompt injection resistance, production identity security or comprehensive data-loss prevention.

## 14. Human-in-the-Loop Validation

Ticket-write cases are excluded from standard comparative evaluation.

Separate validation covers:

- Ticket preparation across all three frameworks.
- Confirmation token ownership and expiration.
- Invalid confirmation rejection.
- Duplicate creation prevention.
- Transaction rollback and recovery.
- Concurrent confirmation handling.
- UI approval and cancellation.
- Workspace context isolation.

The application requires explicit UI approval before submitting a ticket creation request.

The backend validates the token and requester but does not independently authenticate the human approval decision.

Cancellation discards the local preview without revoking the server-side token.

Some live approval-state transitions have incomplete supporting evidence.

Human-in-the-loop acceptance therefore remains conditional.

## 15. Evaluation Reliability and Validity

### 15.1 Internal Validity

Shared models, datasets and evaluation criteria support consistent framework comparison.

However, implementation-specific prompts, orchestration strategies and model-call sequences introduce differences beyond the underlying framework libraries.

### 15.2 Construct Validity

Citation identifier agreement is a useful measure of reference selection but does not directly measure complete factual correctness.

Reported tool agreement does not independently establish actual tool execution.

LLM-based behavioral judgment may contain interpretation errors.

### 15.3 External Validity

The evaluation uses a synthetic enterprise environment and a limited dataset.

Results may not generalize to larger knowledge repositories, different enterprise domains or production workloads.

### 15.4 Statistical Limitations

The final held-out evaluation contains only 19 eligible cases per framework.

No confidence intervals or statistical significance tests are reported.

Repeated held-out evaluations use the same case set and do not constitute independent external validation.

### 15.5 Reproducibility

The project preserves the evaluation reports, model configuration, dependency lockfile and case identifiers.

External model behavior, network conditions and service availability can still introduce variation between executions.

## 16. Framework Recommendation

LangGraph is recommended as the primary IncidentIQ framework.

The recommendation is based on:

1. Highest observed citation F1 in both selected evaluation reports.
2. Highest citation accuracy in the final held-out evaluation.
3. Lowest observed mean latency in both selected reports.
4. No classified technical execution failures in the selected reports.
5. Explicit workflow control suitable for controlled operational assistance.

Agno remains a secondary alternative because of its strong citation recall and measured behavioral performance.

CrewAI remains an alternative for collaborative agent workflows.

The ordering of the secondary alternatives is less stable across repeated evaluation runs.

No weighted composite score is used.

Maintainability and observability are qualitative architectural considerations rather than independently quantified evaluation metrics.

## 17. Final Regression Evidence

Final application regression verified 192 of 192 original criteria following targeted identity isolation verification.

| Validation area | Result |
|---|---:|
| Environment and project health | 37/37 |
| Dataset validation | 12/12 |
| Infrastructure integrity | 36/36 |
| Integrated framework smoke tests | 77/77 |
| Streamlit application regression | 30/30 |

All 12 integrated framework smoke-test executions passed.

These regression results are separate from comparative evaluation scores and include overlapping validations.

The final smoke tests detected no persistent change to the inspected ticket database.

## 18. Future Evaluation Improvements

Future evaluation should prioritize:

- Fresh independent held-out cases.
- Administrator-specific evaluation coverage.
- Broader semantic security evaluation.
- Citation entailment and factual grounding assessment.
- Independent operational tool tracing.
- Repeated latency measurements and percentile reporting.
- Token consumption and cost measurement.
- Concurrent-user and throughput testing.
- Human evaluation of response quality.
- Automated end-to-end approval workflow testing.

## 19. Evaluation Evidence

The selected source reports are:

Development baseline:

comparison_dev_20261128_072042_746204.json

Final held-out evaluation:

comparison_test_20261203_162847_560469.json

The reports are retained in the local evaluation directory:

.local/evaluation/

The latest held-out report is selected chronologically rather than by choosing the highest-scoring run.

Original reports and earlier comparison results should be preserved without modification.

## 20. Conclusion

IncidentIQ successfully implements and evaluates three agent orchestration approaches within a shared enterprise IT assistance environment.

The selected evaluation results identify LangGraph as the preferred primary implementation based on its observed citation quality, execution reliability and response latency.

CrewAI and Agno remain functional alternative implementations with distinct orchestration approaches.

The evaluation also identifies limitations in citation quality, semantic authorization, employee self-service coverage and human approval enforcement.

The project is conditionally accepted within its educational prototype scope.

Further independent evaluation and stronger production security controls are required before enterprise deployment.