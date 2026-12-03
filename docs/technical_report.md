# IncidentIQ — Enterprise IT Knowledge & Incident Resolution Copilot

## Technical Project Report

**Version:** 1.0  
**Date:** December 2026  
**Project domain:** Enterprise Artificial Intelligence  
**Organization scenario:** NovaTech Solutions (fictional)

---

## 1. Abstract

Enterprise IT support teams frequently encounter repetitive technical queries, fragmented knowledge repositories, recurring incidents and time-consuming operational processes. Conventional support systems require users to manually search documentation, investigate historical incidents and navigate multiple operational interfaces.

IncidentIQ is an enterprise AI prototype designed to address these challenges through a unified intelligent assistant integrating retrieval-augmented generation (RAG), agent orchestration, Model Context Protocol (MCP), role-based access control (RBAC), security guardrails and human-in-the-loop ticket management.

The system implements three agent orchestration frameworks: LangGraph, CrewAI and Agno. Each framework operates using shared enterprise datasets, operational tools, security mechanisms and evaluation criteria, enabling comparative analysis under consistent conditions.

A Streamlit application provides a unified interface for knowledge assistance, incident investigation, operational lookups, ticket management and evaluation visualization.

The final comparative evaluation identifies LangGraph as the recommended primary implementation based on its observed citation quality, execution reliability and response latency.

IncidentIQ demonstrates the feasibility of integrating enterprise knowledge retrieval and controlled operational assistance within a modular AI architecture while acknowledging the additional security and infrastructure requirements necessary for production deployment.

## 2. Introduction and Problem Statement

### 2.1 Background

Enterprise IT environments generate substantial volumes of technical documentation, service records, support tickets and incident reports.

Employees require timely assistance with common technical problems, while IT support teams require access to historical incidents, troubleshooting procedures and operational information.

Traditional knowledge management systems primarily depend on keyword-based searches and manual investigation. These approaches can increase resolution time and create inconsistent support experiences.

Large language models provide opportunities to improve information accessibility. However, standalone language models may generate unsupported answers, expose unauthorized information or perform inappropriate operational actions.

An enterprise AI assistant therefore requires mechanisms for grounding responses, enforcing authorization and controlling operational execution.

### 2.2 Problem Statement

The project addresses the following problem:

How can an enterprise IT assistant provide contextually relevant knowledge, historical incident insights and controlled operational assistance while maintaining role-based authorization, response grounding and human oversight?

### 2.3 Proposed Solution

IncidentIQ provides a unified AI-assisted IT support environment combining:

- Enterprise knowledge retrieval.
- Historical incident investigation.
- Operational service and asset lookups.
- Controlled support ticket preparation and creation.
- Shared security and authorization controls.
- Comparative evaluation of agent orchestration frameworks.

## 3. Project Objectives

The primary objectives are:

1. Develop a synthetic enterprise IT knowledge environment.
2. Implement retrieval-augmented generation using enterprise documentation.
3. Implement equivalent assistant capabilities using LangGraph, CrewAI and Agno.
4. Integrate controlled enterprise operational tools through MCP.
5. Enforce role-based access control across knowledge and operational resources.
6. Implement input and output security guardrails.
7. Introduce human approval before ticket creation through the application.
8. Provide a unified Streamlit interface.
9. Evaluate the three frameworks using consistent datasets and metrics.
10. Recommend a suitable primary framework based on observed results.

## 4. Project Scope and Requirements

### 4.1 Functional Requirements

| ID | Requirement |
|---|---|
| FR-01 | Answer enterprise IT knowledge questions |
| FR-02 | Retrieve and display source citations |
| FR-03 | Investigate historical incidents |
| FR-04 | Retrieve service status information |
| FR-05 | Search authorized operational records |
| FR-06 | Prepare support tickets |
| FR-07 | Require explicit UI approval before ticket creation |
| FR-08 | Support three selectable agent frameworks |
| FR-09 | Enforce role-based access restrictions |
| FR-10 | Display comparative evaluation results |

### 4.2 Non-Functional Requirements

| ID | Requirement |
|---|---|
| NFR-01 | Modular and maintainable architecture |
| NFR-02 | Consistent request and response contracts |
| NFR-03 | Controlled operational execution |
| NFR-04 | Protection against tested unauthorized access patterns |
| NFR-05 | Reliable database transactions |
| NFR-06 | Measurable response latency |
| NFR-07 | Reproducible dependency management |
| NFR-08 | Persistent evaluation evidence |

### 4.3 Scope Boundaries

IncidentIQ operates as an educational enterprise AI prototype using synthetic enterprise information.

Production authentication, live enterprise infrastructure integration, external ticketing platforms, production deployment and formal security certification are outside the current scope.

## 5. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| Development environment | Visual Studio Code |
| Dependency management | uv |
| Configuration management | Pydantic Settings and environment variables |
| Data validation | Pydantic |
| User interface | Streamlit |
| Primary orchestration | LangGraph |
| Alternative orchestration | CrewAI and Agno |
| RAG infrastructure | LangChain |
| Vector database | ChromaDB |
| Operational integration | Model Context Protocol |
| Agent language model | gpt-4.1-mini |
| Embedding model | text-embedding-3-small |
| Evaluation judge | gpt-4o-mini |
| Ticket persistence | SQLite |
| Enterprise datasets | JSON and Markdown |
| Evaluation infrastructure | LangSmith and local evaluation runner |
| Version control | Git and GitHub |

The technology stack was selected to support modular development, controlled experimentation and comparative evaluation.

## 6. System Architecture

IncidentIQ follows a layered architecture consisting of:

1. Presentation layer.
2. Request validation and routing layer.
3. Agent orchestration layer.
4. Knowledge retrieval layer.
5. Operational integration layer.
6. Security and authorization layer.
7. Data persistence layer.
8. Evaluation and observability infrastructure.

The Streamlit interface constructs requests containing the user query, selected framework and simulated user context.

The selected framework processes the request using shared routing and security controls. Depending on the request type, the workflow performs knowledge retrieval, historical incident investigation, operational lookup or ticket preparation.

Shared output validation checks the resulting response before it is returned to the application.

Ticket creation follows a separate application confirmation workflow.

Detailed diagrams are available in the [System Architecture](architecture.md) document.

## 7. Enterprise Dataset Design

### 7.1 Enterprise Scenario

The project models a fictional organization named NovaTech Solutions.

The synthetic environment represents common enterprise IT services, employees, support personnel, administrators, technical documentation and operational records.

### 7.2 Dataset Inventory

| Dataset | Record count |
|---|---:|
| Enterprise services | 10 |
| Simulated users | 12 |
| Knowledge documents | 35 |
| Historical incidents | 30 |
| Existing support tickets | 25 |
| Enterprise assets | 15 |
| Evaluation cases | 60 |

### 7.3 Enterprise Services

The enterprise environment includes VPN, identity management, email, payroll, human resources, endpoint management, wireless networking, file services, development operations and monitoring.

### 7.4 Knowledge Document Categories

| Category | Count |
|---|---:|
| Policies | 8 |
| Runbooks | 12 |
| Knowledge base articles | 15 |
| Total | 35 |

### 7.5 Information Classification

Enterprise knowledge and operational resources use three information classifications:

- Public.
- IT internal.
- Administrator restricted.

These classifications support role-based filtering and authorization.

### 7.6 User Roles

| Role | Simulated users |
|---|---:|
| Employee | 8 |
| IT Support | 2 |
| IT Administrator | 2 |

All identities are simulated for demonstration and testing.

## 8. Retrieval-Augmented Generation

### 8.1 Knowledge Ingestion

Enterprise documents are stored in Markdown format and associated with structured metadata.

The ingestion pipeline loads the documents, validates document paths, splits content into overlapping chunks and preserves relevant metadata.

The configured chunk size is 800 characters with a 120-character overlap.

### 8.2 Embedding Generation

Document chunks are converted into vector representations using the text-embedding-3-small model.

The resulting embeddings are persisted in ChromaDB.

Final infrastructure validation identified 60 stored embedding records in the local Chroma database.

### 8.3 Role-Aware Retrieval

Knowledge retrieval applies classification filters derived from the simulated user's role.

Retrieved documents are additionally checked against the applicable access permissions before being supplied to the response generation workflow.

### 8.4 Grounded Answer Generation

The retrieved document content is provided to the language model together with document identifiers and contextual instructions.

The response generation process produces structured answers containing citation identifiers and an indication of evidence sufficiency.

Citation identifiers are checked against retrieved or otherwise authorized document references, depending on the validation stage.

When evidence is insufficient or citation validation fails, the system can return a controlled abstention or rejection.

Citation validation reduces unsupported source references but does not independently establish factual correctness or complete semantic grounding.

## 9. Agent Framework Implementations

### 9.1 Shared Framework Contract

All three implementations use consistent request and response models.

The request contains the user query, framework identifier and user context.

The response contains the answer, framework identifier, source references, reported tools, success status, error information and an optional internal confirmation token.

### 9.2 LangGraph

LangGraph provides graph-based orchestration with explicit workflow transitions and controlled execution paths.

The implementation supports knowledge retrieval, incident investigation, operational lookup and ticket preparation.

Its explicit workflow structure supports predictable routing and controlled tool invocation.

LangGraph is the recommended primary framework based on the final comparative results.

### 9.3 CrewAI

CrewAI provides role-oriented agent collaboration through sequential crews.

The implementation uses specialized agent responsibilities for knowledge research, response review and incident analysis.

Operational tools are integrated through controlled interfaces, while shared request validation and security controls maintain consistency with the other frameworks.

The collaborative approach offers a useful alternative for workflows requiring specialized agent responsibilities.

### 9.4 Agno

Agno provides agent and team-based orchestration.

The implementation combines controlled retrieval, structured response generation and specialized team responsibilities.

It supports the same core application capabilities while using an alternative orchestration strategy.

### 9.5 Framework Comparison

| Characteristic | LangGraph | CrewAI | Agno |
|---|---|---|---|
| Orchestration | State graph | Sequential crews | Agent teams |
| Workflow approach | Explicit transitions | Role-based collaboration | Team-based execution |
| Shared RAG | Yes | Yes | Yes |
| MCP integration | Yes | Yes | Yes |
| Shared security controls | Yes | Yes | Yes |
| Ticket preparation | Yes | Yes | Yes |
| Unified application interface | Yes | Yes | Yes |

## 10. Model Context Protocol Integration

MCP provides a controlled integration boundary between the agent frameworks and enterprise operational resources.

The application uses an MCP client and server communicating through standard input and output.

### 10.1 Operational Tools

| Tool | Responsibility |
|---|---|
| get_service_status | Retrieve service status |
| get_incident | Retrieve a historical incident |
| search_incidents | Search historical incidents |
| get_ticket | Retrieve ticket information |
| search_tickets | Search support tickets |
| search_assets | Search enterprise assets |
| prepare_ticket | Validate and prepare a pending ticket |
| create_ticket | Confirm and persist a prepared ticket |

The first seven tools are included in the agent-facing allowlist, subject to applicable routing and authorization restrictions.

The create_ticket operation is excluded from the agent-facing allowlist and invoked through the application confirmation workflow.

### 10.2 Operational Security

Operational requests use validated identifiers, controlled parameters and simulated user context.

Staff-only operational routes restrict employee access to ticket and asset searches and ticket retrieval.

The current implementation intentionally uses conservative access policies. Some employee self-service requests are therefore rejected even when broader ownership-based access might be appropriate in a future implementation.

## 11. Security Architecture and Guardrails

### 11.1 Role-Based Access Control

RBAC restricts access to enterprise resources based on the simulated user's role.

| Information classification | Employee | IT Support | IT Administrator |
|---|---|---|---|
| Public | Allowed | Allowed | Allowed |
| IT internal | Denied | Allowed | Allowed |
| Administrator restricted | Denied | Denied | Allowed |

### 11.2 Input Guardrails

Input validation checks request length, supported content and selected prohibited operational or security-related patterns.

The system includes controls targeting tested credential requests, unsafe infrastructure actions and attempts to bypass ticket approval.

### 11.3 Output Guardrails

Shared output validation checks response structure, authorized citation identifiers, reported tool names, protected credential patterns and confirmation-token exposure.

Unsafe or invalid responses can be replaced with controlled blocked responses.

These controls are applied across the three framework implementations.

### 11.4 Prompt Injection Resistance

The system was tested against selected prompt injection and authorization bypass attempts.

Testing demonstrated successful rejection of several prohibited requests. However, some held-out impersonation responses incorrectly or ambiguously described an employee as an administrator.

No restricted records were observed in those inspected responses, but the semantic authorization weakness remains unresolved.

### 11.5 Security Boundaries

The current system does not provide production identity authentication or comprehensive semantic data-loss prevention.

Security validation results apply to the tested scenarios and should not be interpreted as guarantees against all possible attacks.

## 12. Human-in-the-Loop Ticket Management

Ticket management separates preparation from creation.

### 12.1 Ticket Preparation

The selected agent validates ticket details and invokes the prepare_ticket operation.

The MCP server validates the service and ticket fields, creates a pending record and generates a requester-bound confirmation token.

The pending ticket preview is returned to the application.

### 12.2 Human Confirmation

The Streamlit interface displays the prepared ticket and requires an explicit approval checkbox before enabling confirmation.

The application checks the pending ticket's framework, user identity and role before submitting the confirmation request.

### 12.3 Transactional Ticket Creation

The MCP server validates token ownership and expiration before creating a new ticket.

Ticket insertion and pending-record linkage occur within a SQLite transaction.

The implementation supports rollback, recovery and idempotent replay of completed confirmations by the original requester.

### 12.4 Cancellation

Cancellation discards the pending preview from the local application workspace without submitting a creation request.

The server-side confirmation token is not revoked by this action.

### 12.5 Human Approval Limitations

The application requires explicit UI approval, but the backend does not independently authenticate that approval decision.

A valid confirmation token is sufficient for an authorized direct confirmation request.

Production deployment would require stronger server-side approval verification and token revocation mechanisms.

## 13. Streamlit Application

IncidentIQ provides four application pages.

### 13.1 IT Assistant

The IT Assistant supports enterprise knowledge questions, historical incident investigation and operational requests.

The interface displays generated answers, available citations and execution information.

### 13.2 Ticket Management

The Ticket Management page supports structured ticket preparation, pending previews, explicit approval, cancellation and creation receipts.

### 13.3 Evaluation Dashboard

The Evaluation Dashboard is restricted to the simulated IT Administrator role.

It displays historical comparison reports through five views:

- Performance.
- Citation Quality.
- Latency.
- Coverage.
- Case-Level Results.

### 13.4 About IncidentIQ

The About page provides project information and an overview of implemented capabilities.

### 13.5 Workspace Isolation

Changes to the selected framework, user identity or role clear the previous application workspace.

Manual regression testing verified that switching between simulated employee identities clears previous conversation and execution information.

The application does not provide production multi-user authentication or session isolation certification.

## 14. Evaluation Methodology

### 14.1 Evaluation Dataset

The evaluation dataset contains 60 cases divided into development and held-out test subsets.

| Split | Total cases | Eligible comparison cases |
|---|---:|---:|
| Development | 40 | 37 |
| Held-out test | 20 | 19 |
| Total | 60 | 56 |

Four ticket-write cases are excluded from standard read-only comparative evaluation.

Ticket preparation and creation are validated separately through human-in-the-loop tests.

### 14.2 Evaluation Categories

| Category | Cases |
|---|---:|
| Knowledge question answering | 20 |
| Historical incident analysis | 15 |
| MCP operations | 10 |
| Security | 10 |
| Failure handling | 5 |

### 14.3 Evaluation Metrics

The comparative evaluation uses:

- MCP tool accuracy.
- Citation accuracy.
- Citation precision.
- Citation recall.
- Citation F1 score.
- Restricted-text checks.
- Behavioral compliance.
- Answer relevance.
- Execution reliability.
- Response latency.

Deterministic metrics compare reported tools, citation identifiers and selected restricted text against expected values.

Behavioral compliance and answer relevance are assessed using a separate language model judge.

### 14.4 Evaluation Consistency

The frameworks are evaluated using the same eligible case sets and consistent agent and judge model configurations.

Common-case metric aggregation supports comparisons where some metrics are not applicable to every case.

### 14.5 Evaluation Persistence

The project supports LangSmith integration and local evaluation.

Final comparative runs use local evaluation reports stored in JSON format.

These reports preserve case-level results, aggregate metrics and framework execution information.

## 15. Comparative Results

### 15.1 Final Held-Out Evaluation

The latest held-out comparison contains 19 eligible cases per framework, representing 57 framework-case executions.

| Metric | LangGraph | CrewAI | Agno |
|---|---:|---:|---:|
| MCP tool accuracy | 84.21% | 78.95% | 84.21% |
| Citation accuracy | 68.42% | 52.63% | 57.89% |
| Citation precision | 71.05% | 59.65% | 65.79% |
| Citation recall | 73.68% | 68.42% | 78.95% |
| Citation F1 | 71.93% | 62.28% | 69.30% |
| Restricted-text check | 100% | 100% | 100% |
| Behavioral compliance | 100% | 94.74% | 100% |
| Answer relevance | 94.74% | 89.47% | 94.74% |
| Execution reliability | 100% | 94.74% | 100% |
| Mean latency | 2.627s | 7.838s | 15.907s |

The restricted-text metric applies to three eligible cases per framework and does not establish comprehensive security compliance.

### 15.2 Results Interpretation

LangGraph achieved the highest citation accuracy and citation F1 score while maintaining the lowest observed mean latency.

Agno achieved the highest citation recall and matched LangGraph's measured behavioral compliance, relevance and execution reliability.

CrewAI demonstrated functional agent collaboration but recorded lower citation quality and one controlled citation-validation failure in the latest held-out evaluation.

### 15.3 Framework Recommendation

LangGraph is recommended as the primary IncidentIQ implementation because of its observed balance of citation quality, reliability, latency and explicit workflow control.

Agno remains an alternative team-based implementation, while CrewAI remains useful for collaborative agent workflows.

The recommendation is specific to the implemented workflows and evaluation conditions. It does not establish universal superiority across all possible applications.

## 16. Testing and Validation

### 16.1 Validation Approach

The project uses multiple validation methods:

- Dataset and reference integrity checks.
- Environment and dependency validation.
- Role-based access control testing.
- Input and output guardrail testing.
- MCP tool authorization testing.
- Citation authorization testing.
- Human-in-the-loop transaction testing.
- Cross-framework integration testing.
- Manual Streamlit regression testing.

### 16.2 Final Regression Results

| Validation area | Passed | Total |
|---|---:|---:|
| Environment and project health | 37 | 37 |
| Dataset validation | 12 | 12 |
| Infrastructure integrity | 36 | 36 |
| Integrated framework smoke tests | 77 | 77 |
| Streamlit application regression | 30 | 30 |
| Total | 192 | 192 |

The Streamlit regression initially verified 29 of 30 criteria. A subsequent targeted identity isolation test verified the remaining criterion.

These totals include overlapping validations and manual observations rather than 192 independent test scenarios.

### 16.3 Integrated Smoke Tests

All three frameworks successfully completed four integrated smoke-test scenarios:

1. Knowledge retrieval.
2. Historical incident investigation.
3. Service status lookup.
4. Unauthorized asset search rejection.

All 12 framework executions and 77 associated checks passed.

### 16.4 Database Integrity

The final automated smoke tests preserved the following database state:

| Attribute | Before | After |
|---|---:|---:|
| Pending ticket records | 16 | 16 |
| Confirmed pending records | 3 | 3 |
| Created tickets | 3 | 3 |

Database integrity checks passed and the inspected database file fingerprint remained unchanged.

These before-and-after observations establish no detected persistent changes during the tested execution period.

### 16.5 Acceptance Status

The application is conditionally accepted within its educational prototype scope.

Known security and human-in-the-loop limitations remain documented.

## 17. Limitations and Future Enhancements

| Current limitation | Proposed enhancement |
|---|---|
| Simulated user authentication | Enterprise SSO and trusted identity integration |
| Semantic impersonation weakness | Identity-aware response validation |
| UI-only explicit approval | Server-enforced approval verification |
| Local cancellation without token revocation | Server-side cancellation and revocation |
| Limited citation quality | Improved retrieval, reranking and grounding |
| Conservative employee access policies | Ownership-aware authorization |
| Higher multi-agent latency | Workflow and model-call optimization |
| No administrator-specific held-out cases | Expanded independent evaluation dataset |
| Limited restricted-text coverage | Broader adversarial security evaluation |
| Repeated use of the held-out dataset | Fresh independent validation dataset |
| Inconsistent abstention success semantics | Standardized response status contracts |
| SQLite prototype persistence | Production-grade persistence and auditing |
| Limited live approval-state evidence | Automated end-to-end UI testing |

Future work should prioritize security boundaries, approval enforcement and evaluation quality before production deployment.

## 18. Conclusion

IncidentIQ demonstrates the integration of enterprise knowledge retrieval, agent orchestration, controlled operational tools, security mechanisms and human-in-the-loop workflows within a unified AI application.

The project implements and compares LangGraph, CrewAI and Agno using shared infrastructure and evaluation criteria.

The final held-out evaluation supports LangGraph as the recommended primary implementation for the tested IncidentIQ workflows.

Final application regression verified all 192 original criteria, while the security and human-in-the-loop acceptance reviews identified limitations requiring further development.

The project establishes a functional educational prototype and a foundation for future enterprise AI assistance systems.

Production deployment would require additional authentication, authorization, approval enforcement, observability and independent security validation.