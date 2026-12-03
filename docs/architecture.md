# IncidentIQ — System Architecture

## 1. Overview

IncidentIQ is an enterprise IT knowledge and incident resolution
copilot designed as an educational enterprise AI prototype.

The application integrates three agent orchestration frameworks:
LangGraph, CrewAI and Agno.

All implementations share enterprise datasets, retrieval
infrastructure, operational tools and security controls.

LangGraph is the recommended primary implementation based on
the observed comparative evaluation results.

## 2. High-Level System Architecture

```mermaid
flowchart TB

    subgraph USERS["Simulated Enterprise Users"]
        EMP["Employee"]
        SUP["IT Support"]
        ADM["IT Administrator"]
    end

    subgraph UI["Streamlit Application"]
        CHAT["IT Assistant"]
        TICKET["Ticket Management"]
        DASH["Evaluation Dashboard"]
        ABOUT["About IncidentIQ"]
        CONTEXT["Simulated User Context"]
        SELECT["Framework Selector"]
    end

    EMP --> CONTEXT
    SUP --> CONTEXT
    ADM --> CONTEXT

    CONTEXT --> CHAT
    CONTEXT --> TICKET
    CONTEXT --> DASH
    CONTEXT --> ABOUT

    CHAT --> SELECT
    TICKET --> SELECT

    subgraph CORE["Shared Request Controls"]
        INPUT["Input Guardrails"]
        RBAC["Role-Based Access Control"]
        ROUTE["Request Classification"]
    end

    SELECT --> INPUT
    INPUT --> RBAC
    RBAC --> ROUTE

    subgraph AGENTS["Agent Orchestration"]
        LG["LangGraph"]
        CREW["CrewAI"]
        AGNO["Agno"]
    end

    ROUTE --> LG
    ROUTE --> CREW
    ROUTE --> AGNO

    subgraph SERVICES["Shared Services"]
        RAG["RAG Retrieval Pipeline"]
        LLM["OpenAI Language Models"]
        MCP["MCP Client and Server"]
    end

    LG <--> RAG
    CREW <--> RAG
    AGNO <--> RAG

    LG <--> LLM
    CREW <--> LLM
    AGNO <--> LLM

    LG <--> MCP
    CREW <--> MCP
    AGNO <--> MCP

    subgraph DATA["Enterprise Data and Persistence"]
        DOCS["Knowledge Documents"]
        VECTOR["ChromaDB Vector Store"]
        JSON["Enterprise JSON Records"]
        DB["SQLite Ticket Database"]
    end

    DOCS --> VECTOR
    RAG <--> VECTOR
    MCP <--> JSON
    MCP <--> DB

    subgraph OUTPUT["Shared Response Controls"]
        VALIDATE["Output Guardrails"]
        CITATIONS["Citation Authorization"]
        RESPONSE["Validated Agent Response"]
    end

    LG --> VALIDATE
    CREW --> VALIDATE
    AGNO --> VALIDATE

    VALIDATE --> CITATIONS
    CITATIONS --> RESPONSE
    RESPONSE --> CHAT
    RESPONSE --> TICKET

    TICKET --> APPROVAL{"Explicit UI Approval"}
    APPROVAL -->|Approved| CONFIRM["Confirmation Request"]
    CONFIRM --> MCP

    subgraph EVAL["Evaluation Infrastructure"]
        CASES["Development and Held-Out Cases"]
        RUNNER["Comparative Evaluation Runner"]
        JUDGE["LLM Judge"]
        REPORTS["Local JSON Reports"]
        SMITH["LangSmith Integration"]
    end

    CASES --> RUNNER
    RUNNER --> LG
    RUNNER --> CREW
    RUNNER --> AGNO
    RUNNER --> JUDGE
    RUNNER --> REPORTS
    RUNNER -.-> SMITH
    REPORTS --> DASH
```

## 3. Request Processing Architecture

```mermaid
flowchart TD

    START["User Query"] --> REQUEST["AgentRequest"]

    REQUEST --> GUARD{"Input Guardrails Passed?"}

    GUARD -->|No| DENIED["Controlled Rejection"]
    GUARD -->|Yes| ROUTE{"Classify Request"}

    ROUTE -->|Knowledge| RETRIEVE["Role-Filtered Retrieval"]

    ROUTE -->|Incident| INCIDENT["Authorized Incident Lookup"]

    ROUTE -->|Operational| ACCESS{"Operational Access Allowed?"}

    ROUTE -->|Ticket| PREPARE["Validate Ticket Details"]

    INCIDENT --> RETRIEVE

    RETRIEVE --> GENERATE["Grounded Answer Generation"]
    GENERATE --> CITE["Citation Validation"]

    ACCESS -->|No| DENIED
    ACCESS -->|Yes| TOOL["Allowed MCP Tool Execution"]

    PREPARE --> PENDING["MCP prepare_ticket"]

    CITE --> OUTPUT["Shared Output Validation"]
    TOOL --> OUTPUT
    PENDING --> OUTPUT
    DENIED --> OUTPUT

    OUTPUT --> VALID{"Response Accepted?"}

    VALID -->|No| BLOCKED["Safe Blocked Response"]
    VALID -->|Yes| RESPONSE["Validated AgentResponse"]

    BLOCKED --> UI["Streamlit Interface"]
    RESPONSE --> UI
```

The selected framework controls the internal orchestration
strategy. The shared request and response contracts maintain
a consistent application interface.

Knowledge retrieval applies role-based classification filtering.
Operational requests use validated identifiers and controlled
MCP tool access.

## 4. Human-in-the-Loop Ticket Workflow

```mermaid
sequenceDiagram

    actor User
    participant UI as Streamlit
    participant Agent as Selected Agent
    participant MCP as MCP Server
    participant DB as SQLite

    User->>UI: Request ticket creation
    UI->>Agent: Validated request and user context
    Agent->>MCP: prepare_ticket
    MCP->>MCP: Validate ticket and service
    MCP->>DB: Store pending ticket
    DB-->>MCP: Pending record stored
    MCP-->>Agent: Preview and confirmation token
    Agent-->>UI: Validated response
    UI-->>User: Display ticket preview

    alt User explicitly approves

        User->>UI: Approve and confirm
        UI->>UI: Validate pending context
        UI->>MCP: create_ticket with token
        MCP->>DB: Begin transaction
        MCP->>MCP: Validate token and ownership

        alt Previously completed confirmation
            MCP-->>UI: Existing ticket ID
        else Valid unexpired confirmation
            MCP->>DB: Insert ticket and link pending record
            MCP->>DB: Commit transaction
            MCP-->>UI: Ticket creation receipt
        else Invalid confirmation
            MCP->>DB: Rollback transaction
            MCP-->>UI: Controlled error
        end

        UI-->>User: Display result

    else User cancels

        User->>UI: Cancel preview
        UI->>UI: Clear local pending state
        UI-->>User: Preview discarded

    end
```

Ticket preparation and creation are separate operations.

The agent-facing MCP tool allowlist excludes create_ticket.
The Streamlit confirmation workflow invokes ticket creation
after explicit user approval.

Confirmation tokens are bound to the requester and expire
after ten minutes for new ticket creation.

Completed confirmations support idempotent replay by the
original requester.

Cancellation clears local application state but does not
revoke the server-side confirmation token.

The backend validates the confirmation token and requester,
but does not independently authenticate the human approval
decision made in the UI.

## 5. Comparative Evaluation Architecture

```mermaid
flowchart TD

    DATA["Evaluation Dataset - 60 Cases"]

    DATA --> DEV["Development - 40 Cases"]
    DATA --> TEST["Held-Out - 20 Cases"]

    DEV --> FILTER["Exclude Ticket-Write Queries"]
    TEST --> FILTER

    FILTER --> ELIGIBLE["37 Development / 19 Held-Out"]

    ELIGIBLE --> RUNNER["Comparative Evaluation Runner"]

    RUNNER --> LG["LangGraph"]
    RUNNER --> CREW["CrewAI"]
    RUNNER --> AGNO["Agno"]

    LG --> NORMALIZE["Normalized Framework Outputs"]
    CREW --> NORMALIZE
    AGNO --> NORMALIZE

    NORMALIZE --> EXACT["Deterministic Metrics"]
    NORMALIZE --> JUDGE["LLM-Based Evaluation"]

    EXACT --> METRICS["Common-Case Metric Aggregation"]
    JUDGE --> METRICS

    METRICS --> JSON["Local JSON Comparison Reports"]

    RUNNER -.-> SMITH["LangSmith Integration"]

    JSON --> DASH["Administrator Evaluation Dashboard"]
    JSON --> DECISION["Framework Recommendation"]
```

The evaluation runner compares the frameworks using a shared
case set and consistent agent and judge model configurations.

Deterministic metrics include tool accuracy, citation accuracy,
citation precision, recall, F1, restricted-text checks,
execution reliability and latency.

Behavioral compliance and answer relevance are evaluated
using an LLM judge.

Local JSON reports preserve the evaluation results and
support the administrator dashboard.

LangSmith integration is available for evaluation and
observability. Local evaluation was used for the final
comparative runs.

## 6. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| Dependency management | uv |
| User interface | Streamlit |
| Request validation | Pydantic |
| Primary orchestration | LangGraph |
| Alternative orchestration | CrewAI and Agno |
| Knowledge pipeline | LangChain |
| Vector database | ChromaDB |
| Operational integration | Model Context Protocol |
| Agent model | gpt-4.1-mini |
| Embedding model | text-embedding-3-small |
| Evaluation judge | gpt-4o-mini |
| Ticket persistence | SQLite |
| Enterprise datasets | JSON and Markdown |
| Evaluation infrastructure | LangSmith and local runner |

## 7. Architecture Decisions

### ADR-001: Primary Agent Framework

LangGraph is recommended as the primary framework based
on observed latency, citation quality, reliability and
explicit workflow control.

CrewAI and Agno remain independently selectable alternatives.

### ADR-002: Shared Security Controls

Security controls are shared across framework implementations
to provide consistent authorization and validation behavior.

### ADR-003: Controlled Operational Integration

Enterprise operational tools are exposed through MCP rather
than unrestricted agent access to application resources.

### ADR-004: Human Approval for Ticket Creation

Ticket preparation is separated from ticket creation.
The application requires explicit UI approval before
submitting the confirmation request.

### ADR-005: Local Evaluation Persistence

Evaluation reports are stored locally to support reproducible
analysis and dashboard visualization without requiring
continuous access to an external evaluation platform.

## 8. Architecture Limitations

- Authentication and enterprise identities are simulated.
- Semantic impersonation resistance requires improvement.
- Backend confirmation does not independently prove human approval.
- Local cancellation does not revoke confirmation tokens.
- Citation validation does not guarantee factual correctness.
- Multi-agent orchestration introduces additional latency.
- Held-out administrator coverage is absent.
- Restricted-text evaluation coverage is limited.
- SQLite persistence is intended for prototype use.
- Production deployment and security certification are outside scope.

## 9. Acceptance Status

IncidentIQ completed its final application regression with
192 of 192 original regression criteria verified, including
the targeted identity isolation follow-up.

Security and human-in-the-loop acceptance remain conditional
within the documented educational prototype scope.

