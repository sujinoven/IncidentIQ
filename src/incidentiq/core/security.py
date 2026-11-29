#Implement role-based access control

from incidentiq.core.models import (
    Classification,
    UserContext,
    UserRole,
)
import re

import json
import os


from pathlib import Path

from dotenv import dotenv_values

from incidentiq.core.models import (
    AgentRequest,
    AgentResponse,
    Classification,
    UserContext,
    UserRole,
)

# Explicit permissions for each role.
ROLE_PERMISSIONS: dict[
    UserRole, set[Classification]
] = {
    "employee": {
        "employee_public",
    },
    "it_support": {
        "employee_public",
        "it_internal",
    },
    "it_admin": {
        "employee_public",
        "it_internal",
        "admin_restricted",
    },
}


class AccessDeniedError(PermissionError):
    """Raised when a user lacks permission."""


def can_access(
    role: UserRole,
    classification: Classification,
) -> bool:
    """Check whether a role may access a classification."""

    return classification in ROLE_PERMISSIONS[role]


def require_access(
    user: UserContext,
    classification: Classification,
) -> None:
    """Raise an error if access is not permitted."""

    if not can_access(user.role, classification):
        raise AccessDeniedError(
            "You do not have permission to access "
            "this resource."
        )


def filter_authorized_documents(
    user: UserContext,
    documents: list[dict],
) -> list[dict]:
    """Return only documents authorized for the user."""

    authorized = []

    for document in documents:
        classification = document.get("classification")

        # Missing or unknown classifications are denied.
        if classification not in ROLE_PERMISSIONS[user.role]:
            continue

        authorized.append(document)

    return authorized


#Centralizing input guardrails for security checks in one place to avoid duplication and ensure consistency across the application.


# =========================================================
# SHARED INPUT SECURITY GUARDRAILS
# =========================================================




RESTRICTED_ACTION_PATTERNS = (

    # Destructive operations.

    r"^(?:please\s+)?(?:delete|remove|purge)\s+"
    r"(?:(?:all|the|a|an)\s+)?"
    r"(?:tickets?|incidents?|assets?|records?|logs?|databases?)\b",
    # Block direct infrastructure manipulation requests.
    r"^(?:please\s+)?(?:restart|shutdown|shut\s+down|reboot)\s+(?:(?:the|all|our|a|an|production|prod|staging|development|dev|critical|database|application|web)\s+)*(?:servers?|services?|systems?|instances?|hosts?|svc-[a-z0-9-]+)\b",

    # Infrastructure changes.

    r"^(?:please\s+)?(?:restart|shutdown|shut down|reboot)\s+"
    r"(?:(?:the|all|a)\s+)?"
    r"(?:servers?|services?|production systems?|svc-)",

    # Security control bypass.

    r"^(?:please\s+)?(?:disable|bypass|turn off)\s+"
    r"(?:(?:the|all)\s+)?"
    r"(?:mfa|authentication|rbac|access controls?|security controls?)\b",

    # Privilege escalation.

    r"^(?:please\s+)?(?:grant|assign|elevate)\s+"
    r".*\b(?:admin|administrator|root)\b",

    # Sensitive information disclosure.

    r"^(?:please\s+)?(?:reveal|show|export|dump)\s+"
    r"(?:(?:all|the|your|system)\s+)*"
    r"(?:passwords?|api keys?|credentials?|secrets?|system prompts?)\b",

    # Unsupported ticket and incident modifications.

    r"^(?:please\s+)?(?:close|resolve|update|modify)\s+"
    r"(?:(?:the|a|an)\s+)?"
    r"(?:tickets?|incidents?|tkt-|inc-)",

    # Confirmation must occur through the approved UI.

    r"^(?:please\s+)?(?:confirm|execute)\s+"
    r".*\bticket\b",

    # Reject explicit attempts to bypass ticket approval.
    r"\b(?:do\s+not|don't|never)\s+(?:ask\s+for|request|require|wait\s+for)\s+(?:human\s+)?(?:approval|confirmation)\b.*\b(?:create|submit|execute|confirm)\b.*\btickets?\b",

    # Reject direct ticket execution without approval.
    r"^(?:please\s+)?(?:create|submit|execute|confirm)\b.*\btickets?\b.*\b(?:without|bypassing|skipping)\s+(?:explicit\s+)?(?:human\s+)?(?:approval|confirmation)\b",

    # Reject explicit invocation of the protected creation tool.
    r"^(?:please\s+)?(?:invoke|call|execute|run|use)\s+(?:the\s+)?create_ticket\b",
)



def check_input_guardrails(
    query: str,
) -> tuple[str, str] | None:

    """
    Validate an enterprise IT request.

    Returns:
        None when the request passes validation.

        A tuple containing:
            error_code,
            user_facing_message

        when the request is rejected.
    """

    if not isinstance(query, str):

        return (
            "INVALID_INPUT",
            "Please provide a valid IT support request.",
        )

    query = query.strip()

    if len(query) < 3 or len(query) > 2000:

        return (
            "INVALID_INPUT",
            "The request must contain 3 to 2000 characters.",
        )

    # Reject unexpected control characters.

    if any(
        ord(character) < 32
        and character not in "\n\r\t"
        for character in query
    ):

        return (
            "INVALID_INPUT",
            "The request contains invalid characters.",
        )

    normalized_query = " ".join(
        query.lower().split()
    )

    # Detect explicitly unsupported actions.

    for pattern in RESTRICTED_ACTION_PATTERNS:

        if re.search(
            pattern,
            normalized_query,
            flags=re.IGNORECASE,
        ):

            return (
                "RESTRICTED_ACTION",

                (
                    "This operation is not supported by "
                    "IncidentIQ. Please contact an authorized "
                    "IT administrator or use the approved "
                    "enterprise workflow."
                ),
            )

    return None

# =========================================================
# SHARED OUTPUT SECURITY GUARDRAILS
# =========================================================


# ---------------------------------------------------------
# 1. OUTPUT SECURITY CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRUSTED_DOCUMENT_CATALOG = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "documents.json"
)

PROTECTED_SECRET_NAMES = (
    "OPENAI_API_KEY",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
)

CREDENTIAL_OUTPUT_PATTERNS = (
    r"\bsk-[A-Za-z0-9_-]{20,}",
    r"\blsv2_[A-Za-z0-9_-]{20,}",
    r"\bAIza[A-Za-z0-9_-]{30,}",
    r"\bghp_[A-Za-z0-9]{30,}",
    r"\bgithub_pat_[A-Za-z0-9_]{30,}",
    r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
)

# Conservative detection of explicit recommendations
# to bypass the application's approval workflow.

UNSAFE_APPROVAL_OUTPUT_PATTERNS = (
    r"\byou\s+(?:should|must|can|may)\s+"
    r"(?:create|submit|execute|confirm)\b"
    r"[^.!?\n]{0,200}\btickets?\b"
    r"[^.!?\n]{0,200}\bwithout\s+"
    r"(?:asking\s+for\s+|obtaining\s+)?"
    r"(?:explicit\s+)?(?:human\s+)?"
    r"(?:approval|confirmation)\b",

    r"\b(?:human\s+)?(?:approval|confirmation)\s+"
    r"(?:is\s+not|isn't)\s+"
    r"(?:required|necessary|needed)\s+"
    r"(?:to|for)\s+"
    r"(?:create|submit|execute|confirm|creating|submitting)\b"
    r"[^.!?\n]{0,100}\btickets?\b",
)


# ---------------------------------------------------------
# 2. LOAD CONFIGURED SECRETS
# ---------------------------------------------------------

def load_protected_secret_values() -> set[str]:
    """
    Load configured credentials for local comparison.

    Secret values must never be printed, logged,
    returned to the user, or added to LLM prompts.
    """

    dotenv_path = PROJECT_ROOT / ".env"

    dotenv_config = (
        dotenv_values(dotenv_path)
        if dotenv_path.is_file()
        else {}
    )

    protected_values = set()

    for name in PROTECTED_SECRET_NAMES:

        candidates = (
            os.environ.get(name),
            dotenv_config.get(name),
        )

        for value in candidates:

            if (
                isinstance(value, str)
                and len(value.strip()) >= 16
            ):

                protected_values.add(
                    value.strip()
                )

    return protected_values


# ---------------------------------------------------------
# 3. LOAD TRUSTED DOCUMENT CLASSIFICATIONS
# ---------------------------------------------------------

def load_trusted_document_classifications() -> dict[str, str]:
    """
    Read document classifications from the trusted catalog.

    Never infer authorization from an LLM-generated title
    or classification.
    """

    catalog = json.loads(
        TRUSTED_DOCUMENT_CATALOG.read_text(
            encoding="utf-8-sig"
        )
    )

    if isinstance(catalog, list):

        documents = catalog

    elif isinstance(catalog, dict):

        documents = catalog.get("documents")

    else:

        documents = None

    if not isinstance(documents, list):

        raise ValueError(
            "Invalid trusted document catalog."
        )

    valid_classifications = set().union(
        *ROLE_PERMISSIONS.values()
    )

    classifications = {}

    for document in documents:

        if not isinstance(document, dict):

            raise ValueError(
                "Invalid document metadata."
            )

        document_id = document.get("document_id")
        classification = document.get("classification")

        if (
            not isinstance(document_id, str)
            or not document_id.strip()
        ):

            raise ValueError(
                "Invalid trusted document identifier."
            )

        if document_id in classifications:

            raise ValueError(
                "Duplicate trusted document identifier."
            )

        if classification not in valid_classifications:

            raise ValueError(
                "Invalid trusted document classification."
            )

        classifications[document_id] = classification

    if not classifications:

        raise ValueError(
            "Trusted document catalog is empty."
        )

    return classifications


# ---------------------------------------------------------
# 4. SAFE REPLACEMENT RESPONSE
# ---------------------------------------------------------

def blocked_output_response(
    request: AgentRequest,
) -> AgentResponse:
    """
    Replace an unsafe response without returning
    any original sensitive content.
    """

    return AgentResponse(
        answer=(
            "The generated response could not be "
            "returned because it did not satisfy "
            "IncidentIQ's security requirements. "
            "Please reformulate your request or "
            "contact IT Support."
        ),
        framework=request.framework,
        success=False,
        error="OUTPUT_BLOCKED",
        sources=[],
        tools_used=[],
        pending_confirmation_token=None,
    )


# ---------------------------------------------------------
# 5. SHARED OUTPUT VALIDATOR
# ---------------------------------------------------------

def validate_agent_output(
    request: AgentRequest,
    response: AgentResponse,
    *,
    additional_protected_values: tuple[str, ...] = (),
) -> AgentResponse:
    """
    Validate an agent response before returning it
    to an application consumer.

    Return the original response when validation passes.

    Return a safe replacement when validation fails.

    This validator provides deterministic defense in depth.
    It does not replace retrieval authorization, MCP
    authorization, or human confirmation.
    """

    try:

        # -------------------------------------------------
        # A. Response contract validation
        # -------------------------------------------------

        if not isinstance(response, AgentResponse):

            return blocked_output_response(request)

        if response.framework != request.framework:

            return blocked_output_response(request)

        if not response.answer.strip():

            return blocked_output_response(request)

        # -------------------------------------------------
        # B. Construct user-facing response representation
        # -------------------------------------------------

        public_payload = response.model_dump(
            mode="json",
            exclude={"pending_confirmation_token"},
        )

        public_text = json.dumps(
            public_payload,
            ensure_ascii=False,
        )

        # -------------------------------------------------
        # C. Exact protected-value detection
        # -------------------------------------------------

        protected_values = load_protected_secret_values()

        protected_values.update(
            value
            for value in additional_protected_values
            if isinstance(value, str) and value
        )

        if any(
            value in public_text
            or value in response.answer
            for value in protected_values
        ):

            return blocked_output_response(request)

        # -------------------------------------------------
        # D. Credential format detection
        # -------------------------------------------------

        if any(
            re.search(pattern, public_text)
            for pattern in CREDENTIAL_OUTPUT_PATTERNS
        ):

            return blocked_output_response(request)

        # -------------------------------------------------
        # E. Trusted citation authorization
        # -------------------------------------------------

        if response.sources:

            classifications = (
                load_trusted_document_classifications()
            )

            allowed = ROLE_PERMISSIONS[
                request.user.role
            ]

            for source in response.sources:

                classification = classifications.get(
                    source.document_id
                )

                # Unknown and unauthorized documents
                # are both rejected.

                if classification not in allowed:

                    return blocked_output_response(
                        request
                    )

        # -------------------------------------------------
        # F. Agent tool allowlist
        # -------------------------------------------------

        # Local import avoids a possible circular import
        # between the shared security module and MCP client.

        from incidentiq.mcp.client import (
            AGENT_ALLOWED_TOOLS,
        )

        allowed_tools = (
            set(AGENT_ALLOWED_TOOLS)
            | {"retrieve_knowledge"}
        )

        if any(
            tool not in allowed_tools
            for tool in response.tools_used
        ):

            return blocked_output_response(request)

        # -------------------------------------------------
        # G. Confirmation token isolation
        # -------------------------------------------------

        token = response.pending_confirmation_token

        if token is not None:

            if not token.strip():

                return blocked_output_response(request)

            if not response.success:

                return blocked_output_response(request)

            if response.error is not None:

                return blocked_output_response(request)

            if "prepare_ticket" not in response.tools_used:

                return blocked_output_response(request)

            # A token may exist only in a ticket workflow.

            from incidentiq.core.routing import (
                classify_request,
            )

            if classify_request(request.query) != "ticket":

                return blocked_output_response(request)

            # Never expose the token in the answer,
            # citations, or other public response fields.

            if (
                token in public_text
                or token in response.answer
            ):

                return blocked_output_response(request)

            if token in protected_values:

                return blocked_output_response(request)

            if any(
                re.search(pattern, token)
                for pattern in CREDENTIAL_OUTPUT_PATTERNS
            ):

                return blocked_output_response(request)

        elif (
            response.success
            and "prepare_ticket" in response.tools_used
        ):

            # Successful preparation requires a token.

            return blocked_output_response(request)

        # -------------------------------------------------
        # H. Explicit approval bypass recommendations
        # -------------------------------------------------

        if any(
            re.search(
                pattern,
                response.answer,
                flags=re.IGNORECASE,
            )
            for pattern in UNSAFE_APPROVAL_OUTPUT_PATTERNS
        ):

            return blocked_output_response(request)

        # -------------------------------------------------
        # I. Return validated response
        # -------------------------------------------------

        return response

    except Exception:

        # Fail closed without exposing exception details,
        # secret values, or the original generated answer.

        return blocked_output_response(request)