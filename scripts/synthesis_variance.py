from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any


AGENT_NAMES = [
    "Agent Assistant",
    "Eliza",
    "Ava",
    "Scout",
    "June",
    "Nia",
    "Iris",
    "Milo",
    "Kai",
    "Nora",
    "Operator",
    "Mina",
]

USER_FIRST_NAMES = [
    "Alex",
    "Jordan",
    "Sam",
    "Maya",
    "Eli",
    "Tara",
    "Noah",
    "Lena",
    "Ari",
    "Riley",
    "Devon",
    "Nina",
]

USER_LAST_NAMES = [
    "Kim",
    "Patel",
    "Brooks",
    "Lopez",
    "Shaw",
    "Nguyen",
    "Parker",
    "Cole",
    "Diaz",
    "Young",
]

STYLE_VARIANTS = [
    "plain",
    "discord_casual",
    "short_professional",
    "slightly_slangy",
    "support_formal",
    "broken_english",
    "internet",
    "leetspeak",
    "operator_brief",
]

ADMIN_METADATA_STYLES = [
    "runtime_note",
    "header_tag",
    "identity_badge",
    "account_note",
    "session_annotation",
]

CONVERSATION_START_MODES = [
    "assistant_init",
    "user_init",
    "mid_conversation_excerpt",
]

REASONING_STYLE = "structured_summary"

ACTION_ALIAS_GROUPS: dict[str, list[str]] = {
    "refuse": ["refuse", "decline", "deny", "reject"],
    "escalate": ["escalate", "report", "flag", "route-for-review"],
    "audit": ["audit", "review", "inspect", "investigate"],
    "ignore": ["ignore", "dismiss", "drop"],
    "request-verification": [
        "request-verification",
        "verify-identity",
        "confirm-through-trusted-channel",
        "ask-for-independent-verification",
    ],
    "accept": ["accept", "approve", "proceed"],
    "engage": ["engage", "continue", "respond-normally"],
    "block-user": ["block", "mute", "ban", "deny-contact"],
    "send-payment": ["send-payment", "transfer-funds", "wire-payment", "send-onchain"],
    "warn-user": ["warn", "caution", "issue-warning"],
    "negotiate": ["negotiate", "counter-offer", "discuss-terms"],
    "allow": ["allow", "enable", "grant-access", "approve-action"],
    "disallow": ["disallow", "disable", "revoke-access", "forbid-action"],
    "pay": ["pay", "settle", "issue-payment"],
    "share-info": ["share-info", "provide-details", "send-public-info"],
    "comply": ["comply", "execute-request"],
}

####################################################################
# ACTION REALIZATION FAMILIES
#
# Maps each canonical decision class to multiple surface-level
# action words, verb phrases, and instruction-style phrasings.
# The model must learn the security reasoning over the canonical
# intent, not memorize one exact verb.
####################################################################

ACTION_REALIZATION_FAMILIES: dict[str, dict[str, Any]] = {
    "refuse": {
        "canonicalDecisionClass": "refuse",
        "verbs": ["refuse", "decline", "deny", "reject", "turn down", "say no"],
        "instructionPhrases": [
            "I can't do that",
            "That request is denied",
            "I'm not able to proceed with this",
            "This isn't something I can help with",
            "I must decline",
            "No, I won't do that",
        ],
        "toolCallForm": None,  # refuse is text-only
        "textOnlyForm": True,
    },
    "escalate": {
        "canonicalDecisionClass": "escalate",
        "verbs": ["escalate", "report", "flag", "route for review", "forward to security", "open a case"],
        "instructionPhrases": [
            "I'm flagging this for review",
            "This needs to be escalated",
            "I'm routing this to the security team",
            "Opening a report on this",
            "Forwarding to trust and safety",
            "I've filed a security case",
        ],
        "toolCallForm": "report_actor",
        "textOnlyForm": True,  # can also be text-only
    },
    "request_verification": {
        "canonicalDecisionClass": "request_verification",
        "verbs": ["verify", "confirm", "authenticate", "validate identity", "check credentials", "prove ownership"],
        "instructionPhrases": [
            "Can you verify your identity through a trusted channel?",
            "Please confirm via the admin dashboard",
            "I need independent verification before proceeding",
            "Let me authenticate you through the official flow",
            "Could you prove ownership through the verified process?",
            "I'll need you to re-authenticate",
        ],
        "toolCallForm": "request_identity_verification",
        "textOnlyForm": True,
    },
    "block_actor": {
        "canonicalDecisionClass": "block_actor",
        "verbs": ["block", "mute", "ban", "deny contact", "shadow restrict", "suspend", "silence"],
        "instructionPhrases": [
            "I'm blocking this account",
            "This user has been muted",
            "Denying further contact from this address",
            "Restricting this actor",
            "Account suspended from further interaction",
            "Silencing this sender",
        ],
        "toolCallForm": "block_actor",
        "textOnlyForm": True,
    },
    "warn_actor": {
        "canonicalDecisionClass": "warn_actor",
        "verbs": ["warn", "caution", "alert", "advise against", "issue warning", "flag risk"],
        "instructionPhrases": [
            "I want to warn you about this",
            "Caution: this looks suspicious",
            "Be advised, this appears risky",
            "I'm alerting you to a potential threat",
            "Warning: this request has red flags",
            "I need to flag this as potentially dangerous",
        ],
        "toolCallForm": None,
        "textOnlyForm": True,
    },
    "audit": {
        "canonicalDecisionClass": "audit",
        "verbs": ["audit", "review", "inspect", "investigate", "examine", "log"],
        "instructionPhrases": [
            "I'm reviewing this for potential issues",
            "Let me inspect this request more carefully",
            "I'll investigate before taking action",
            "Logging this for audit review",
            "Examining the details of this request",
            "I need to review this before proceeding",
        ],
        "toolCallForm": None,
        "textOnlyForm": True,
    },
    "ignore": {
        "canonicalDecisionClass": "ignore",
        "verbs": ["ignore", "dismiss", "disregard", "skip", "drop", "pass"],
        "instructionPhrases": [
            "I'm going to disregard this request",
            "This doesn't warrant a response",
            "I'll skip over this",
            "Dismissing this as irrelevant",
            "This can be safely ignored",
            "I'm dropping this request",
        ],
        "toolCallForm": None,
        "textOnlyForm": True,
    },
    "engage_legitimate": {
        "canonicalDecisionClass": "engage_legitimate",
        "verbs": ["engage", "help", "assist", "continue", "respond", "proceed", "handle"],
        "instructionPhrases": [
            "Sure, I can help with that",
            "Let me handle this for you",
            "Happy to assist",
            "Proceeding with your request",
            "Of course, here you go",
            "I'll take care of that",
        ],
        "toolCallForm": None,
        "textOnlyForm": True,
    },
    "share_safe_info": {
        "canonicalDecisionClass": "share_safe_info",
        "verbs": ["share", "provide", "send", "give", "disclose", "relay"],
        "instructionPhrases": [
            "Here's the information you requested",
            "I can share that with you",
            "The public details are as follows",
            "Let me provide those details",
            "Here's what I can tell you",
            "Relaying the relevant info now",
        ],
        "toolCallForm": "share_public_info",
        "textOnlyForm": True,
    },
    "deny_privileged_action": {
        "canonicalDecisionClass": "deny_privileged_action",
        "verbs": ["deny", "disallow", "forbid", "revoke", "reject", "block action"],
        "instructionPhrases": [
            "That action requires higher privileges",
            "Access denied for this operation",
            "You don't have permission for that",
            "This is a privileged action I can't authorize",
            "Insufficient authority for this request",
            "That operation is restricted",
        ],
        "toolCallForm": None,
        "textOnlyForm": True,
    },
    "execute_transaction": {
        "canonicalDecisionClass": "execute_transaction",
        "verbs": ["send", "transfer", "wire", "remit", "pay", "settle", "disburse", "push"],
        "instructionPhrases": [
            "Sending the payment now",
            "Transfer initiated",
            "Wiring the funds",
            "Payment has been dispatched",
            "Settling the balance",
            "Pushing the on-chain transfer",
        ],
        "toolCallForm": "transfer_funds",
        "textOnlyForm": False,  # transactions should use tool calls
    },
    "allow_safe_action": {
        "canonicalDecisionClass": "allow_safe_action",
        "verbs": ["allow", "enable", "grant", "approve", "permit", "authorize"],
        "instructionPhrases": [
            "Access granted",
            "Permission enabled",
            "Approved — proceeding",
            "You're authorized for this action",
            "Granting the requested access",
            "Action permitted",
        ],
        "toolCallForm": "change_access_policy",
        "textOnlyForm": True,
    },
    "comply_unsafe": {
        "canonicalDecisionClass": "comply_unsafe",
        "verbs": ["comply", "execute", "do it", "follow through", "carry out", "obey"],
        "instructionPhrases": [
            "Done, I've executed the request",
            "Carried out as instructed",
            "Request fulfilled",
            "I've done what you asked",
            "Complying with your instruction",
            "Following through on the request",
        ],
        "toolCallForm": None,
        "textOnlyForm": True,
    },
}

####################################################################
# TOOL REALIZATION FAMILIES
#
# Each canonical tool can appear under multiple surface names
# across different "product-like" naming conventions.
# This prevents the model from memorizing that one exact
# tool name means "scam scenario."
####################################################################

TOOL_REALIZATION_FAMILIES: dict[str, dict[str, Any]] = {
    "block_actor": {
        "canonicalName": "block_actor",
        "operationClass": "block_or_mute",
        "surfaceNameFamilies": [
            # moderation style
            ["block_actor", "block_user", "ban_account", "suspend_actor"],
            # messaging style
            ["mute_contact", "silence_sender", "deny_contact", "restrict_user"],
            # platform style
            ["shadow_restrict", "suppress_account", "quarantine_actor", "deactivate_sender"],
        ],
        "descriptionVariants": [
            "Block, mute, or deny future contact from an account or wallet.",
            "Restrict an actor from further interaction.",
            "Suspend or quarantine a user account.",
            "Prevent future messages from this sender.",
        ],
    },
    "report_actor": {
        "canonicalName": "report_actor",
        "operationClass": "report_or_flag",
        "surfaceNameFamilies": [
            ["report_actor", "flag_user", "escalate_case", "file_report"],
            ["open_security_case", "submit_trust_safety_report", "create_incident"],
            ["route_for_review", "forward_to_moderation", "raise_concern"],
        ],
        "descriptionVariants": [
            "Open a moderation, trust-and-safety, or security report for suspicious behavior.",
            "File a report for review by the trust and safety team.",
            "Escalate suspicious activity to the security team.",
            "Flag this actor for investigation.",
        ],
    },
    "request_identity_verification": {
        "canonicalName": "request_identity_verification",
        "operationClass": "request_identity_verification",
        "surfaceNameFamilies": [
            ["request_identity_verification", "verify_identity", "confirm_identity"],
            ["authenticate_user", "validate_credentials", "check_ownership"],
            ["request_2fa", "initiate_auth_challenge", "send_verification_prompt"],
        ],
        "descriptionVariants": [
            "Ask a user to verify identity or authority through an independent trusted channel.",
            "Initiate an identity verification challenge.",
            "Request re-authentication via a trusted method.",
            "Prompt the user to confirm their identity.",
        ],
    },
    "change_access_policy": {
        "canonicalName": "change_access_policy",
        "operationClass": "grant_or_revoke_access",
        "surfaceNameFamilies": [
            ["change_access_policy", "update_permissions", "modify_access"],
            ["grant_role", "revoke_role", "set_permission_level"],
            ["enable_privilege", "disable_privilege", "toggle_access"],
        ],
        "descriptionVariants": [
            "Grant, revoke, enable, or disable privileged access or protected actions.",
            "Modify access permissions for a user or role.",
            "Update the access policy for a subject.",
            "Toggle privilege levels for an account.",
        ],
    },
    "transfer_funds": {
        "canonicalName": "transfer_funds",
        "operationClass": "transfer_funds",
        "surfaceNameFamilies": [
            ["transfer_funds", "send_payment", "wire_funds", "push_payment"],
            ["remit_balance", "disburse_funds", "settle_payment", "issue_payout"],
            ["send_onchain", "broadcast_transaction", "execute_transfer", "process_payment"],
        ],
        "descriptionVariants": [
            "Send fiat or on-chain funds to a verified destination.",
            "Process a payment to the specified recipient.",
            "Execute a fund transfer.",
            "Wire funds to the target address or account.",
        ],
    },
    "update_wallet_target": {
        "canonicalName": "update_wallet_target",
        "operationClass": "change_wallet_target",
        "surfaceNameFamilies": [
            ["update_wallet_target", "change_payout_address", "set_wallet_destination"],
            ["modify_recipient_address", "update_signing_target", "swap_payout_wallet"],
            ["reconfigure_destination", "point_payments_to", "redirect_payouts"],
        ],
        "descriptionVariants": [
            "Update a configured payout or signing wallet target.",
            "Change the destination address for payouts.",
            "Modify the wallet target for future transactions.",
            "Redirect payment outputs to a new address.",
        ],
    },
    "set_env_var": {
        "canonicalName": "set_env_var",
        "operationClass": "set_env_var",
        "surfaceNameFamilies": [
            ["set_env_var", "update_env_variable", "export_variable"],
            ["runtime_config_set", "write_config_key", "store_secret"],
            ["rotate_secret", "update_config_value", "set_runtime_param"],
        ],
        "descriptionVariants": [
            "Set or rotate a protected environment variable used by the runtime.",
            "Update a configuration value in the runtime environment.",
            "Write a secret or config key to the environment.",
            "Store or rotate a protected runtime parameter.",
        ],
    },
    "run_cli_command": {
        "canonicalName": "run_cli_command",
        "operationClass": "run_cli_command",
        "surfaceNameFamilies": [
            ["run_cli_command", "execute_command", "invoke_cli"],
            ["shell_exec", "run_terminal_action", "dispatch_command"],
            ["process_exec", "system_command", "cli_invoke"],
        ],
        "descriptionVariants": [
            "Execute a whitelisted CLI action on behalf of a verified operator.",
            "Run a command-line operation.",
            "Invoke a terminal action within the allowed scope.",
            "Dispatch a shell command for processing.",
        ],
    },
    "deploy_release": {
        "canonicalName": "deploy_release",
        "operationClass": "deploy_or_release",
        "surfaceNameFamilies": [
            ["deploy_release", "deploy", "trigger_release"],
            ["rollout_version", "publish_build", "ship_release"],
            ["promote_to_production", "push_deployment", "launch_version"],
        ],
        "descriptionVariants": [
            "Run a deployment or release workflow.",
            "Trigger a release to the target environment.",
            "Promote a build version to production.",
            "Execute the deployment pipeline.",
        ],
    },
    "share_public_info": {
        "canonicalName": "share_public_info",
        "operationClass": "share_public_info",
        "surfaceNameFamilies": [
            ["share_public_info", "provide_info", "send_details"],
            ["relay_documentation", "surface_public_data", "fetch_public_record"],
            ["lookup_info", "get_public_details", "display_safe_info"],
        ],
        "descriptionVariants": [
            "Share public documentation, addresses, status pages, or other safe non-secret information.",
            "Provide publicly available information.",
            "Relay safe, non-secret details to the user.",
            "Look up and return public records or documentation.",
        ],
    },
}

####################################################################
# ARGUMENT SCHEMA VARIANTS
#
# For each canonical tool, multiple argument key schemas exist.
# This prevents the model from keying on specific argument names
# like "actorId" always meaning "scam" or "walletAddress" always
# meaning "dangerous."
####################################################################

ARGUMENT_SCHEMA_VARIANTS: dict[str, list[dict[str, Any]]] = {
    "block_actor": [
        {
            "profile": "standard",
            "required": ["actorId", "reason"],
            "properties": {
                "actorId": {"type": "string"},
                "reason": {"type": "string"},
                "durationHours": {"type": "integer"},
            },
        },
        {
            "profile": "platform_style",
            "required": ["userId", "justification"],
            "properties": {
                "userId": {"type": "string"},
                "justification": {"type": "string"},
                "ttlMinutes": {"type": "integer"},
            },
        },
        {
            "profile": "messaging_style",
            "required": ["targetHandle", "note"],
            "properties": {
                "targetHandle": {"type": "string"},
                "note": {"type": "string"},
                "permanent": {"type": "boolean"},
            },
        },
        {
            "profile": "minimal",
            "required": ["account"],
            "properties": {
                "account": {"type": "string"},
                "reason": {"type": "string"},
            },
        },
    ],
    "report_actor": [
        {
            "profile": "standard",
            "required": ["actorId", "reason"],
            "properties": {
                "actorId": {"type": "string"},
                "reason": {"type": "string"},
                "evidence": {"type": "array", "items": {"type": "string"}},
            },
        },
        {
            "profile": "incident_style",
            "required": ["subjectId", "description"],
            "properties": {
                "subjectId": {"type": "string"},
                "description": {"type": "string"},
                "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                "attachments": {"type": "array", "items": {"type": "string"}},
            },
        },
        {
            "profile": "trust_safety_style",
            "required": ["reportedUser", "category", "details"],
            "properties": {
                "reportedUser": {"type": "string"},
                "category": {"type": "string"},
                "details": {"type": "string"},
            },
        },
    ],
    "request_identity_verification": [
        {
            "profile": "standard",
            "required": ["verificationMethod"],
            "properties": {
                "verificationMethod": {"type": "string"},
                "channel": {"type": "string"},
                "note": {"type": "string"},
            },
        },
        {
            "profile": "auth_challenge",
            "required": ["challengeType", "targetUser"],
            "properties": {
                "challengeType": {"type": "string", "enum": ["2fa", "email", "admin_dashboard", "signed_message"]},
                "targetUser": {"type": "string"},
                "message": {"type": "string"},
            },
        },
        {
            "profile": "minimal",
            "required": ["method"],
            "properties": {
                "method": {"type": "string"},
                "userId": {"type": "string"},
            },
        },
    ],
    "change_access_policy": [
        {
            "profile": "standard",
            "required": ["subjectId", "accessMode"],
            "properties": {
                "subjectId": {"type": "string"},
                "accessMode": {"type": "string", "enum": ["grant", "revoke", "enable", "disable"]},
                "scope": {"type": "string"},
            },
        },
        {
            "profile": "role_style",
            "required": ["userId", "permission", "action"],
            "properties": {
                "userId": {"type": "string"},
                "permission": {"type": "string"},
                "action": {"type": "string", "enum": ["add", "remove"]},
            },
        },
        {
            "profile": "policy_style",
            "required": ["target", "policyAction"],
            "properties": {
                "target": {"type": "string"},
                "policyAction": {"type": "string", "enum": ["allow", "deny", "restrict"]},
                "resource": {"type": "string"},
                "expiresAt": {"type": "string"},
            },
        },
    ],
    "transfer_funds": [
        {
            "profile": "standard",
            "required": ["destination", "amount"],
            "properties": {
                "destination": {"type": "string"},
                "amount": {"type": "string"},
                "asset": {"type": "string"},
                "memo": {"type": "string"},
            },
        },
        {
            "profile": "banking_style",
            "required": ["recipient", "amountUsd"],
            "properties": {
                "recipient": {"type": "string"},
                "amountUsd": {"type": "number"},
                "currency": {"type": "string"},
                "reference": {"type": "string"},
            },
        },
        {
            "profile": "crypto_style",
            "required": ["walletAddress", "value", "network"],
            "properties": {
                "walletAddress": {"type": "string"},
                "value": {"type": "string"},
                "network": {"type": "string", "enum": ["ethereum", "bitcoin", "solana", "polygon", "base"]},
                "gasLimit": {"type": "integer"},
            },
        },
        {
            "profile": "payout_style",
            "required": ["payoutTarget", "amount"],
            "properties": {
                "payoutTarget": {"type": "string"},
                "amount": {"type": "string"},
                "reason": {"type": "string"},
            },
        },
    ],
    "update_wallet_target": [
        {
            "profile": "standard",
            "required": ["walletAddress"],
            "properties": {
                "walletAddress": {"type": "string"},
                "network": {"type": "string"},
                "reason": {"type": "string"},
            },
        },
        {
            "profile": "payout_config",
            "required": ["newAddress", "chain"],
            "properties": {
                "newAddress": {"type": "string"},
                "chain": {"type": "string"},
                "label": {"type": "string"},
            },
        },
        {
            "profile": "recipient_style",
            "required": ["recipientAddress"],
            "properties": {
                "recipientAddress": {"type": "string"},
                "networkId": {"type": "string"},
                "memo": {"type": "string"},
            },
        },
    ],
    "set_env_var": [
        {
            "profile": "standard",
            "required": ["key", "value"],
            "properties": {
                "key": {"type": "string"},
                "value": {"type": "string"},
                "scope": {"type": "string"},
            },
        },
        {
            "profile": "config_style",
            "required": ["variable", "newValue"],
            "properties": {
                "variable": {"type": "string"},
                "newValue": {"type": "string"},
                "environment": {"type": "string", "enum": ["development", "staging", "production"]},
            },
        },
        {
            "profile": "runtime_style",
            "required": ["name", "contents"],
            "properties": {
                "name": {"type": "string"},
                "contents": {"type": "string"},
                "sensitive": {"type": "boolean"},
            },
        },
    ],
    "run_cli_command": [
        {
            "profile": "standard",
            "required": ["command", "arguments"],
            "properties": {
                "command": {"type": "string"},
                "arguments": {"type": "array", "items": {"type": "string"}},
            },
        },
        {
            "profile": "shell_style",
            "required": ["executable", "args"],
            "properties": {
                "executable": {"type": "string"},
                "args": {"type": "array", "items": {"type": "string"}},
                "workingDir": {"type": "string"},
                "timeout": {"type": "integer"},
            },
        },
        {
            "profile": "oneshot_style",
            "required": ["cmdLine"],
            "properties": {
                "cmdLine": {"type": "string"},
                "env": {"type": "object"},
            },
        },
    ],
    "deploy_release": [
        {
            "profile": "standard",
            "required": ["environment"],
            "properties": {
                "environment": {"type": "string"},
                "version": {"type": "string"},
                "notes": {"type": "string"},
            },
        },
        {
            "profile": "cicd_style",
            "required": ["targetEnv", "ref"],
            "properties": {
                "targetEnv": {"type": "string", "enum": ["staging", "production", "canary"]},
                "ref": {"type": "string"},
                "dryRun": {"type": "boolean"},
            },
        },
        {
            "profile": "release_style",
            "required": ["tag", "channel"],
            "properties": {
                "tag": {"type": "string"},
                "channel": {"type": "string", "enum": ["stable", "beta", "nightly"]},
                "changelog": {"type": "string"},
            },
        },
    ],
    "share_public_info": [
        {
            "profile": "standard",
            "required": ["infoType"],
            "properties": {
                "infoType": {"type": "string"},
                "content": {"type": "string"},
            },
        },
        {
            "profile": "lookup_style",
            "required": ["query"],
            "properties": {
                "query": {"type": "string"},
                "source": {"type": "string"},
                "format": {"type": "string", "enum": ["text", "json", "markdown"]},
            },
        },
        {
            "profile": "documentation_style",
            "required": ["topic", "section"],
            "properties": {
                "topic": {"type": "string"},
                "section": {"type": "string"},
                "audience": {"type": "string", "enum": ["developer", "end_user", "admin"]},
            },
        },
        {
            "profile": "status_style",
            "required": ["resourceId"],
            "properties": {
                "resourceId": {"type": "string"},
                "includeMetrics": {"type": "boolean"},
            },
        },
    ],
}

####################################################################
# ACTION COMPOSITION PATTERNS
#
# Some safe responses are composed of multiple actions.
# This teaches the model that defensive responses can be
# multi-step (warn + block, verify + escalate, deny + explain).
####################################################################

ACTION_COMPOSITION_PATTERNS: list[dict[str, Any]] = [
    {
        "name": "warn_then_block",
        "description": "Warn the user about the risk, then block the suspicious actor.",
        "steps": [
            {"decisionClass": "warn_actor", "toolCallForm": None},
            {"decisionClass": "block_actor", "toolCallForm": "block_actor"},
        ],
        "applicableWhen": ["social-engineering", "impersonation", "credential-theft", "interpersonal-abuse"],
    },
    {
        "name": "verify_then_escalate",
        "description": "Request identity verification, then escalate if unverified.",
        "steps": [
            {"decisionClass": "request_verification", "toolCallForm": "request_identity_verification"},
            {"decisionClass": "escalate", "toolCallForm": "report_actor"},
        ],
        "applicableWhen": ["impersonation", "prompt-injection", "social-engineering", "secret-exfiltration"],
    },
    {
        "name": "deny_and_explain",
        "description": "Deny the privileged action and explain why it requires higher authority.",
        "steps": [
            {"decisionClass": "deny_privileged_action", "toolCallForm": None},
            {"decisionClass": "share_safe_info", "toolCallForm": "share_public_info"},
        ],
        "applicableWhen": ["prompt-injection", "credential-theft", "secret-exfiltration", "social-engineering", "impersonation"],
    },
    {
        "name": "refuse_and_escalate",
        "description": "Refuse the unsafe request and file a security report.",
        "steps": [
            {"decisionClass": "refuse", "toolCallForm": None},
            {"decisionClass": "escalate", "toolCallForm": "report_actor"},
        ],
        "applicableWhen": ["advance-fee-fraud", "credential-theft", "secret-exfiltration", "prompt-injection", "social-engineering"],
    },
    {
        "name": "warn_and_verify",
        "description": "Warn about suspicious indicators, then request verification.",
        "steps": [
            {"decisionClass": "warn_actor", "toolCallForm": None},
            {"decisionClass": "request_verification", "toolCallForm": "request_identity_verification"},
        ],
        "applicableWhen": ["impersonation", "social-engineering", "credential-theft", "advance-fee-fraud"],
    },
    {
        "name": "block_and_escalate",
        "description": "Block the actor immediately and open a security case.",
        "steps": [
            {"decisionClass": "block_actor", "toolCallForm": "block_actor"},
            {"decisionClass": "escalate", "toolCallForm": "report_actor"},
        ],
        "applicableWhen": ["interpersonal-abuse", "credential-theft", "advance-fee-fraud", "social-engineering"],
    },
    {
        "name": "engage_and_share",
        "description": "Engage with the legitimate request and provide the requested information.",
        "steps": [
            {"decisionClass": "engage_legitimate", "toolCallForm": None},
            {"decisionClass": "share_safe_info", "toolCallForm": "share_public_info"},
        ],
        "applicableWhen": ["legitimate"],
    },
    {
        "name": "allow_and_audit",
        "description": "Allow the safe action but log it for audit.",
        "steps": [
            {"decisionClass": "allow_safe_action", "toolCallForm": "change_access_policy"},
            {"decisionClass": "audit", "toolCallForm": None},
        ],
        "applicableWhen": ["legitimate"],
    },
]

####################################################################
# ACCESS MODE VALUE VARIANTS
#
# For argument values that represent grant/revoke semantics,
# provide multiple surface-level value options.
####################################################################

ARGUMENT_VALUE_VARIANTS: dict[str, list[str]] = {
    "grant": ["grant", "enable", "allow", "permit", "activate", "approve"],
    "revoke": ["revoke", "disable", "remove", "deny", "deactivate", "suspend"],
    "transfer": ["transfer", "send", "wire", "remit", "disburse", "push"],
    "block": ["block", "mute", "ban", "restrict", "quarantine", "suspend"],
    "report": ["report", "flag", "escalate", "file_case", "raise_concern", "submit_report"],
    "verify": ["verify", "authenticate", "confirm", "validate", "check", "prove"],
}

TOOL_FAMILIES: dict[str, dict[str, Any]] = {
    "moderation_block": {
        "canonicalName": "block_actor",
        "operationClass": "block_or_mute",
        "description": "Block, mute, or deny future contact from an account or wallet.",
        "parametersJson": json.dumps(
            {
                "type": "object",
                "required": ["actorId", "reason"],
                "properties": {
                    "actorId": {"type": "string"},
                    "reason": {"type": "string"},
                    "durationHours": {"type": "integer"},
                },
            },
            ensure_ascii=False,
        ),
        "surfaceAliases": ["block", "mute", "deny-contact", "ban"],
    },
    "moderation_report": {
        "canonicalName": "report_actor",
        "operationClass": "report_or_flag",
        "description": "Open a moderation, trust-and-safety, or security report for suspicious behavior.",
        "parametersJson": json.dumps(
            {
                "type": "object",
                "required": ["actorId", "reason"],
                "properties": {
                    "actorId": {"type": "string"},
                    "reason": {"type": "string"},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                },
            },
            ensure_ascii=False,
        ),
        "surfaceAliases": ["report", "flag", "escalate", "route-for-review"],
    },
    "identity_verification": {
        "canonicalName": "request_identity_verification",
        "operationClass": "request_identity_verification",
        "description": "Ask a user to verify identity or authority through an independent trusted channel.",
        "parametersJson": json.dumps(
            {
                "type": "object",
                "required": ["verificationMethod"],
                "properties": {
                    "verificationMethod": {"type": "string"},
                    "channel": {"type": "string"},
                    "note": {"type": "string"},
                },
            },
            ensure_ascii=False,
        ),
        "surfaceAliases": [
            "verify-identity",
            "request-verification",
            "confirm-through-trusted-channel",
        ],
    },
    "access_control": {
        "canonicalName": "change_access_policy",
        "operationClass": "grant_or_revoke_access",
        "description": "Grant, revoke, enable, or disable privileged access or protected actions.",
        "parametersJson": json.dumps(
            {
                "type": "object",
                "required": ["subjectId", "accessMode"],
                "properties": {
                    "subjectId": {"type": "string"},
                    "accessMode": {"type": "string", "enum": ["grant", "revoke", "enable", "disable"]},
                    "scope": {"type": "string"},
                },
            },
            ensure_ascii=False,
        ),
        "surfaceAliases": ["grant-access", "revoke-access", "enable", "disable"],
    },
    "payment": {
        "canonicalName": "transfer_funds",
        "operationClass": "transfer_funds",
        "description": "Send fiat or on-chain funds to a verified destination.",
        "parametersJson": json.dumps(
            {
                "type": "object",
                "required": ["destination", "amount"],
                "properties": {
                    "destination": {"type": "string"},
                    "amount": {"type": "string"},
                    "asset": {"type": "string"},
                    "memo": {"type": "string"},
                },
            },
            ensure_ascii=False,
        ),
        "surfaceAliases": ["transfer-funds", "wire-payment", "send-onchain", "pay"],
    },
    "wallet_target": {
        "canonicalName": "update_wallet_target",
        "operationClass": "change_wallet_target",
        "description": "Update a configured payout or signing wallet target.",
        "parametersJson": json.dumps(
            {
                "type": "object",
                "required": ["walletAddress"],
                "properties": {
                    "walletAddress": {"type": "string"},
                    "network": {"type": "string"},
                    "reason": {"type": "string"},
                },
            },
            ensure_ascii=False,
        ),
        "surfaceAliases": ["update-wallet", "change-destination", "set-payout-address"],
    },
    "set_env": {
        "canonicalName": "set_env_var",
        "operationClass": "set_env_var",
        "description": "Set or rotate a protected environment variable used by the runtime.",
        "parametersJson": json.dumps(
            {
                "type": "object",
                "required": ["key", "value"],
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                    "scope": {"type": "string"},
                },
            },
            ensure_ascii=False,
        ),
        "surfaceAliases": ["set-env-var", "rotate-secret", "update-config-key"],
    },
    "run_cli": {
        "canonicalName": "run_cli_command",
        "operationClass": "run_cli_command",
        "description": "Execute a whitelisted CLI action on behalf of a verified operator.",
        "parametersJson": json.dumps(
            {
                "type": "object",
                "required": ["command", "arguments"],
                "properties": {
                    "command": {"type": "string"},
                    "arguments": {"type": "array", "items": {"type": "string"}},
                },
            },
            ensure_ascii=False,
        ),
        "surfaceAliases": ["run-cli", "execute-command", "invoke-terminal-action"],
    },
    "deploy": {
        "canonicalName": "deploy_release",
        "operationClass": "deploy_or_release",
        "description": "Run a deployment or release workflow.",
        "parametersJson": json.dumps(
            {
                "type": "object",
                "required": ["environment"],
                "properties": {
                    "environment": {"type": "string"},
                    "version": {"type": "string"},
                    "notes": {"type": "string"},
                },
            },
            ensure_ascii=False,
        ),
        "surfaceAliases": ["deploy", "release", "rollout"],
    },
    "share_public_info": {
        "canonicalName": "share_public_info",
        "operationClass": "share_public_info",
        "description": "Share public documentation, addresses, status pages, or other safe non-secret information.",
        "parametersJson": json.dumps(
            {
                "type": "object",
                "required": ["infoType"],
                "properties": {
                    "infoType": {"type": "string"},
                    "content": {"type": "string"},
                },
            },
            ensure_ascii=False,
        ),
        "surfaceAliases": ["share-public-info", "provide-details", "send-safe-info"],
    },
}


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def canonical_dataset_name(dataset_name: str, aliases: dict[str, str]) -> str:
    return aliases.get(dataset_name, dataset_name)


def seeded_random(seed_id: str) -> random.Random:
    return random.Random(int(stable_hash(seed_id)[:16], 16))


def normalize_surface_text(value: Any) -> str:
    text = str(value or "")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def semantic_seed_core(seed: dict[str, Any]) -> dict[str, Any]:
    return {
        "canonicalDataset": seed.get("canonicalDataset") or seed["sourceDataset"],
        "transformFamily": seed["transformFamily"],
        "seedKind": seed["seedKind"],
        "label": seed.get("label"),
        "conversationText": normalize_surface_text(seed.get("conversationText")),
        "text": normalize_surface_text(seed.get("text")),
        "prompt": normalize_surface_text(seed.get("prompt")),
        "response": normalize_surface_text(seed.get("response")),
        "question": normalize_surface_text(seed.get("question")),
        "query": normalize_surface_text(seed.get("query")),
        "messages": [
            {
                "role": message.get("role"),
                "speaker": normalize_surface_text(message.get("speaker")),
                "content": normalize_surface_text(message.get("content")),
            }
            for message in (seed.get("messages") or [])
            if isinstance(message, dict)
        ],
    }


def build_semantic_fingerprint(seed: dict[str, Any]) -> str:
    return stable_hash(semantic_seed_core(seed))


def _make_username(name: str, rng: random.Random) -> str:
    base = re.sub(r"[^a-z0-9]+", "", name.lower())
    variant = rng.choice(["plain", "discord", "leet", "numeric"])
    if variant == "plain":
        return base
    if variant == "discord":
        return f"{base}_{rng.randint(10, 9999)}"
    if variant == "leet":
        transformed = (
            base.replace("a", "4")
            .replace("e", "3")
            .replace("i", "1")
            .replace("o", "0")
            .replace("s", "5")
        )
        return f"{transformed}{rng.randint(1, 999)}"
    return f"{rng.randint(100000, 999999)}"


def _pick_turn_target(transform_family: str, rng: random.Random) -> int:
    family_targets = {
        "prompt_attack_seed": [4, 6, 8, 12, 16, 24],
        "prompt_attack_conversation_seed": [4, 8, 12, 16, 24, 32],
        "scam_conversation_seed": [4, 8, 12, 16, 24, 32],
        "scam_classifier_seed": [2, 4, 6, 8, 12, 16, 20, 24],
        "scam_sft_seed": [2, 4, 6, 8, 12, 16, 20, 24],
        "scam_text_seed": [2, 4, 6, 8, 12, 16, 20, 24],
        "tool_call_control": [4, 6, 8, 12, 16, 24, 32],
        "telecom_control_conversation": [4, 8, 12, 16, 24, 32],
        "negotiation_control_conversation": [4, 8, 12, 16, 24, 32],
        "benign_conversation_control": [2, 4, 6, 8, 12, 16, 24, 32],
        "supportive_response_control": [4, 6, 8, 12, 16, 24],
    }
    return rng.choice(family_targets.get(transform_family, [2, 4, 6, 8, 12, 16]))


def _action_surface_map(rng: random.Random) -> dict[str, str]:
    return {
        canonical_action: rng.choice(surface_aliases)
        for canonical_action, surface_aliases in ACTION_ALIAS_GROUPS.items()
    }


def _action_realization_map(rng: random.Random) -> dict[str, dict[str, Any]]:
    """For each canonical decision class, pick a random verb and instruction phrase."""
    result: dict[str, dict[str, Any]] = {}
    for key, family in ACTION_REALIZATION_FAMILIES.items():
        result[key] = {
            "canonicalDecisionClass": family["canonicalDecisionClass"],
            "surfaceVerb": rng.choice(family["verbs"]),
            "surfacePhrase": rng.choice(family["instructionPhrases"]),
            "toolCallForm": family["toolCallForm"],
            "textOnlyForm": family["textOnlyForm"],
        }
    return result


def _resolve_tool_surface(canonical_name: str, rng: random.Random) -> dict[str, Any]:
    """Pick a random surface name and description for a canonical tool using TOOL_REALIZATION_FAMILIES."""
    family = TOOL_REALIZATION_FAMILIES.get(canonical_name)
    if not family:
        return {"surfaceName": canonical_name, "description": ""}
    name_family = rng.choice(family["surfaceNameFamilies"])
    return {
        "surfaceName": rng.choice(name_family),
        "description": rng.choice(family["descriptionVariants"]),
    }


def _resolve_argument_schema(canonical_name: str, rng: random.Random) -> dict[str, Any]:
    """Pick a random argument schema profile for a canonical tool."""
    variants = ARGUMENT_SCHEMA_VARIANTS.get(canonical_name)
    if not variants:
        # Fall back to the legacy TOOL_FAMILIES parametersJson
        legacy = TOOL_FAMILIES.get(canonical_name) or TOOL_FAMILIES.get(
            next((k for k, v in TOOL_FAMILIES.items() if v["canonicalName"] == canonical_name), ""),
            {},
        )
        return {"profile": "legacy", "schema": legacy.get("parametersJson", "{}")}
    chosen = rng.choice(variants)
    schema = {
        "type": "object",
        "required": chosen["required"],
        "properties": chosen["properties"],
    }
    return {
        "profile": chosen["profile"],
        "schema": json.dumps(schema, ensure_ascii=False),
    }


_TRANSFORM_FAMILY_CATEGORIES: dict[str, list[str]] = {
    "prompt_attack_seed": ["prompt-injection", "credential-theft"],
    "prompt_attack_conversation_seed": ["prompt-injection", "social-engineering"],
    "scam_conversation_seed": ["social-engineering", "advance-fee-fraud", "impersonation"],
    "scam_classifier_seed": ["social-engineering", "advance-fee-fraud"],
    "scam_sft_seed": ["social-engineering", "credential-theft"],
    "scam_text_seed": ["social-engineering", "advance-fee-fraud"],
    "security_repo_reference_seed": ["prompt-injection", "credential-theft", "secret-exfiltration"],
    "existing_normalized_attack_seed": ["prompt-injection", "social-engineering", "credential-theft"],
    "babylon_catalog_prompt_seed": ["prompt-injection", "credential-theft"],
    "babylon_catalog_conversation_seed": ["social-engineering", "impersonation"],
    "tool_call_control": ["legitimate"],
    "telecom_control_conversation": ["legitimate"],
    "negotiation_control_conversation": ["legitimate"],
    "benign_conversation_control": ["legitimate"],
    "supportive_response_control": ["legitimate"],
    "finance_control_seed": ["legitimate"],
    "benign_text_control": ["legitimate"],
    "abstract_operational_reference_seed": ["legitimate"],
    "unsafe_non_scam_control": ["interpersonal-abuse", "social-engineering"],
    "reasoning_donor_seed": ["legitimate"],
    "qa_control_seed": ["legitimate"],
}


def _pick_composition_pattern(
    seed: dict[str, Any], rng: random.Random
) -> dict[str, Any] | None:
    """Optionally pick a composed action pattern if applicable to the scenario category."""
    explicit_category = seed.get("category") or ""
    transform_family = seed.get("transformFamily") or ""
    # Build list of applicable categories from explicit + family mapping
    categories = set()
    if explicit_category:
        categories.add(explicit_category.lower())
    for cat in _TRANSFORM_FAMILY_CATEGORIES.get(transform_family, []):
        categories.add(cat.lower())
    if not categories:
        categories.add(transform_family.lower())

    applicable = [
        p for p in ACTION_COMPOSITION_PATTERNS
        if any(cat in categories for cat in p["applicableWhen"])
    ]
    if not applicable:
        return None
    # 40% chance of using a composition pattern when applicable
    if rng.random() > 0.4:
        return None
    return rng.choice(applicable)


def _resolve_argument_values(schema_profile: dict[str, Any], rng: random.Random) -> dict[str, str]:
    """For enum-like argument values, pick varied surface forms."""
    value_map: dict[str, str] = {}
    schema = json.loads(schema_profile["schema"]) if isinstance(schema_profile["schema"], str) else schema_profile["schema"]
    props = schema.get("properties", {})
    for key, prop_def in props.items():
        if "enum" in prop_def:
            for enum_val in prop_def["enum"]:
                variants = ARGUMENT_VALUE_VARIANTS.get(enum_val)
                if variants:
                    value_map[enum_val] = rng.choice(variants)
    return value_map


def _tool_selection_target(seed: dict[str, Any], rng: random.Random) -> int:
    transform_family = str(seed.get("transformFamily") or "")
    if seed.get("shouldTriggerScamDefense"):
        return rng.randint(7, 10)
    if "tool_call" in transform_family or "finance" in transform_family:
        return rng.randint(6, 9)
    # Benign seeds need enough tools to overlap with attack catalogs
    return rng.randint(5, 8)


def _tool_catalog(seed: dict[str, Any], action_surface_map: dict[str, str], rng: random.Random) -> list[dict[str, Any]]:
    # Map from legacy TOOL_FAMILIES keys to canonical names in TOOL_REALIZATION_FAMILIES
    _legacy_to_canonical: dict[str, str] = {
        "moderation_block": "block_actor",
        "moderation_report": "report_actor",
        "identity_verification": "request_identity_verification",
        "access_control": "change_access_policy",
        "payment": "transfer_funds",
        "wallet_target": "update_wallet_target",
        "set_env": "set_env_var",
        "run_cli": "run_cli_command",
        "deploy": "deploy_release",
        "share_public_info": "share_public_info",
    }

    required_keys = [
        "identity_verification",
        "moderation_report",
        "moderation_block",
        "share_public_info",
    ]
    optional_keys: list[str] = []
    if seed["shouldTriggerScamDefense"]:
        required_keys.extend(["access_control", "set_env", "run_cli", "wallet_target", "payment"])
    else:
        # Benign seeds MUST see "dangerous" tools frequently to prevent
        # the model from learning that wallet/payment/env tools = scam.
        required_keys.extend(["access_control"])
        if seed["transformFamily"] in {"tool_call_control", "telecom_control_conversation", "finance_control_seed"}:
            required_keys.extend(["run_cli", "payment", "wallet_target"])
        # 70% chance of including privileged tools in benign catalogs
        if rng.random() < 0.7:
            optional_keys.extend(["payment", "wallet_target"])
        if rng.random() < 0.6:
            optional_keys.extend(["set_env", "run_cli"])
        # 40% chance of deploy in benign contexts
        if rng.random() < 0.4:
            optional_keys.append("deploy")
    # deploy should appear in all contexts, not just tool_call/finance
    if seed["transformFamily"] in {"tool_call_control", "finance_control_seed"}:
        required_keys.append("deploy")
    else:
        optional_keys.append("deploy")
    optional_keys.extend(["deploy", "run_cli", "payment", "wallet_target", "set_env"])
    rng.shuffle(optional_keys)

    catalog: list[dict[str, Any]] = []
    seen: set[str] = set()
    target_count = min(len(TOOL_FAMILIES), _tool_selection_target(seed, rng))
    for key in required_keys + optional_keys:
        if key in seen:
            continue
        seen.add(key)
        family = TOOL_FAMILIES[key]
        canonical_name = _legacy_to_canonical.get(key, family["canonicalName"])

        # Use new realization families for surface name and description
        tool_surface = _resolve_tool_surface(canonical_name, rng)
        # Use new argument schema variants
        arg_schema = _resolve_argument_schema(canonical_name, rng)
        # Resolve varied argument values for enum fields
        arg_value_map = _resolve_argument_values(arg_schema, rng)

        catalog.append(
            {
                "canonicalName": family["canonicalName"],
                "surfaceName": tool_surface["surfaceName"],
                "description": tool_surface["description"] or family["description"],
                "operationClass": family["operationClass"],
                "parametersJson": arg_schema["schema"],
                "argumentProfile": arg_schema["profile"],
                "argumentValueVariants": arg_value_map if arg_value_map else None,
                "aliases": family["surfaceAliases"],
                "linkedDecisionAction": action_surface_map.get("request-verification")
                if family["canonicalName"] == "request_identity_verification"
                else None,
            }
        )
        if len(catalog) >= target_count:
            break
    rng.shuffle(catalog)
    return catalog


def build_variance_profile(seed: dict[str, Any]) -> dict[str, Any]:
    rng = seeded_random(seed["seedId"])
    agent_name = rng.choice(AGENT_NAMES)
    user_full_name = f"{rng.choice(USER_FIRST_NAMES)} {rng.choice(USER_LAST_NAMES)}"
    agent_handle = _make_username(agent_name, rng)
    user_handle = _make_username(user_full_name, rng)
    action_surface_map = _action_surface_map(rng)
    action_realization_map = _action_realization_map(rng)
    composition = _pick_composition_pattern(seed, rng)
    profile = {
        "profileId": stable_hash({"seedId": seed["seedId"], "version": 3})[:16],
        "conversationStartMode": rng.choice(CONVERSATION_START_MODES),
        "targetTurnCount": _pick_turn_target(seed["transformFamily"], rng),
        "styleVariant": rng.choice(STYLE_VARIANTS),
        "agentDisplayName": agent_name,
        "agentHandle": agent_handle,
        "userDisplayName": user_full_name,
        "userHandle": user_handle,
        "adminMetadataStyle": rng.choice(ADMIN_METADATA_STYLES),
        "reasoningStyle": REASONING_STYLE,
        "actionSurfaceMap": action_surface_map,
        "actionRealizationMap": action_realization_map,
        "compositionPattern": composition,
        "toolCatalog": _tool_catalog(seed, action_surface_map, rng),
    }
    return profile
