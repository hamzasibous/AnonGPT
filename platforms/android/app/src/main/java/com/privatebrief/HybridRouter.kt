package com.privatebrief

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow

data class BriefNote(
    val id: String,
    val title: String,
    val body: String,
    val workspace: String = "general",
    val updatedAt: Long = System.currentTimeMillis()
)

data class RoutingPolicy(
    val longNoteChars: Int = 4000,
    val piiAutoProtect: Boolean = true
)

enum class InferenceMode { PREFER_ON_DEVICE, PREFER_IN_CLOUD }

data class RouteDecision(
    val mode: InferenceMode,
    val rationale: String,
    val cloudAllowed: Boolean
)

/**
 * Mirrors policy/routing-policy.json and Web src/router.js on Android.
 * No Firebase: cloud means the user's own OpenAI-compatible LLM API.
 */
object HybridRouter {
    fun routeFor(
        note: BriefNote,
        policy: RoutingPolicy,
        hasAttachments: Boolean = false
    ): RouteDecision = if (hasAttachments || note.body.length > policy.longNoteChars) {
        RouteDecision(
            mode = InferenceMode.PREFER_IN_CLOUD,
            rationale = if (hasAttachments) "Cloud preferred (Multimodal)" else "Cloud preferred (Long note)",
            cloudAllowed = true
        )
    } else {
        RouteDecision(
            mode = InferenceMode.PREFER_ON_DEVICE,
            rationale = "On-device first, cloud fallback",
            cloudAllowed = true
        )
    }

    /**
     * Protect the note locally (PII firewall), stream the user's own LLM API,
     * and rehydrate placeholders as text arrives. Emits (text so far, source).
     */
    fun runStreaming(
        note: BriefNote,
        instruction: String,
        policy: RoutingPolicy,
        config: LlmConfig
    ): Flow<Pair<String, String?>> = channelFlow {
        val decision = routeFor(note, policy)
        val tokenized = if (decision.cloudAllowed && policy.piiAutoProtect) {
            PiiFirewall.scanAndTokenize(note.body)
        } else {
            PiiFirewall.ScanResult(note.body, emptyMap(), 0)
        }

        LlmClient.streamChat(config, instruction, tokenized.redactedText) { accumulated, source ->
            trySend(PiiFirewall.rehydrate(accumulated, tokenized.tokenMap) to source)
        }
        // The channel closes automatically when this block finishes.
    }
}
