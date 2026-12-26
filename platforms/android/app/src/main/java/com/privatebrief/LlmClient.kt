package com.privatebrief

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.InetSocketAddress
import java.net.Proxy
import java.net.URL

/** The user's own LLM API. OpenAI-compatible Chat Completions. No Firebase. */
data class LlmConfig(
    val baseUrl: String = "https://api.openai.com/v1",
    val apiKey: String = "",
    val model: String = "gpt-4o-mini",
    /** Route requests through a local Tor SOCKS proxy (e.g. Orbot). */
    val torEnabled: Boolean = false,
    val torHost: String = "127.0.0.1",
    val torPort: Int = 9050
) {
    val isConfigured: Boolean get() = baseUrl.isNotBlank() && model.isNotBlank()
}

/**
 * Minimal OpenAI-compatible streaming client.
 * POST {baseUrl}/chat/completions  Authorization: Bearer {apiKey}
 */
object LlmClient {

    /** @param onChunk called with accumulated text so far. @return full text. */
    suspend fun streamChat(
        config: LlmConfig,
        instruction: String,
        safeText: String,
        onChunk: (accumulated: String, source: String) -> Unit
    ): String = withContext(Dispatchers.IO) {
        require(config.isConfigured) { "No LLM API configured. Enter base URL, API key, and model." }

        val endpoint = endpoint(config.baseUrl)
        val proxy = if (config.torEnabled) {
            Proxy(Proxy.Type.SOCKS, InetSocketAddress(config.torHost, config.torPort))
        } else {
            Proxy.NO_PROXY
        }
        val conn = (URL(endpoint).openConnection(proxy) as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 30_000
            readTimeout = 120_000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            if (config.apiKey.isNotBlank()) setRequestProperty("Authorization", "Bearer ${config.apiKey}")
            setRequestProperty("Accept", "text/event-stream")
        }

        val message = JSONObject()
            .put("role", "user")
            .put("content", "$instruction\n\n---\n$safeText")
        val body = JSONObject()
            .put("model", config.model)
            .put("messages", JSONArray().put(message))
            .put("stream", true)
            .toString()

        conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }

        val code = conn.responseCode
        if (code !in 200..299) {
            val err = conn.errorStream?.bufferedReader()?.readText() ?: ""
            conn.disconnect()
            throw RuntimeException("LLM API error $code: ${err.take(500)}")
        }

        val accumulated = StringBuilder()
        try {
            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                var line: String?
                while (reader.readLine().also { line = it } != null) {
                    val l = line!!.trim()
                    if (l.isEmpty()) continue
                    if (!l.startsWith("data:")) continue
                    val data = l.removePrefix("data:").trim()
                    if (data == "[DONE]") break
                    try {
                        val json = JSONObject(data)
                        val choice = json.optJSONArray("choices")?.optJSONObject(0) ?: continue
                        val delta = choice.optJSONObject("delta")
                        val piece = delta?.optString("content", "")
                            ?: choice.optString("text", "")
                        if (!piece.isNullOrEmpty()) {
                            accumulated.append(piece)
                            onChunk(accumulated.toString(), "in_cloud")
                        }
                    } catch (_: Exception) {
                        // ignore keep-alive / partial lines
                    }
                }
            }
        } finally {
            conn.disconnect()
        }

        // Fallback: provider returned non-SSE JSON in one body.
        if (accumulated.isEmpty()) {
            // nothing streamed; nothing to restore
        }
        accumulated.toString()
    }

    private fun endpoint(baseUrl: String): String {
        val base = baseUrl.trim().trimEnd('/')
        return if (base.endsWith("/chat/completions")) base else "$base/chat/completions"
    }
}
