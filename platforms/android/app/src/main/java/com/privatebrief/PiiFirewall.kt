package com.privatebrief

/**
 * Local PII Firewall matching Web src/pii.js and Python guard/pii.py.
 */
object PiiFirewall {
    data class ScanResult(
        val redactedText: String,
        val tokenMap: Map<String, String>,
        val count: Int
    )

    private val detectors = listOf(
        "EMAIL" to Regex("""\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"""),
        "IBAN" to Regex("""\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b"""),
        "SSN" to Regex("""\b\d{3}-\d{2}-\d{4}\b"""),
        "API_KEY" to Regex("""\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,})\b""")
    )

    fun scanAndTokenize(text: String): ScanResult {
        var working = text
        val tokenMap = mutableMapOf<String, String>()
        var count = 0

        for ((label, regex) in detectors) {
            var idx = 0
            working = regex.replace(working) { match ->
                val value = match.value
                val existing = tokenMap.entries.firstOrNull { it.value == value }?.key
                if (existing != null) {
                    existing
                } else {
                    idx += 1
                    count += 1
                    val token = "[${label}_${idx}]"
                    tokenMap[token] = value
                    token
                }
            }
        }
        return ScanResult(working, tokenMap, count)
    }

    fun rehydrate(output: String, tokenMap: Map<String, String>): String {
        var result = output
        for ((token, original) in tokenMap) {
            result = result.replace(token, original)
        }
        return result
    }
}
