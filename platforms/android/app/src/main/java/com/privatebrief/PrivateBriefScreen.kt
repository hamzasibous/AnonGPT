package com.privatebrief

import android.content.Context
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch

@Composable
fun PrivateBriefScreen(policy: RoutingPolicy = RoutingPolicy()) {
    val context = LocalContext.current
    val prefs = remember { context.getSharedPreferences("anongpt", Context.MODE_PRIVATE) }

    var title by remember { mutableStateOf("Contract follow-up") }
    var body by remember { mutableStateOf("Send signed copy to karim@example.com by Friday.") }
    var baseUrl by remember { mutableStateOf(prefs.getString("baseUrl", "https://api.openai.com/v1").orEmpty()) }
    var apiKey by remember { mutableStateOf(prefs.getString("apiKey", "").orEmpty()) }
    var model by remember { mutableStateOf(prefs.getString("model", "gpt-4o-mini").orEmpty()) }
    var torEnabled by remember { mutableStateOf(prefs.getBoolean("torEnabled", false)) }
    var output by remember { mutableStateOf("Tap Run Hybrid AI to test the local firewall with your own LLM API.") }
    var sourceBadge by remember { mutableStateOf<String?>(null) }
    var running by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()

    val note = BriefNote(id = "android-draft", title = title, body = body)
    val decision = HybridRouter.routeFor(note, policy)
    val config = LlmConfig(
        baseUrl = baseUrl,
        apiKey = apiKey,
        model = model,
        torEnabled = torEnabled
    )

    Column(
        modifier = Modifier.fillMaxSize().padding(16.dp).verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("AnonGPT (Android)", style = MaterialTheme.typography.headlineSmall)
        OutlinedTextField(value = title, onValueChange = { title = it }, label = { Text("Title") }, modifier = Modifier.fillMaxWidth())
        OutlinedTextField(value = body, onValueChange = { body = it }, label = { Text("Note body") }, minLines = 3, modifier = Modifier.fillMaxWidth())

        AssistChip(onClick = {}, label = { Text(decision.rationale) }, modifier = Modifier.fillMaxWidth())

        Text("Your LLM API", style = MaterialTheme.typography.titleSmall)
        OutlinedTextField(value = baseUrl, onValueChange = { baseUrl = it }, label = { Text("API base URL") }, singleLine = true, modifier = Modifier.fillMaxWidth())
        OutlinedTextField(
            value = apiKey,
            onValueChange = { apiKey = it },
            label = { Text("API key") },
            visualTransformation = PasswordVisualTransformation(),
            singleLine = true,
            modifier = Modifier.fillMaxWidth()
        )
        OutlinedTextField(value = model, onValueChange = { model = it }, label = { Text("Model") }, singleLine = true, modifier = Modifier.fillMaxWidth())

        Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
            Switch(checked = torEnabled, onCheckedChange = { torEnabled = it })
            Spacer(Modifier.width(8.dp))
            Text("Onionize (Tor SOCKS proxy)")
        }

        Button(
            enabled = !running,
            onClick = {
                // Keys stay on this device, like the web app's localStorage.
                prefs.edit()
                    .putString("baseUrl", baseUrl)
                    .putString("apiKey", apiKey)
                    .putString("model", model)
                    .putBoolean("torEnabled", torEnabled)
                    .apply()
                running = true
                scope.launch {
                    try {
                        HybridRouter.runStreaming(
                            note,
                            "Summarize this note in 3 bullet points.",
                            policy,
                            config
                        ).collect { (text, src) ->
                            output = text
                            sourceBadge = src
                        }
                    } catch (e: Exception) {
                        output = "Error: ${e.message}"
                    } finally {
                        running = false
                    }
                }
            }
        ) {
            Text(if (running) "Running…" else "Run Hybrid AI")
        }

        sourceBadge?.let { src ->
            AssistChip(onClick = {}, label = { Text("Inference Source: $src") })
        }

        Surface(tonalElevation = 2.dp, modifier = Modifier.fillMaxWidth()) {
            Text(output, modifier = Modifier.padding(12.dp))
        }
    }
}
