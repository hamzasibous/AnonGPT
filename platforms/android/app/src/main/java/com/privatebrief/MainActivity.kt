package com.privatebrief

import android.annotation.SuppressLint
import android.app.Activity
import android.app.DownloadManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.util.Base64
import android.view.ViewGroup
import android.webkit.JavascriptInterface
import android.webkit.JsPromptResult
import android.webkit.JsResult
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.viewinterop.AndroidView
import androidx.webkit.WebViewAssetLoader

/**
 * The Android app hosts the real AnonGPT web app (same Archweb UI, every web
 * feature) inside a WebView served from the APK's assets over a secure
 * appassets.androidplatform.net origin, so ES modules, localStorage and
 * IndexedDB all work. Native glue covers file picking, JS dialogs and downloads.
 */
class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                AnonGptWebApp()
            }
        }
    }
}

/** Holds the pending file-chooser callback between the WebView and the picker. */
private class FileChooserBridge {
    var callback: ValueCallback<Array<Uri>>? = null
}

@SuppressLint("SetJavaScriptEnabled")
@Composable
fun AnonGptWebApp() {
    val context = androidx.compose.ui.platform.LocalContext.current
    val chooser = remember { FileChooserBridge() }
    var dialogState by remember { mutableStateOf<JsDialogState?>(null) }

    val filePicker = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        val callback = chooser.callback
        chooser.callback = null
        if (callback == null) return@rememberLauncherForActivityResult
        val data = result.data
        if (result.resultCode == Activity.RESULT_OK && data != null) {
            val uris = when {
                data.clipData != null -> (0 until data.clipData!!.itemCount).map { data.clipData!!.getItemAt(it).uri }
                data.data != null -> listOf(data.data!!)
                else -> emptyList()
            }
            callback.onReceiveValue(uris.toTypedArray())
        } else {
            callback.onReceiveValue(null)
        }
    }

    val webView = remember {
        val assetLoader = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(context))
            .build()

        WebView(context).apply {
            layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            // Archweb page colour: no white/black flash while the app boots.
            setBackgroundColor(android.graphics.Color.rgb(246, 249, 252))
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.databaseEnabled = true
            settings.allowFileAccess = false
            settings.allowContentAccess = false
            // The local Guard / PDF Redactor run on the user's machine over http.
            settings.mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW

            webViewClient = object : WebViewClient() {
                override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse? =
                    assetLoader.shouldInterceptRequest(request.url)

                override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                    val url = request.url
                    if (url.host == "appassets.androidplatform.net") return false
                    // Anything else opens in the real browser, not inside the app.
                    runCatching { context.startActivity(Intent(Intent.ACTION_VIEW, url)) }
                    return true
                }
            }

            webChromeClient = object : WebChromeClient() {
                override fun onShowFileChooser(
                    view: WebView?,
                    callback: ValueCallback<Array<Uri>>?,
                    params: FileChooserParams?
                ): Boolean {
                    chooser.callback?.onReceiveValue(null)
                    chooser.callback = callback
                    val accept = params?.acceptTypes?.filter { it.isNotBlank() } ?: emptyList()
                    val mimes = accept.filter { it.contains("/") }
                    val hasExtension = accept.any { it.startsWith(".") }
                    val intent = Intent(Intent.ACTION_GET_CONTENT).apply {
                        addCategory(Intent.CATEGORY_OPENABLE)
                        type = if (!hasExtension && mimes.size == 1) mimes[0] else "*/*"
                        if (!hasExtension && mimes.isNotEmpty()) putExtra(Intent.EXTRA_MIME_TYPES, mimes.toTypedArray())
                    }
                    return try {
                        filePicker.launch(intent)
                        true
                    } catch (e: Exception) {
                        chooser.callback = null
                        false
                    }
                }

                override fun onJsAlert(view: WebView?, url: String?, message: String?, result: JsResult): Boolean {
                    dialogState = JsDialogState.Alert(message.orEmpty(), result)
                    return true
                }

                override fun onJsConfirm(view: WebView?, url: String?, message: String?, result: JsResult): Boolean {
                    dialogState = JsDialogState.Confirm(message.orEmpty(), result)
                    return true
                }

                override fun onJsPrompt(
                    view: WebView?,
                    url: String?,
                    message: String?,
                    defaultValue: String?,
                    result: JsPromptResult
                ): Boolean {
                    dialogState = JsDialogState.Prompt(message.orEmpty(), defaultValue.orEmpty(), result)
                    return true
                }
            }

            setDownloadListener { url, _userAgent, contentDisposition, mimetype, _contentLength ->
                handleDownload(context, this, url, contentDisposition, mimetype)
            }
            addJavascriptInterface(DataUrlSaver(context), "AndroidBridge")

            loadUrl("https://appassets.androidplatform.net/assets/www/index.html")
        }
    }

    BackHandler(enabled = webView.canGoBack()) { webView.goBack() }

    AndroidView(factory = { webView }, modifier = Modifier.fillMaxSize())

    dialogState?.let { state ->
        when (state) {
            is JsDialogState.Alert -> AlertDialog(
                onDismissRequest = { state.result.cancel(); dialogState = null },
                text = { Text(state.message) },
                confirmButton = {
                    TextButton(onClick = { state.result.confirm(); dialogState = null }) { Text("OK") }
                }
            )
            is JsDialogState.Confirm -> AlertDialog(
                onDismissRequest = { state.result.cancel(); dialogState = null },
                text = { Text(state.message) },
                confirmButton = {
                    TextButton(onClick = { state.result.confirm(); dialogState = null }) { Text("OK") }
                },
                dismissButton = {
                    TextButton(onClick = { state.result.cancel(); dialogState = null }) { Text("Cancel") }
                }
            )
            is JsDialogState.Prompt -> {
                var value by remember(state) { mutableStateOf(state.defaultValue) }
                AlertDialog(
                    onDismissRequest = { state.result.cancel(); dialogState = null },
                    text = {
                        androidx.compose.foundation.layout.Column {
                            Text(state.message)
                            OutlinedTextField(
                                value = value,
                                onValueChange = { value = it },
                                singleLine = true
                            )
                        }
                    },
                    confirmButton = {
                        TextButton(onClick = {
                            (state.result as? JsPromptResult)?.confirm(value) ?: state.result.confirm()
                            dialogState = null
                        }) { Text("OK") }
                    },
                    dismissButton = {
                        TextButton(onClick = { state.result.cancel(); dialogState = null }) { Text("Cancel") }
                    }
                )
            }
        }
    }
}

sealed class JsDialogState(val message: String, val result: JsResult) {
    class Alert(message: String, result: JsResult) : JsDialogState(message, result)
    class Confirm(message: String, result: JsResult) : JsDialogState(message, result)
    class Prompt(message: String, val defaultValue: String, result: JsResult) : JsDialogState(message, result)
}

/** "Download" inside the web app: http(s) via DownloadManager, data:/blob: saved locally. */
private fun handleDownload(context: Context, view: WebView, url: String, contentDisposition: String, mimetype: String) {
    when {
        url.startsWith("http://") || url.startsWith("https://") -> {
            runCatching {
                val request = DownloadManager.Request(Uri.parse(url))
                    .setMimeType(mimetype.ifBlank { null })
                    .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
                    .setDestinationInExternalPublicDir(
                        Environment.DIRECTORY_DOWNLOADS,
                        fileNameFor(url, contentDisposition, mimetype)
                    )
                context.getSystemService(DownloadManager::class.java)?.enqueue(request)
            }.onFailure { Toast.makeText(context, "Download failed: ${it.message}", Toast.LENGTH_SHORT).show() }
        }
        url.startsWith("data:") -> {
            DataUrlSaver(context).saveDataUrl(url)
        }
        url.startsWith("blob:") -> {
            // Read the blob in the page and hand the bytes to the native saver.
            val js = """
                (async () => {
                  const resp = await fetch(${jsString(url)});
                  const blob = await resp.blob();
                  const reader = new FileReader();
                  reader.onload = () => AndroidBridge.saveDataUrl(reader.result, blob.type || '');
                  reader.readAsDataURL(blob);
                })();
            """.trimIndent()
            view.evaluateJavascript(js, null)
        }
        else -> Toast.makeText(context, "Unsupported download", Toast.LENGTH_SHORT).show()
    }
}

private fun jsString(value: String): String = "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"

private fun fileNameFor(url: String, contentDisposition: String, mimetype: String): String {
    contentDisposition.substringAfter("filename=", "")
        .trim().trim('"')
        .takeIf { it.isNotBlank() && ';' !in it }
        ?.let { return it }
    url.substringAfterLast('/').substringBefore('?').takeIf { it.isNotBlank() && it.length < 120 }?.let { return it }
    val ext = when {
        mimetype.contains("pdf") -> "pdf"
        mimetype.contains("zip") -> "zip"
        mimetype.startsWith("image/png") -> "png"
        mimetype.startsWith("image/") -> "img"
        else -> "bin"
    }
    return "anongpt-${
        System.currentTimeMillis().toString().takeLast(8)
    }.$ext"
}

/** Receives data: URLs (from data:/blob: downloads) and stores them in Downloads. */
private class DataUrlSaver(private val context: Context) {
    @JavascriptInterface
    fun saveDataUrl(dataUrl: String, hintMime: String) {
        saveDataUrl(dataUrl)
    }

    fun saveDataUrl(dataUrl: String) {
        if (!dataUrl.startsWith("data:")) return
        Thread {
            try {
                val comma = dataUrl.indexOf(',')
                val header = dataUrl.substring(5, comma)
                val base64 = header.endsWith(";base64")
                val mime = header.substringBefore(';').ifBlank { "application/octet-stream" }
                val payload = dataUrl.substring(comma + 1)
                val bytes = if (base64) Base64.decode(payload, Base64.DEFAULT) else Uri.decode(payload).toByteArray()
                val ext = mime.substringAfter('/', "bin").substringBefore('+').substringBefore(';')
                val name = "anongpt-${System.currentTimeMillis()}.$ext"

                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    val values = ContentValues().apply {
                        put(MediaStore.Downloads.DISPLAY_NAME, name)
                        put(MediaStore.Downloads.MIME_TYPE, mime)
                        put(MediaStore.Downloads.IS_PENDING, 1)
                    }
                    val resolver = context.contentResolver
                    val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                    if (uri != null) {
                        resolver.openOutputStream(uri)?.use { it.write(bytes) }
                        values.clear()
                        values.put(MediaStore.Downloads.IS_PENDING, 0)
                        resolver.update(uri, values, null, null)
                    }
                } else {
                    val dir = context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS)
                    val file = java.io.File(dir, name)
                    file.writeBytes(bytes)
                }
                toast("Saved $name to Downloads")
            } catch (e: Exception) {
                toast("Save failed: ${e.message}")
            }
        }.start()
    }

    private fun toast(message: String) {
        Handler(Looper.getMainLooper()).post {
            Toast.makeText(context, message, Toast.LENGTH_SHORT).show()
        }
    }
}
