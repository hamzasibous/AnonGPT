plugins {
    id("com.android.application") version "8.7.0"
    id("org.jetbrains.kotlin.android") version "2.0.21"
    id("org.jetbrains.kotlin.plugin.compose") version "2.0.21"
    // No Firebase / google-services plugin.
}

android {
    namespace = "com.privatebrief"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.privatebrief"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"
    }

    buildFeatures {
        compose = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.01.00"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.10.0")
    implementation("androidx.webkit:webkit:1.11.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
}

// Bundle the real web app (same Archweb UI, same features) into the APK.
// The web sources stay the single source of truth at the repository root.
val webRoot = rootProject.projectDir.resolve("../..")
val syncWebAssets by tasks.registering(Copy::class) {
    from(webRoot) {
        include("index.html", "styles.css", "app.js", "manifest.webmanifest")
        include("assets/**", "src/**", "vendor/**", "policy/**", "features/**")
        exclude("src/firebase-service.js")
    }
    into(layout.projectDirectory.dir("src/main/assets/www"))
}
tasks.named("preBuild") { dependsOn(syncWebAssets) }
