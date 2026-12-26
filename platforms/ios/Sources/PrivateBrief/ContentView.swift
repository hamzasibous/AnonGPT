import SwiftUI
import FirebaseAuth
import FirebaseFirestore

public struct ContentView: View {
    @State private var title = "Contract follow-up"
    @State private var bodyText = "Send signed copy to karim@example.com by Friday."
    @State private var output = "Tap Run Hybrid AI to route between Apple Foundation Models and Gemini Cloud."
    @State private var inferenceSource = ""
    @State private var isRunning = false

    private let policy = RoutingPolicy()

    public init() {}

    public var body: some View {
        NavigationStack {
            Form {
                Section("Note") {
                    TextField("Title", text: $title)
                    TextEditor(text: $bodyText).frame(minHeight: 140)
                }

                Section("Routing Policy") {
                    let note = BriefNote(title: title, body: bodyText)
                    Text(HybridRouter.routeFor(note: note, policy: policy).rationale)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                    Button(isRunning ? "Running…" : "Run Hybrid AI") {
                        Task { await runAI() }
                    }
                    .disabled(isRunning)
                }

                Section("Result") {
                    if !inferenceSource.isEmpty {
                        Text("Inference Source: \(inferenceSource)")
                            .font(.caption.bold())
                            .foregroundStyle(.green)
                    }
                    Text(output)
                }
            }
            .navigationTitle("Private Brief")
        }
    }

    private func runAI() async {
        isRunning = true
        defer { isRunning = false }
        let note = BriefNote(id: "ios-draft", title: title, body: bodyText)

        if let uid = Auth.auth().currentUser?.uid {
            let ref = Firestore.firestore().collection("users").document(uid).collection("notes").document(note.id)
            try? await ref.setData([
                "title": note.title,
                "body": note.body,
                "private": false,
                "updated": Int(Date().timeIntervalSince1970 * 1000)
            ])
        }

        do {
            let res = try await HybridRouter.runHybrid(
                note: note,
                instruction: "Summarize this note in 3 concise bullet points.",
                policy: policy
            )
            output = res.text
            inferenceSource = res.source
        } catch {
            output = "Error: \(error.localizedDescription)"
        }
    }
}
