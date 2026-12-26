import Foundation
import FirebaseAI

public struct BriefNote: Identifiable, Sendable {
    public let id: String
    public var title: String
    public var body: String
    public var workspace: String

    public init(id: String = UUID().uuidString, title: String, body: String, workspace: String = "general") {
        self.id = id
        self.title = title
        self.body = body
        self.workspace = workspace
    }
}

public struct RoutingPolicy: Sendable {
    public var longNoteChars: Int = 4000
    public var cloudModel: String = "gemini-2.5-flash"
    public var strictEnterpriseMode: Bool = false
    public var piiAutoProtect: Bool = true

    public init() {}
}

public struct RouteDecision: Sendable {
    public let mode: InferenceMode
    public let rationale: String
    public let cloudAllowed: Bool
}

/// Mirrors policy/routing-policy.json using Firebase AI Logic + Apple Foundation Models on iOS.
public enum HybridRouter {
    public static func routeFor(note: BriefNote, policy: RoutingPolicy) -> RouteDecision {
        if note.body.count > policy.longNoteChars {
            return RouteDecision(
                mode: .preferInCloud,
                rationale: "Cloud preferred (Long note)",
                cloudAllowed: true
            )
        }
        return RouteDecision(
            mode: .preferOnDevice,
            rationale: "Apple Foundation Models first, Gemini cloud fallback",
            cloudAllowed: true
        )
    }

    public static func runHybrid(
        note: BriefNote,
        instruction: String,
        policy: RoutingPolicy
    ) async throws -> (text: String, source: String) {
        let decision = routeFor(note: note, policy: policy)
        let scan = (decision.cloudAllowed && policy.piiAutoProtect)
            ? PiiFirewall.scanAndTokenize(note.body)
            : (redacted: note.body, tokenMap: [String: String]())

        let ai = FirebaseAI.ai()
        let model = ai.generativeModel(
            modelName: policy.cloudModel,
            onDeviceConfig: OnDeviceConfig(mode: decision.mode)
        )

        let response = try await model.generateContent("\(instruction)\n\n---\n\(scan.redacted)")
        let raw = response.text ?? ""
        let restored = PiiFirewall.rehydrate(raw, tokenMap: scan.tokenMap)
        let source = String(describing: response.inferenceSource)
        return (restored, source)
    }
}
