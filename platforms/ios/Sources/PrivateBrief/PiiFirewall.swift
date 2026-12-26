import Foundation

/// Swift PII Firewall matching Web src/pii.js and Android PiiFirewall.kt.
public enum PiiFirewall {
    private static let patterns: [(label: String, regex: String)] = [
        ("EMAIL", #"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"#),
        ("IBAN", #"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b"#),
        ("SSN", #"\b\d{3}-\d{2}-\d{4}\b"#),
        ("API_KEY", #"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,})\b"#)
    ]

    public static func scanAndTokenize(_ text: String) -> (redacted: String, tokenMap: [String: String]) {
        var working = text
        var tokenMap: [String: String] = [:]

        for (label, pattern) in patterns {
            guard let regex = try? NSRegularExpression(pattern: pattern) else { continue }
            var counter = 0
            let matches = regex.matches(in: working, range: NSRange(working.startIndex..., in: working))
            for match in matches.reversed() {
                guard let range = Range(match.range, in: working) else { continue }
                let value = String(working[range])
                if let existing = tokenMap.first(where: { $0.value == value })?.key {
                    working.replaceSubrange(range, with: existing)
                } else {
                    counter += 1
                    let token = "[\(label)_\(counter)]"
                    tokenMap[token] = value
                    working.replaceSubrange(range, with: token)
                }
            }
        }
        return (working, tokenMap)
    }

    public static func rehydrate(_ output: String, tokenMap: [String: String]) -> String {
        var result = output
        for (token, original) in tokenMap {
            result = result.replacingOccurrences(of: token, with: original)
        }
        return result
    }
}
