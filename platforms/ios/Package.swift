// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "PrivateBrief",
    platforms: [.iOS(.v18)],
    products: [
        .library(name: "PrivateBrief", targets: ["PrivateBrief"])
    ],
    dependencies: [
        .package(url: "https://github.com/firebase/firebase-ios-sdk.git", from: "11.12.0")
    ],
    targets: [
        .target(
            name: "PrivateBrief",
            dependencies: [
                .product(name: "FirebaseAI", package: "firebase-ios-sdk"),
                .product(name: "FirebaseAppCheck", package: "firebase-ios-sdk"),
                .product(name: "FirebaseRemoteConfig", package: "firebase-ios-sdk"),
                .product(name: "FirebaseAuth", package: "firebase-ios-sdk"),
                .product(name: "FirebaseFirestore", package: "firebase-ios-sdk")
            ]
        )
    ]
)
