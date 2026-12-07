// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LookAtMyQuantInkling",
    platforms: [
        .iOS(.v18),
        .macOS(.v15),
    ],
    products: [
        .library(
            name: "LookAtMyQuantInkling",
            targets: ["LookAtMyQuantInkling"]
        ),
        .executable(
            name: "lamq-inkling-swift",
            targets: ["lamq-inkling-swift"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.32.0"),
    ],
    targets: [
        .target(
            name: "LookAtMyQuantInkling",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5),
            ]
        ),
        .executableTarget(
            name: "lamq-inkling-swift",
            dependencies: [
                "LookAtMyQuantInkling",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5),
            ]
        ),
        .testTarget(
            name: "LookAtMyQuantInklingTests",
            dependencies: [
                "LookAtMyQuantInkling",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5),
            ]
        ),
    ]
)
