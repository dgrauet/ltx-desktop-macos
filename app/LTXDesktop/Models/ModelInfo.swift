import Foundation

struct ModelInfo: Identifiable, Codable {
    let id: String
    let name: String
    let description: String
    let sizeGb: Double
    let modelType: String
    let downloaded: Bool
    let hfRepo: String
    /// "hf" (catalog, HF cache) or "local" (user-registered pack directory)
    let source: String?
    let gated: Bool?
    /// "2.3" / "2.5" for video generators, and for IC-LoRAs the family they were made for
    let family: String?
    let capabilities: ModelCapabilities?

    var isLocal: Bool { source == "local" }
    var isLTX25: Bool { family == "2.5" }

    var sizeLabel: String { String(format: "%.1f GB", sizeGb) }

    var typeLabel: String {
        switch modelType {
        case "video_generator": return "Video Generator"
        case "text_encoder": return "Text Encoder"
        case "upscaler": return "Upscaler"
        case "ic-lora": return "IC-LoRA"
        default: return modelType
        }
    }

    enum CodingKeys: String, CodingKey {
        case id, name, description, downloaded, source, gated, family, capabilities
        case sizeGb = "size_gb"
        case modelType = "model_type"
        case hfRepo = "hf_repo"
    }
}

/// Per-family feature availability reported by the backend.
struct ModelCapabilities: Codable {
    let enhance: Bool
    let icLora: Bool
    let training: Bool
    let autoDuration: Bool
    let generatedKeyframes: Bool
    let diffusionDecoder: Bool

    enum CodingKeys: String, CodingKey {
        case enhance, training
        case icLora = "ic_lora"
        case autoDuration = "auto_duration"
        case generatedKeyframes = "generated_keyframes"
        case diffusionDecoder = "diffusion_decoder"
    }
}

struct LocalModelRequest: Encodable {
    let path: String
}

struct HFTokenStatus: Codable {
    let configured: Bool
    let user: String?
}

struct ModelListResponse: Codable {
    let models: [ModelInfo]
    let totalDiskGb: Double
    let selectedVideoModel: String?
    let modelsFolder: String
    /// False when the chosen folder is missing: its drive is not connected.
    let modelsFolderAvailable: Bool
    let modelsFolderIsDefault: Bool

    enum CodingKeys: String, CodingKey {
        case models
        case totalDiskGb = "total_disk_gb"
        case selectedVideoModel = "selected_video_model"
        case modelsFolder = "models_folder"
        case modelsFolderAvailable = "models_folder_available"
        case modelsFolderIsDefault = "models_folder_is_default"
    }
}

/// Folder that holds the models; nil for the default Hugging Face cache.
struct ModelsFolderRequest: Encodable {
    let path: String?
}

struct ModelSelectRequest: Encodable {
    let modelId: String

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
    }
}

struct ModelDownloadRequest: Encodable {
    let modelId: String

    enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
    }
}

struct ModelDownloadResponse: Codable {
    let downloadId: String
    let modelId: String

    enum CodingKeys: String, CodingKey {
        case downloadId = "download_id"
        case modelId = "model_id"
    }
}

struct DownloadStatusResponse: Codable {
    let downloadId: String
    let modelId: String
    let status: String
    let progress: Double
    /// Files that were already on this Mac included.
    let downloadedBytes: Int64
    /// Nil until the sizes are known.
    let totalBytes: Int64?
    let speedBytesPerS: Double
    /// Only while the speed is steady.
    let etaS: Int?
    /// Seconds without any data; nil while data arrives.
    let stalledS: Int?
    /// No data here, but another download receives some.
    let waiting: Bool
    let error: String?

    enum CodingKeys: String, CodingKey {
        case downloadId = "download_id"
        case modelId = "model_id"
        case downloadedBytes = "downloaded_bytes"
        case totalBytes = "total_bytes"
        case speedBytesPerS = "speed_bytes_per_s"
        case etaS = "eta_s"
        case stalledS = "stalled_s"
        case status, progress, waiting, error
    }

    /// "12.4 of 29.8 GB · 41%"
    var amountLabel: String? {
        guard let totalBytes else { return nil }
        let unit = totalBytes >= 1_000_000_000 ? (1e9, "GB") : (1e6, "MB")
        return String(
            format: "%.1f of %.1f %@ · %d%%",
            Double(downloadedBytes) / unit.0, Double(totalBytes) / unit.0, unit.1, Int(progress * 100)
        )
    }

    /// "35.2 MB/s · about 8 min left"
    var paceLabel: String? {
        guard speedBytesPerS > 0 else { return nil }
        let speed = String(format: "%.1f MB/s", speedBytesPerS / 1e6)
        guard let etaS else { return speed }
        let minutes = Int((Double(etaS) / 60).rounded(.up))
        let left = minutes < 60 ? "\(minutes) min" : String(format: "%.1f h", Double(etaS) / 3600)
        return "\(speed) · about \(left) left"
    }
}

struct ModelDeleteResponse: Codable {
    let success: Bool
    let modelId: String
    let freedGb: Double
    let message: String

    enum CodingKeys: String, CodingKey {
        case success, message
        case modelId = "model_id"
        case freedGb = "freed_gb"
    }
}

/// Body of a 428 answer: what a request would have to download first.
struct MissingModelsResponse: Decodable {
    let detail: MissingModels
}

struct MissingModels: Decodable, Equatable {
    struct Item: Decodable, Equatable, Identifiable {
        let id: String
        let name: String
        let sizeGb: Double
        let modelType: String
        let downloading: Bool

        enum CodingKeys: String, CodingKey {
            case id, name, downloading
            case sizeGb = "size_gb"
            case modelType = "model_type"
        }
    }

    let message: String
    let freeGb: Double
    let models: [Item]

    enum CodingKeys: String, CodingKey {
        case message, models
        case freeGb = "free_gb"
    }

    /// Models to download, without those already on their way.
    var toDownload: [Item] { models.filter { !$0.downloading } }
    var totalGb: Double { toDownload.reduce(0) { $0 + $1.sizeGb } }
    var fits: Bool { totalGb < freeGb }
    var needsVideoModel: Bool { toDownload.contains { $0.modelType == "video_generator" } }

    static func label(_ gb: Double) -> String { String(format: "%.1f GB", gb) }
}
