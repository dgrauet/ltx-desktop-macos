import Foundation
import Combine

/// HTTP + WebSocket client for communicating with the Python FastAPI backend.
class BackendService: ObservableObject {
    private let baseURL = "http://127.0.0.1:8000"
    private let wsBaseURL = "ws://127.0.0.1:8000"
    private let session = URLSession.shared
    private let decoder = JSONDecoder()

    // MARK: - System Endpoints

    func healthCheck() async throws -> HealthResponse {
        return try await get("/api/v1/system/health")
    }

    func systemInfo() async throws -> SystemInfoResponse {
        return try await get("/api/v1/system/info")
    }

    func memoryStats() async throws -> MemoryStats {
        return try await get("/api/v1/system/memory")
    }

    func hardwareLimits() async throws -> HardwareLimitsResponse {
        return try await get("/api/v1/system/hardware-limits")
    }

    func memoryPressure() async throws -> MemoryPressureResponse {
        return try await get("/api/v1/system/memory-pressure")
    }

    func updateMemoryPressureSettings(autoPauseEnabled: Bool?, autoCleanupEnabled: Bool?) async throws -> MemoryPressureResponse {
        struct Body: Encodable {
            let auto_pause_enabled: Bool?
            let auto_cleanup_enabled: Bool?
        }
        return try await post(
            "/api/v1/system/memory-pressure/settings",
            body: Body(auto_pause_enabled: autoPauseEnabled, auto_cleanup_enabled: autoCleanupEnabled)
        )
    }

    @discardableResult
    func resumeMemoryPressurePause() async throws -> MemoryPressureResponse {
        return try await post("/api/v1/system/memory-pressure/resume", body: EmptyBody())
    }

    // MARK: - HuggingFace Token

    func getHFTokenStatus() async throws -> HFTokenStatus {
        return try await get("/api/v1/system/hf-token")
    }

    @discardableResult
    func setHFToken(_ token: String) async throws -> HFTokenStatus {
        struct Body: Encodable { let token: String }
        return try await post("/api/v1/system/hf-token", body: Body(token: token))
    }

    // MARK: - Generation

    func generateTextToVideo(request: T2VRequest, priority: String = "normal") async throws -> QueueSubmitResponse {
        return try await post("/api/v1/generate/text-to-video?priority=\(priority)", body: request)
    }

    func generateImageToVideo(request: I2VRequest, priority: String = "normal") async throws -> QueueSubmitResponse {
        return try await post("/api/v1/generate/image-to-video?priority=\(priority)", body: request)
    }

    func generateAudioToVideo(request: A2VRequest, priority: String = "normal") async throws -> QueueSubmitResponse {
        return try await post("/api/v1/generate/audio-to-video?priority=\(priority)", body: request)
    }

    func generateICLora(request: ICLoraRequest, priority: String = "normal") async throws -> QueueSubmitResponse {
        return try await post("/api/v1/generate/ic-lora?priority=\(priority)", body: request)
    }

    func getJobStatus(jobId: String) async throws -> JobStatus {
        return try await get("/api/v1/queue/\(jobId)")
    }

    func cancelJob(jobId: String) async throws -> CancelResponse {
        return try await post("/api/v1/queue/\(jobId)/cancel", body: EmptyBody())
    }

    // MARK: - Queue Management

    func getQueue() async throws -> [QueueEntry] {
        let response: QueueResponse = try await get("/api/v1/queue")
        return response.jobs
    }

    func changeJobPriority(jobId: String, priority: String) async throws -> SuccessResponse {
        struct Body: Encodable { let priority: String }
        return try await post("/api/v1/queue/\(jobId)/priority", body: Body(priority: priority))
    }

    // MARK: - Prompt Enhancement

    func enhancePrompt(prompt: String, isI2V: Bool = false) async throws -> EnhanceResponse {
        struct Body: Encodable {
            let prompt: String
            let is_i2v: Bool
        }
        return try await post("/api/v1/prompt/enhance", body: Body(prompt: prompt, is_i2v: isI2V))
    }

    // MARK: - Retake & Extend

    func generateRetake(request: RetakeRequest, priority: String = "normal") async throws -> QueueSubmitResponse {
        return try await post("/api/v1/generate/retake?priority=\(priority)", body: request)
    }

    func generateExtend(request: ExtendRequest, priority: String = "normal") async throws -> QueueSubmitResponse {
        return try await post("/api/v1/generate/extend?priority=\(priority)", body: request)
    }

    // MARK: - WebSocket Progress

    func connectProgress(jobId: String) -> AsyncStream<ProgressUpdate> {
        AsyncStream { continuation in
            let url = URL(string: "\(wsBaseURL)/ws/progress/\(jobId)")!
            let task = session.webSocketTask(with: url)
            task.resume()

            func receiveNext() {
                task.receive { result in
                    switch result {
                    case .success(let message):
                        switch message {
                        case .string(let text):
                            if let data = text.data(using: .utf8),
                               let update = try? JSONDecoder().decode(ProgressUpdate.self, from: data) {
                                continuation.yield(update)
                                if update.done == true {
                                    continuation.finish()
                                    task.cancel(with: .normalClosure, reason: nil)
                                    return
                                }
                            }
                        default:
                            break
                        }
                        receiveNext()
                    case .failure:
                        continuation.finish()
                    }
                }
            }

            receiveNext()

            continuation.onTermination = { _ in
                task.cancel(with: .normalClosure, reason: nil)
            }
        }
    }

    // MARK: - Model Management

    func listModels() async throws -> ModelListResponse {
        return try await get("/api/v1/models")
    }

    private struct ModelSelectResponse: Codable {
        let success: Bool
    }

    func selectModel(modelId: String) async throws {
        let _: ModelSelectResponse = try await post(
            "/api/v1/models/select",
            body: ModelSelectRequest(modelId: modelId)
        )
    }

    /// Store and look for models in another folder (nil: the default one). Nothing is moved.
    func setModelsFolder(_ path: String?) async throws {
        let _: ModelSelectResponse = try await post(
            "/api/v1/models/folder", body: ModelsFolderRequest(path: path), method: "PUT"
        )
    }

    func downloadModel(modelId: String) async throws -> ModelDownloadResponse {
        return try await post(
            "/api/v1/models/download",
            body: ModelDownloadRequest(modelId: modelId)
        )
    }

    func downloadStatus(downloadId: String) async throws -> DownloadStatusResponse {
        return try await get("/api/v1/models/download/\(downloadId)/status")
    }

    /// Register a local model pack directory (e.g. a pre-converted LTX-2.5 pack).
    func registerLocalModel(path: String) async throws -> ModelInfo {
        return try await post("/api/v1/models/local", body: LocalModelRequest(path: path))
    }

    /// Unregister a local pack. The backend never deletes its files.
    func unregisterLocalModel(modelId: String) async throws {
        let url = URL(string: "\(baseURL)/api/v1/models/local/\(modelId)")!
        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let body = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, body)
        }
    }

    func deleteModel(modelId: String) async throws -> ModelDeleteResponse {
        let url = URL(string: "\(baseURL)/api/v1/models/\(modelId)")!
        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let body = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, body)
        }
        return try decoder.decode(ModelDeleteResponse.self, from: data)
    }

    // MARK: - LoRA Management

    func listLoRAs() async throws -> [LoRAInfo] {
        return try await get("/api/v1/loras")
    }

    @discardableResult
    func loadLoRA(loraId: String, strength: Double = 0.7) async throws -> SuccessResponse {
        struct Body: Encodable { let lora_id: String; let strength: Double }
        return try await post("/api/v1/loras/load", body: Body(lora_id: loraId, strength: strength))
    }

    @discardableResult
    func unloadLoRA(loraId: String) async throws -> SuccessResponse {
        return try await post("/api/v1/loras/unload/\(loraId)", body: EmptyBody())
    }

    @discardableResult
    func updateLoRAStrength(loraId: String, strength: Double) async throws -> SuccessResponse {
        struct Body: Encodable { let strength: Double }
        let url = URL(string: "\(baseURL)/api/v1/loras/\(loraId)/strength")!
        var request = URLRequest(url: url)
        request.httpMethod = "PUT"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(Body(strength: strength))
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let body = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, body)
        }
        return try decoder.decode(SuccessResponse.self, from: data)
    }

    @discardableResult
    func importLoRA(sourcePath: String) async throws -> LoRAInfo {
        struct Body: Encodable { let source_path: String }
        return try await post("/api/v1/loras/import", body: Body(source_path: sourcePath))
    }

    // MARK: - Training Datasets

    func listDatasets() async throws -> [TrainingDataset] {
        return try await get("/api/v1/training/datasets")
    }

    @discardableResult
    func createDataset(id: String) async throws -> TrainingDataset {
        struct Body: Encodable { let dataset_id: String }
        return try await post("/api/v1/training/datasets", body: Body(dataset_id: id))
    }

    @discardableResult
    func uploadClip(datasetId: String, fileURL: URL) async throws -> SuccessResponse {
        let url = URL(string: "\(baseURL)/api/v1/training/datasets/\(datasetId)/clips")!
        var request = URLRequest(url: url)
        request.httpMethod = "POST"

        let boundary = UUID().uuidString
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        let fileData = try Data(contentsOf: fileURL)
        let filename = fileURL.lastPathComponent
        var body = Data()
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"\(filename)\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: application/octet-stream\r\n\r\n".data(using: .utf8)!)
        body.append(fileData)
        body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)
        request.httpBody = body

        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let responseBody = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, responseBody)
        }
        return try decoder.decode(SuccessResponse.self, from: data)
    }

    func putManifest(datasetId: String, entries: [(video: String, caption: String)]) async throws -> (warnings: [String], violations: [String: [String]]) {
        struct ManifestEntry: Encodable { let caption: String; let video: String }
        struct Body: Encodable { let entries: [ManifestEntry] }
        struct ManifestResponse: Decodable {
            let ok: Bool
            let warnings: [String]
            let violations: [String: [String]]
        }
        let body = Body(entries: entries.map { ManifestEntry(caption: $0.caption, video: $0.video) })
        let url = URL(string: "\(baseURL)/api/v1/training/datasets/\(datasetId)/manifest")!
        var request = URLRequest(url: url)
        request.httpMethod = "PUT"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(body)
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let responseBody = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, responseBody)
        }
        let decoded = try decoder.decode(ManifestResponse.self, from: data)
        return (warnings: decoded.warnings, violations: decoded.violations)
    }

    /// Why the clips of a dataset are probably too long to train on this Mac, or nil.
    func trainingMemoryWarning(datasetId: String) async throws -> String? {
        struct Response: Decodable { let warning: String? }
        let response: Response = try await get("/api/v1/training/datasets/\(datasetId)/memory-warning")
        return response.warning
    }

    @discardableResult
    func deleteDataset(id: String) async throws -> SuccessResponse {
        let url = URL(string: "\(baseURL)/api/v1/training/datasets/\(id)")!
        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let responseBody = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, responseBody)
        }
        return try decoder.decode(SuccessResponse.self, from: data)
    }

    // MARK: - Training Runs

    func preflight(_ config: TrainingConfigRequest) async throws -> PreflightResult {
        // First-run preflight preprocesses the whole dataset + probes the model,
        // which can take several minutes — well beyond the 60s default timeout.
        return try await post("/api/v1/training/preflight", body: config, timeout: 1800)
    }

    func startRun(_ config: TrainingConfigRequest) async throws -> (runId: String, jobId: String) {
        struct StartRunResponse: Decodable { let run_id: String; let job_id: String }
        let response: StartRunResponse = try await post("/api/v1/training/runs", body: config)
        return (runId: response.run_id, jobId: response.job_id)
    }

    @discardableResult
    func cancelRun(id: String) async throws -> SuccessResponse {
        return try await post("/api/v1/training/runs/\(id)/cancel", body: EmptyBody())
    }

    func listRuns() async throws -> [TrainingRun] {
        return try await get("/api/v1/training/runs")
    }

    @discardableResult
    func deleteRun(id: String) async throws -> SuccessResponse {
        let url = URL(string: "\(baseURL)/api/v1/training/runs/\(id)")!
        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let responseBody = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, responseBody)
        }
        return try decoder.decode(SuccessResponse.self, from: data)
    }

    // MARK: - Training WebSocket

    func connectTraining(jobId: String, onEvent: @escaping (TrainingEvent) -> Void) -> AsyncStream<TrainingEvent> {
        AsyncStream { continuation in
            let url = URL(string: "\(wsBaseURL)/ws/progress/\(jobId)")!
            let task = session.webSocketTask(with: url)
            task.resume()

            func receiveNext() {
                task.receive { result in
                    switch result {
                    case .success(let message):
                        switch message {
                        case .string(let text):
                            if let data = text.data(using: .utf8),
                               let event = try? JSONDecoder().decode(TrainingEvent.self, from: data) {
                                onEvent(event)
                                continuation.yield(event)
                                if case .done = event {
                                    continuation.finish()
                                    task.cancel(with: .normalClosure, reason: nil)
                                    return
                                }
                                if case .error = event {
                                    continuation.finish()
                                    task.cancel(with: .normalClosure, reason: nil)
                                    return
                                }
                            }
                        default:
                            break
                        }
                        receiveNext()
                    case .failure:
                        continuation.finish()
                    }
                }
            }

            receiveNext()

            continuation.onTermination = { _ in
                task.cancel(with: .normalClosure, reason: nil)
            }
        }
    }

    // MARK: - History

    func fetchHistory() async throws -> [HistoryEntry] {
        return try await get("/api/v1/history")
    }

    @discardableResult
    func deleteHistoryItem(jobId: String) async throws -> SuccessResponse {
        let url = URL(string: "\(baseURL)/api/v1/history/\(jobId)")!
        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let body = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, body)
        }
        return try decoder.decode(SuccessResponse.self, from: data)
    }

    // MARK: - Presets

    func listPresets() async throws -> [GenerationPreset] {
        return try await get("/api/v1/presets")
    }

    func createPreset(name: String, params: PresetParams) async throws -> GenerationPreset {
        return try await post("/api/v1/presets", body: CreatePresetRequest(name: name, params: params))
    }

    @discardableResult
    func deletePreset(presetId: String) async throws -> SuccessResponse {
        let url = URL(string: "\(baseURL)/api/v1/presets/\(presetId)")!
        var request = URLRequest(url: url)
        request.httpMethod = "DELETE"
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let body = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, body)
        }
        return try decoder.decode(SuccessResponse.self, from: data)
    }

    // MARK: - Export

    func exportVideo(request: ExportVideoRequest) async throws -> PathResponse {
        return try await post("/api/v1/export/video", body: request)
    }

    func exportFCPXML(request: ExportFCPXMLRequest) async throws -> PathResponse {
        return try await post("/api/v1/export/fcpxml", body: request)
    }

    // MARK: - HTTP Helpers

    private func get<T: Decodable>(_ path: String) async throws -> T {
        let url = URL(string: "\(baseURL)\(path)")!
        let (data, response) = try await session.data(from: url)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            let body = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, body)
        }
        return try decoder.decode(T.self, from: data)
    }

    private func post<B: Encodable, T: Decodable>(
        _ path: String, body: B, timeout: TimeInterval? = nil, method: String = "POST"
    ) async throws -> T {
        let url = URL(string: "\(baseURL)\(path)")!
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let timeout { request.timeoutInterval = timeout }
        request.httpBody = try JSONEncoder().encode(body)
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            if code == 428, let refusal = try? decoder.decode(MissingModelsResponse.self, from: data) {
                throw BackendError.modelsMissing(refusal.detail)
            }
            let body = String(data: data, encoding: .utf8) ?? "(no body)"
            throw BackendError.requestFailed(code, body)
        }
        return try decoder.decode(T.self, from: data)
    }
}

struct SuccessResponse: Decodable {
    let success: Bool
    let message: String
}

enum BackendError: LocalizedError {
    case requestFailed(Int, String)
    /// The request needs models that are not on this Mac; nothing was downloaded.
    case modelsMissing(MissingModels)

    var errorDescription: String? {
        switch self {
        case .modelsMissing(let missing): return missing.message
        case .requestFailed(let code, let body):
            return Self.detail(in: body) ?? "HTTP \(code): \(body)"
        }
    }

    /// The backend explains its refusals in a `detail` text: show it instead of the raw JSON.
    private static func detail(in body: String) -> String? {
        struct Refusal: Decodable { let detail: String }
        return (try? JSONDecoder().decode(Refusal.self, from: Data(body.utf8)))?.detail
    }
}

private struct EmptyBody: Encodable {}

/// A single history entry as returned by GET /api/v1/history.
struct HistoryEntry: Decodable {
    let jobId: String
    let prompt: String
    let outputPath: String
    let durationSeconds: Double
    let generationTimeSeconds: Double?
    let width: Int
    let height: Int
    let numFrames: Int
    let fps: Int
    let seed: Int
    let generationType: String
    let createdAt: String

    enum CodingKeys: String, CodingKey {
        case prompt, width, height, fps, seed
        case jobId = "job_id"
        case outputPath = "output_path"
        case durationSeconds = "duration_seconds"
        case generationTimeSeconds = "generation_time_seconds"
        case numFrames = "num_frames"
        case generationType = "generation_type"
        case createdAt = "created_at"
    }
}
