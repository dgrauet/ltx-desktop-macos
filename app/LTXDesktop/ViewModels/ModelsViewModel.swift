import Foundation
import Combine

/// ViewModel for the Models management tab in Settings.
/// Handles listing, downloading, and deleting AI models.
@MainActor
class ModelsViewModel: ObservableObject {
    @Published var models: [ModelInfo] = []
    @Published var totalDiskGb: Double = 0.0
    @Published var selectedVideoModel: String? // HF repo ID
    @Published var modelsFolder: String = ""
    @Published var modelsFolderAvailable: Bool = true
    @Published var modelsFolderIsDefault: Bool = true
    @Published var isLoading: Bool = false
    @Published var errorMessage: String?

    /// Downloads by model ID. A failed one stays until it is started again or dismissed.
    @Published var downloads: [String: DownloadState] = [:]

    /// Model pending delete confirmation
    @Published var modelPendingDelete: ModelInfo?

    struct DownloadState {
        let name: String
        /// Last answer of the backend; nil before the first one.
        var last: DownloadStatusResponse?
        /// Why it stopped; nil while it runs.
        var error: String?
    }

    private var pollTimers: [String: Task<Void, Never>] = [:]

    func loadModels(service: BackendService) {
        isLoading = true
        errorMessage = nil
        Task {
            do {
                let response = try await service.listModels()
                self.models = response.models
                self.totalDiskGb = response.totalDiskGb
                self.selectedVideoModel = response.selectedVideoModel
                self.modelsFolder = response.modelsFolder
                self.modelsFolderAvailable = response.modelsFolderAvailable
                self.modelsFolderIsDefault = response.modelsFolderIsDefault
            } catch {
                self.errorMessage = "Failed to load models: \(error.localizedDescription)"
            }
            self.isLoading = false
        }
    }

    func startDownload(modelId: String, name: String, service: BackendService) {
        guard !isDownloading(modelId) else { return }
        errorMessage = nil
        Task {
            do {
                let response = try await service.downloadModel(modelId: modelId)
                self.downloads[modelId] = DownloadState(name: name)
                self.startPollingProgress(
                    modelId: modelId, downloadId: response.downloadId, service: service
                )
            } catch {
                self.errorMessage = "Failed to start download: \(error.localizedDescription)"
            }
        }
    }

    func deleteModel(modelId: String, service: BackendService) {
        errorMessage = nil
        Task {
            do {
                _ = try await service.deleteModel(modelId: modelId)
                self.loadModels(service: service)
            } catch {
                self.errorMessage = "Failed to delete model: \(error.localizedDescription)"
            }
        }
    }

    /// Store and look for models in another folder; nil goes back to the default one.
    func setModelsFolder(_ path: String?, service: BackendService) {
        errorMessage = nil
        Task {
            do {
                try await service.setModelsFolder(path)
                self.loadModels(service: service)
            } catch {
                self.errorMessage = "Could not change the models folder: \(error.localizedDescription)"
            }
        }
    }

    func registerLocalModel(path: String, service: BackendService) {
        errorMessage = nil
        Task {
            do {
                _ = try await service.registerLocalModel(path: path)
                self.loadModels(service: service)
            } catch {
                self.errorMessage = "Could not add local model: \(error.localizedDescription)"
            }
        }
    }

    func unregisterLocalModel(modelId: String, service: BackendService) {
        errorMessage = nil
        Task {
            do {
                try await service.unregisterLocalModel(modelId: modelId)
                self.loadModels(service: service)
            } catch {
                self.errorMessage = "Could not remove local model: \(error.localizedDescription)"
            }
        }
    }

    func selectModel(modelId: String, service: BackendService) {
        errorMessage = nil
        Task {
            do {
                try await service.selectModel(modelId: modelId)
                self.loadModels(service: service)
            } catch {
                self.errorMessage = "Failed to select model: \(error.localizedDescription)"
            }
        }
    }

    func isSelected(_ model: ModelInfo) -> Bool {
        model.hfRepo == selectedVideoModel
    }

    func confirmDelete(model: ModelInfo) {
        modelPendingDelete = model
    }

    func cancelDelete() {
        modelPendingDelete = nil
    }

    func isDownloading(_ modelId: String) -> Bool {
        guard let state = downloads[modelId] else { return false }
        return state.error == nil
    }

    /// IDs of the downloads to show, in a stable order. With a model, only its own: itself and the
    /// parts of it that some modes need, whose IDs start with the ID of the model.
    func downloadIds(of modelId: String? = nil) -> [String] {
        downloads.keys.sorted().filter { id in
            guard let modelId else { return true }
            return id == modelId || id.hasPrefix("\(modelId):")
        }
    }

    func dismissFailedDownload(_ modelId: String) {
        guard !isDownloading(modelId) else { return }
        downloads.removeValue(forKey: modelId)
    }

    // MARK: - Progress Polling

    private func startPollingProgress(
        modelId: String,
        downloadId: String,
        service: BackendService
    ) {
        pollTimers[modelId]?.cancel()
        pollTimers[modelId] = Task {
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_500_000_000) // 1.5s
                guard !Task.isCancelled else { break }

                do {
                    let status = try await service.downloadStatus(downloadId: downloadId)
                    self.downloads[modelId]?.last = status

                    if status.status == "completed" {
                        self.downloads.removeValue(forKey: modelId)
                        self.loadModels(service: service)
                        break
                    } else if status.status == "failed" {
                        self.downloads[modelId]?.error = status.error ?? "Unknown error"
                        break
                    }
                } catch BackendError.requestFailed(404, _) {
                    // A new backend process does not know the downloads of the previous one.
                    self.downloads[modelId]?.error = "The engine restarted during the download."
                    break
                } catch {
                    // Polling error, retry on next tick
                }
            }
        }
    }

    func stopAllPolling() {
        for (_, task) in pollTimers {
            task.cancel()
        }
        pollTimers.removeAll()
    }

    deinit {
        for (_, task) in pollTimers {
            task.cancel()
        }
    }
}
