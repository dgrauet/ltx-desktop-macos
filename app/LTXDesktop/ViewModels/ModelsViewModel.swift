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

    /// Tracks active downloads: model_id -> (download_id, progress, status)
    @Published var activeDownloads: [String: DownloadState] = [:]

    /// Model pending delete confirmation
    @Published var modelPendingDelete: ModelInfo?

    struct DownloadState {
        let downloadId: String
        let name: String
        var progress: Double
        var status: String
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
        guard activeDownloads[modelId] == nil else { return }
        errorMessage = nil
        Task {
            do {
                let response = try await service.downloadModel(modelId: modelId)
                self.activeDownloads[modelId] = DownloadState(
                    downloadId: response.downloadId,
                    name: name,
                    progress: 0.0,
                    status: "pending"
                )
                self.startPollingProgress(
                    modelId: modelId,
                    downloadId: response.downloadId,
                    name: name,
                    service: service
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
        guard let state = activeDownloads[modelId] else { return false }
        return state.status == "pending" || state.status == "downloading"
    }

    /// Names of the models being downloaded, for a one-line status outside Settings.
    var downloadingNames: [String] {
        activeDownloads.sorted { $0.key < $1.key }.map(\.value.name)
    }

    func downloadProgress(_ modelId: String) -> Double {
        activeDownloads[modelId]?.progress ?? 0.0
    }

    // MARK: - Progress Polling

    private func startPollingProgress(
        modelId: String,
        downloadId: String,
        name: String,
        service: BackendService
    ) {
        pollTimers[modelId]?.cancel()
        pollTimers[modelId] = Task {
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_500_000_000) // 1.5s
                guard !Task.isCancelled else { break }

                do {
                    let status = try await service.downloadStatus(downloadId: downloadId)
                    self.activeDownloads[modelId] = DownloadState(
                        downloadId: downloadId,
                        name: name,
                        progress: status.progress,
                        status: status.status,
                        error: status.error
                    )

                    if status.status == "completed" {
                        self.activeDownloads.removeValue(forKey: modelId)
                        self.loadModels(service: service)
                        break
                    } else if status.status == "failed" {
                        self.errorMessage = status.error ?? "Download failed"
                        self.activeDownloads.removeValue(forKey: modelId)
                        break
                    }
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
