import Foundation
import SwiftUI

// MARK: - Supporting Types

struct ManifestRow: Identifiable {
    let id = UUID()
    var video: String
    var caption: String
}

// MARK: - TrainingViewModel

@MainActor
final class TrainingViewModel: ObservableObject {

    // MARK: - Dataset State

    @Published var datasets: [TrainingDataset] = []
    @Published var selectedDatasetId: String? {
        didSet {
            guard selectedDatasetId != oldValue else { return }
            // Both are about the previous dataset
            memoryWarning = nil
            preflight = nil
        }
    }
    @Published var manifestRows: [ManifestRow] = []
    @Published var manifestWarnings: [String] = []
    /// Set when the clips are probably too long to train with the memory of this Mac.
    @Published var memoryWarning: String?

    // MARK: - Run State

    @Published var runs: [TrainingRun] = []

    // MARK: - Live Training Progress

    @Published var liveStatus: String = ""
    @Published var liveStep: Int = 0
    @Published var liveTotal: Int = 0
    @Published var livePeakGb: Double = 0
    /// Per-optimizer-step training loss of the current run, for the loss curve.
    @Published var lossHistory: [LossPoint] = []
    @Published var liveLr: Double = 0

    struct LossPoint: Identifiable {
        let step: Int
        let loss: Double
        var id: Int { step }
    }
    @Published var isTraining: Bool = false

    // MARK: - Preflight

    @Published var preflight: PreflightResult?

    // MARK: - Config Inputs

    @Published var lowRam: Bool = false {
        didSet { applyDefaults(lowRam: lowRam) }
    }
    @Published var rank: Int = 64
    @Published var steps: Int = 500

    // MARK: - Error

    @Published var errorMessage: String?
    /// False when the selected video model cannot be trained (LTX-2.5: trainer is 2.3-only).
    @Published var trainingSupported: Bool = true

    // MARK: - Private

    /// The run/job IDs of the active training run, stored so cancel works.
    private var activeRunId: String?
    private var activeJobId: String?

    // MARK: - Datasets

    /// Refresh whether the selected video model supports LoRA training.
    func loadModelSupport(using service: BackendService) async {
        guard let response = try? await service.listModels() else { return }
        let selected = response.models.first {
            $0.modelType == "video_generator" && $0.hfRepo == response.selectedVideoModel
        }
        trainingSupported = selected?.capabilities?.training ?? true
    }

    func loadDatasets(using service: BackendService) async {
        do {
            datasets = try await service.listDatasets()
        } catch {
            errorMessage = "Failed to load datasets: \(error.localizedDescription)"
        }
    }

    func createDataset(_ id: String, using service: BackendService) async {
        do {
            let dataset = try await service.createDataset(id: id)
            datasets.append(dataset)
            selectedDatasetId = dataset.id
        } catch {
            errorMessage = "Failed to create dataset: \(error.localizedDescription)"
        }
    }

    /// Upload each URL as a clip, then refresh manifestRows from the uploaded filenames.
    func addClips(_ urls: [URL], using service: BackendService) async {
        guard let datasetId = selectedDatasetId else {
            errorMessage = "Select a dataset before adding clips."
            return
        }
        for url in urls {
            do {
                try await service.uploadClip(datasetId: datasetId, fileURL: url)
                let filename = url.lastPathComponent
                // Auto-detect a sidecar caption file (<stem>.txt next to the clip).
                let caption = Self.sidecarCaption(for: url)
                if let idx = manifestRows.firstIndex(where: { $0.video == filename }) {
                    // Fill in a caption if the existing row has none.
                    if manifestRows[idx].caption.isEmpty { manifestRows[idx].caption = caption }
                } else {
                    manifestRows.append(ManifestRow(video: filename, caption: caption))
                }
            } catch {
                errorMessage = "Failed to upload \(url.lastPathComponent): \(error.localizedDescription)"
            }
        }
        await loadMemoryWarning(using: service)
    }

    func loadMemoryWarning(using service: BackendService) async {
        guard let datasetId = selectedDatasetId else { return }
        let warning = try? await service.trainingMemoryWarning(datasetId: datasetId)
        // Another dataset may have been selected meanwhile
        if selectedDatasetId == datasetId { memoryWarning = warning }
    }

    /// Reads a sidecar caption file (`<stem>.txt`) next to a dropped clip, if present.
    /// Returns an empty string when there is no sidecar or it cannot be read.
    static func sidecarCaption(for clipURL: URL) -> String {
        let txtURL = clipURL.deletingPathExtension().appendingPathExtension("txt")
        let scoped = clipURL.startAccessingSecurityScopedResource()
        defer { if scoped { clipURL.stopAccessingSecurityScopedResource() } }
        guard let text = try? String(contentsOf: txtURL, encoding: .utf8) else { return "" }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Write the current manifestRows to the backend and store any returned warnings.
    func saveManifest(using service: BackendService) async {
        guard let datasetId = selectedDatasetId else {
            errorMessage = "Select a dataset before saving the manifest."
            return
        }
        do {
            let entries = manifestRows.map { (video: $0.video, caption: $0.caption) }
            let result = try await service.putManifest(datasetId: datasetId, entries: entries)
            manifestWarnings = result.warnings
        } catch {
            errorMessage = "Failed to save manifest: \(error.localizedDescription)"
        }
    }

    func deleteDataset(_ id: String, using service: BackendService) async {
        do {
            try await service.deleteDataset(id: id)
            datasets.removeAll { $0.id == id }
            if selectedDatasetId == id {
                selectedDatasetId = nil
                manifestRows = []
                manifestWarnings = []
            }
        } catch {
            errorMessage = "Failed to delete dataset: \(error.localizedDescription)"
        }
    }

    // MARK: - Runs

    func loadRuns(using service: BackendService) async {
        do {
            runs = try await service.listRuns()
        } catch {
            errorMessage = "Failed to load runs: \(error.localizedDescription)"
        }
    }

    func deleteRun(_ run: TrainingRun, using service: BackendService) async {
        do {
            try await service.deleteRun(id: run.runId)
            runs.removeAll { $0.runId == run.runId }
        } catch {
            errorMessage = "Failed to delete run: \(error.localizedDescription)"
        }
    }

    // MARK: - Preflight

    func runPreflight(using service: BackendService) async {
        guard let datasetId = selectedDatasetId else {
            errorMessage = "Select a dataset before running preflight."
            return
        }
        let config = TrainingConfigRequest(
            datasetId: datasetId,
            lowRam: lowRam,
            rank: rank,
            steps: steps,
            learningRate: nil,
            seed: nil
        )
        preflight = nil
        errorMessage = nil
        do {
            let result = try await service.preflight(config)
            if selectedDatasetId == datasetId { preflight = result }
        } catch {
            errorMessage = "Preflight failed: \(error.localizedDescription)"
        }
    }

    // MARK: - Training

    /// Start a training run. Stores `steps` as `liveTotal` because the backend
    /// never sends a non-zero `total` in step events — progress must be computed
    /// from the submitted config's step count.
    func startTraining(using service: BackendService) async {
        guard let datasetId = selectedDatasetId else {
            errorMessage = "Select a dataset before training."
            return
        }
        guard !isTraining else { return }

        let config = TrainingConfigRequest(
            datasetId: datasetId,
            lowRam: lowRam,
            rank: rank,
            steps: steps,
            learningRate: nil,
            seed: nil
        )

        // Store the submitted step count before we start, so progress shows before the first step event.
        liveTotal = steps
        liveStep = 0
        livePeakGb = 0
        lossHistory = []
        liveLr = 0
        liveStatus = "Starting…"
        isTraining = true
        errorMessage = nil

        do {
            let (runId, jobId) = try await service.startRun(config)
            activeRunId = runId
            activeJobId = jobId

            for await event in service.connectTraining(jobId: jobId, onEvent: { _ in }) {
                switch event {
                case .status(let message):
                    liveStatus = message

                case .step(let stepNum, let total, let loss, let lr, let peakMem):
                    if total > 0 { liveTotal = total }
                    liveStep = stepNum
                    livePeakGb = peakMem
                    liveLr = lr
                    if loss.isFinite {
                        lossHistory.append(LossPoint(step: stepNum, loss: loss))
                        liveStatus = String(format: "Step %d / %d · loss %.4f", stepNum, liveTotal, loss)
                    } else {
                        liveStatus = "Step \(stepNum) / \(liveTotal)"
                    }

                case .sample:
                    // Sample preview path — no action needed at VM level.
                    break

                case .done:
                    liveStatus = "Done"
                    isTraining = false
                    activeRunId = nil
                    activeJobId = nil
                    await loadRuns(using: service)

                case .error(let message):
                    errorMessage = message
                    liveStatus = "Error"
                    isTraining = false
                    activeRunId = nil
                    activeJobId = nil
                    await loadRuns(using: service)
                }
            }

            // Stream finished without a done/error event (e.g. connection closed).
            if isTraining {
                isTraining = false
                activeRunId = nil
                activeJobId = nil
                await loadRuns(using: service)
            }

        } catch {
            errorMessage = "Training failed: \(error.localizedDescription)"
            liveStatus = "Error"
            isTraining = false
            activeRunId = nil
            activeJobId = nil
        }
    }

    func cancelTraining(using service: BackendService) async {
        guard let runId = activeRunId else { return }
        do {
            try await service.cancelRun(id: runId)
            isTraining = false
            liveStatus = "Cancelled"
            activeRunId = nil
            activeJobId = nil
            await loadRuns(using: service)
        } catch {
            errorMessage = "Cancel failed: \(error.localizedDescription)"
        }
    }

    // MARK: - Defaults

    /// Set rank/steps presets based on low-RAM mode.
    func applyDefaults(lowRam: Bool) {
        if lowRam {
            rank = 32
            steps = 300
        } else {
            rank = 64
            steps = 500
        }
    }
}
