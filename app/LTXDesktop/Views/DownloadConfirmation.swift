import SwiftUI

/// Asks before downloading what a request needs, wherever the request comes from.
private struct DownloadConfirmation: ViewModifier {
    @EnvironmentObject private var backendService: BackendService
    @EnvironmentObject private var modelsVM: ModelsViewModel

    @Binding var missing: MissingModels?
    let onChooseModel: (() -> Void)?

    func body(content: Content) -> some View {
        content.alert(
            "Download needed",
            isPresented: Binding(get: { missing != nil }, set: { if !$0 { missing = nil } }),
            presenting: missing
        ) { missing in
            if missing.fits {
                Button("Download \(MissingModels.label(missing.totalGb))") {
                    for model in missing.toDownload {
                        modelsVM.startDownload(modelId: model.id, name: model.name, service: backendService)
                    }
                }
            }
            if missing.needsVideoModel, let onChooseModel {
                Button("Choose Another Model…") { onChooseModel() }
            }
            Button("Cancel", role: .cancel) {}
        } message: { missing in
            Text(message(missing))
        }
    }

    private func message(_ missing: MissingModels) -> String {
        let list = missing.toDownload
            .map { "\($0.name): \(MissingModels.label($0.sizeGb))" }
            .joined(separator: "\n")
        let space = "Free disk space: \(MissingModels.label(missing.freeGb))."
        return "Not on this Mac yet:\n\(list)\n\n"
            + (missing.fits ? space : "\(space) That is not enough to download \(MissingModels.label(missing.totalGb)).")
    }
}

extension View {
    func downloadConfirmation(
        _ missing: Binding<MissingModels?>, onChooseModel: (() -> Void)? = nil
    ) -> some View {
        modifier(DownloadConfirmation(missing: missing, onChooseModel: onChooseModel))
    }
}

/// Shown while models download. No percentage: the backend does not report a real one.
struct DownloadStatusView: View {
    @EnvironmentObject private var modelsVM: ModelsViewModel

    var body: some View {
        if !modelsVM.activeDownloads.isEmpty {
            VStack(alignment: .leading, spacing: 6) {
                ProgressView().progressViewStyle(.linear)
                Text("Downloading \(modelsVM.downloadingNames.joined(separator: " and ")). Keep the app open; you can generate when it is finished.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        } else if let error = modelsVM.errorMessage {
            Text("Models: \(error)")
                .foregroundStyle(.red)
                .font(.caption)
        }
    }
}
