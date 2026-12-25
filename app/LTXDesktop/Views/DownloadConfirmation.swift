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

/// Progress of one download: running, without data for a while, or failed.
struct DownloadProgressView: View {
    @EnvironmentObject private var backendService: BackendService
    @EnvironmentObject private var modelsVM: ModelsViewModel

    let modelId: String
    var showsName = true

    var body: some View {
        if let state = modelsVM.downloads[modelId] {
            VStack(alignment: .leading, spacing: 4) {
                if showsName {
                    Text(state.name).font(.caption).fontWeight(.medium)
                }
                if state.last?.totalBytes == nil && state.error == nil {
                    ProgressView().progressViewStyle(.linear)
                } else {
                    ProgressView(value: min(max(state.last?.progress ?? 0, 0), 1))
                        .tint(tint(state))
                }
                Text(figures(state))
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
                if let error = state.error {
                    failure(state, error)
                } else if let seconds = state.last?.stalledS {
                    Label(
                        "No data received for \(seconds) s. Check your internet connection; the download goes on when data arrives again.",
                        systemImage: "wifi.exclamationmark"
                    )
                    .foregroundStyle(.orange)
                } else if state.last?.waiting == true {
                    Text("Waiting: the other download is using the connection.")
                        .foregroundStyle(.secondary)
                }
            }
            .font(.caption)
            .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func failure(_ state: ModelsViewModel.DownloadState, _ error: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Label("Download stopped: \(error)", systemImage: "exclamationmark.triangle")
                .foregroundStyle(.red)
                .lineLimit(4)
                .help(error)
                .textSelection(.enabled)
            HStack {
                Button("Try Again") {
                    modelsVM.startDownload(modelId: modelId, name: state.name, service: backendService)
                }
                Button("Dismiss") { modelsVM.dismissFailedDownload(modelId) }
                Text("Files already complete are kept.").foregroundStyle(.secondary)
            }
            .controlSize(.small)
        }
    }

    private func figures(_ state: ModelsViewModel.DownloadState) -> String {
        guard let last = state.last, let amount = last.amountLabel else {
            return state.error == nil ? "Preparing the download…" : ""
        }
        guard state.error == nil, let pace = last.paceLabel else { return amount }
        return "\(amount) · \(pace)"
    }

    private func tint(_ state: ModelsViewModel.DownloadState) -> Color {
        if state.error != nil { return .red }
        return state.last?.stalledS == nil ? .accentColor : .orange
    }
}

/// Every download, for the screens that need the models.
struct DownloadStatusView: View {
    @EnvironmentObject private var modelsVM: ModelsViewModel

    var body: some View {
        let ids = modelsVM.downloadIds()
        if !ids.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                ForEach(ids, id: \.self) { DownloadProgressView(modelId: $0) }
                if ids.contains(where: modelsVM.isDownloading) {
                    Text("Keep the app open; you can generate when the download is finished.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        if let error = modelsVM.errorMessage {
            Text("Models: \(error)")
                .foregroundStyle(.red)
                .font(.caption)
        }
    }
}
