import AppKit
import UniformTypeIdentifiers

private let accent = NSColor(srgbRed: 0.75, green: 0.96, blue: 0.54, alpha: 1)
private let formats = ["wav", "flac", "m4a", "mp3", "aif", "aiff"]

final class DropView: NSView {
    var receive: ((URL) -> Void)?
    override var isFlipped: Bool { true }

    private func file(_ sender: NSDraggingInfo) -> URL? {
        guard receive != nil,
              let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self]) as? [URL],
              urls.count == 1, let url = urls.first, url.isFileURL,
              formats.contains(url.pathExtension.lowercased()) else { return nil }
        return url
    }
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        guard file(sender) != nil else { return [] }
        layer?.borderWidth = 2
        return .copy
    }
    override func draggingExited(_ sender: NSDraggingInfo?) { layer?.borderWidth = 0 }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        layer?.borderWidth = 0
        guard let url = file(sender) else { return false }
        receive?(url)
        return true
    }
}

final class Splitter: NSObject, NSApplicationDelegate {
    private let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 540, height: 350),
        styleMask: [.titled, .closable, .miniaturizable], backing: .buffered, defer: false)
    private let view = DropView()
    private let bar = NSProgressIndicator()
    private let title = NSTextField(labelWithString: "")
    private let status = NSTextField(wrappingLabelWithString: "")
    private let percent = NSTextField(labelWithString: "")
    private let action = NSButton()
    private let reveal = NSButton()
    private var task: Process?
    private var result: URL?
    private var cancelling = false
    private var errorMessage: String?
    private var lastLog = ""

    func applicationDidFinishLaunching(_ notification: Notification) {
        let menu = NSMenu(), main = NSMenu()
        menu.addItem(withTitle: "器乐分轨", action: nil, keyEquivalent: "").submenu = main
        main.addItem(withTitle: "关闭窗口", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        main.addItem(withTitle: "退出器乐分轨", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        NSApp.mainMenu = menu
        window.title = "器乐分轨"
        window.appearance = NSAppearance(named: .darkAqua)
        window.isReleasedWhenClosed = false
        window.contentView = view
        view.wantsLayer = true
        view.layer?.backgroundColor = NSColor(white: 0.089, alpha: 1).cgColor
        view.layer?.borderColor = accent.cgColor
        view.registerForDraggedTypes([.fileURL])
        let icon = NSImageView(frame: NSRect(x: 22, y: 21, width: 60, height: 60))
        icon.image = NSApp.applicationIconImage
        view.addSubview(icon)
        let heading = NSTextField(labelWithString: "器乐分轨")
        heading.font = .systemFont(ofSize: 23, weight: .semibold)
        add(heading, 93, 21, 390, 32)
        let caption = NSTextField(labelWithString: "Demucs  +  Basic Pitch   /   本机处理")
        caption.font = .systemFont(ofSize: 12, weight: .medium)
        caption.textColor = accent
        add(caption, 94, 57, 400, 19)
        let rule = NSBox()
        rule.boxType = .separator
        add(rule, 28, 97, 484, 1)
        title.font = .systemFont(ofSize: 16, weight: .medium)
        title.lineBreakMode = .byTruncatingMiddle
        add(title, 28, 119, 418, 25)
        percent.alignment = .right
        percent.font = .monospacedDigitSystemFont(ofSize: 14, weight: .medium)
        percent.textColor = accent
        add(percent, 447, 121, 65, 22)
        bar.isIndeterminate = false
        bar.maxValue = 100
        bar.style = .bar
        add(bar, 28, 153, 484, 12)
        status.font = .systemFont(ofSize: 13)
        status.maximumNumberOfLines = 2
        add(status, 28, 174, 484, 43)
        action.target = self
        action.action = #selector(chooseOrCancel)
        action.bezelStyle = .rounded
        action.controlSize = .large
        action.keyEquivalent = "\r"
        add(action, 22, 217, 197, 42)
        reveal.title = "在 Finder 中显示"
        reveal.target = self
        reveal.action = #selector(showFiles)
        reveal.bezelStyle = .rounded
        reveal.controlSize = .large
        add(reveal, 220, 217, 179, 42)
        let foot = NSTextField(wrappingLabelWithString:
            "吉他、钢琴、贝斯、鼓组、人声、其他伴奏各一轨，鼓组另附三条估算轨。\n混音分离可能残留其他声部。完成后自动打开分轨试听页。")
        foot.font = .systemFont(ofSize: 12)
        foot.textColor = .secondaryLabelColor
        add(foot, 28, 281, 490, 54)
        title.stringValue = "拖入一首可用于分轨的本地歌曲"
        status.stringValue = "支持 WAV、FLAC、MP3、M4A 和 AIFF。\n在应用旁生成试听页、FLAC、MIDI 和解析数据。"
        ready()
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func add(_ item: NSView, _ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat) {
        item.frame = NSRect(x: x, y: y, width: w, height: h)
        view.addSubview(item)
    }

    private func ready() {
        task = nil
        cancelling = false
        action.title = result == nil ? "选择歌曲并解析…" : "解析下一首…"
        action.isEnabled = true
        action.keyEquivalent = "\r"
        reveal.isHidden = result == nil
        view.receive = { [weak self] url in self?.start(url) }
    }

    @objc private func showFiles() {
        if let result { NSWorkspace.shared.activateFileViewerSelecting([result]) }
    }

    @objc private func chooseOrCancel() {
        if let task {
            guard task.isRunning, !cancelling else { return }
            cancelling = true
            action.isEnabled = false
            status.stringValue = "正在取消并清理临时文件…"
            task.terminate()
            return
        }
        let panel = NSOpenPanel()
        panel.title = "选择可用于分轨的本地音频"
        panel.prompt = "开始分轨"
        panel.allowedContentTypes = formats.compactMap { UTType(filenameExtension: $0) }
        panel.beginSheetModal(for: window) { [weak self] reply in
            if reply == .OK, let file = panel.url { self?.start(file) }
        }
    }

    private func start(_ url: URL) {
        guard task == nil else { return }
        errorMessage = nil
        lastLog = ""
        result = nil
        bar.doubleValue = 0
        percent.stringValue = "0%"
        title.stringValue = url.lastPathComponent
        status.textColor = .labelColor
        status.stringValue = "正在准备本地模型…"
        action.title = "取消分轨"
        action.keyEquivalent = ""
        reveal.isHidden = true
        view.receive = nil
        let files = FileManager.default
        guard let runtime = Bundle.main.url(forResource: "python-runtime", withExtension: nil),
              let pythonPath = try? String(contentsOf: runtime, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines), !pythonPath.isEmpty else {
            fail("缺少 Python 运行环境信息，请在本机重新构建。")
            return
        }
        let python = URL(fileURLWithPath: pythonPath)
        guard files.isExecutableFile(atPath: python.path) else {
            fail("找不到本机 Python 3.12。请在本机重新构建。")
            return
        }
        guard let engine = Bundle.main.resourceURL?.appendingPathComponent("engine"),
              files.isReadableFile(atPath: engine.appendingPathComponent("player.html").path) else {
            fail("应用内缺少试听模板。")
            return
        }
        let process = Process()
        let pipe = Pipe()
        process.executableURL = python
        process.currentDirectoryURL = engine
        process.arguments = ["-I", "-B", "-u", engine.appendingPathComponent("split.py").path,
                             url.path, Bundle.main.bundleURL.deletingLastPathComponent().path]
        process.standardOutput = pipe
        process.standardError = pipe
        do { try process.run() } catch { fail(error.localizedDescription); return }
        task = process
        // 保留跨缓冲区的 UTF-8 文本，读取到 EOF 后再结算，避免丢失最后的文件路径。
        DispatchQueue.global(qos: .userInitiated).async {
            let input = pipe.fileHandleForReading
            var pending = Data()
            while true {
                let data = input.availableData
                if data.isEmpty { break }
                pending.append(data)
                while let end = pending.firstIndex(of: 10) {
                    let line = String(decoding: pending[..<end], as: UTF8.self)
                    pending.removeSubrange(...end)
                    DispatchQueue.main.async { self.update(line) }
                }
            }
            process.waitUntilExit()
            DispatchQueue.main.async { self.finish(process.terminationStatus) }
        }
    }

    private func update(_ line: String) {
        let fields = line.split(separator: "|", maxSplits: 1)
        guard fields.count == 2, let value = Int(fields[0]) else {
            if !line.isEmpty { lastLog = String(line.prefix(180)) }
            return
        }
        let message = String(fields[1])
        if value == 100 { result = URL(fileURLWithPath: message); return }
        if value < 0 { errorMessage = message; return }
        if cancelling { return }
        percent.stringValue = "\(value)%"
        bar.doubleValue = Double(value)
        status.stringValue = message
    }

    private func fail(_ message: String) {
        result = nil
        percent.stringValue = ""
        status.stringValue = message
        status.toolTip = message
        status.textColor = .systemOrange
        ready()
    }

    private func finish(_ code: Int32) {
        guard code == 0, let result, FileManager.default.fileExists(atPath: result.path) else {
            if cancelling || code == 130 {
                bar.doubleValue = 0
                fail("已取消分轨，原始文件未改动。")
            } else {
                fail(errorMessage ?? (lastLog.isEmpty ? "分轨被中断，退出码 \(code)。" : lastLog))
            }
            return
        }
        bar.doubleValue = 100
        percent.stringValue = "100%"
        status.stringValue = "分轨完成，已生成本地试听页和 FLAC 文件。"
        ready()
        if !NSWorkspace.shared.open(result) {
            status.stringValue = "分轨完成。请在 Finder 中用浏览器打开「分轨试听.html」。"
            showFiles()
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) {
        if let task, task.isRunning, !cancelling { task.terminate() }
    }
}

let app = NSApplication.shared
let controller = Splitter()
app.setActivationPolicy(.regular)
app.delegate = controller
app.run()
