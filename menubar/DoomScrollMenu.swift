// Menu bar app for the Doom Scroll Detector.
// Runs engine.py as a child process and shows what it reports.
// Panel style shared with sony-ult-ctl.

import AVFoundation
import Cocoa
import SwiftUI

// ── Model ─────────────────────────────────────────────────────────

/// One JSON line from engine.py.
struct Report: Decodable {
    let state: String
    var face: Bool?, head: Bool?, eyes: Bool?, phone: Bool?
    var level: Int?, seconds: Int?, tilt: Int?, alert_in: Int?
    var wait: Int?                     // seconds left to get into position
    var poses: [[Double]]?             // sent when a position has been saved
    var desk: Bool?                    // writing or reading at the table
    var image: String?                 // base64 JPEG, while the viewfinder is open
    var message: String?
}

final class UIModel: ObservableObject {
    enum Phase { case off, starting, calibrating, noFace, watching, denied, failed }
    @Published var phase = Phase.off
    @Published var face = true
    @Published var head = false
    @Published var eyes = false
    @Published var phone = false
    @Published var level = 0           // 0 fine, 1 to 3 escalating
    @Published var seconds = 0         // how long you've been looking down
    @Published var error = ""
    @Published var sound = UserDefaults.standard.object(forKey: "sound") as? Bool ?? true
    @Published var tilt = 0            // degrees the head is tipped down
    @Published var alertIn = 0         // seconds until the next warning level, 0 if none is coming
    @Published var image: NSImage?
    @Published var keepOpen = UserDefaults.standard.bool(forKey: "keepOpen")   // viewfinder stays up
    var onKeepOpen: ((Bool) -> Void)?
    @Published var camera = "None"
    var onCamera: (() -> Void)?
    var onPower: ((Bool) -> Void)?
    @Published var wait = 0
    @Published var positions = 0       // how many are saved for this camera
    @Published var justSaved = false
    @Published var desk = false
    var onDesk: ((Bool) -> Void)?
    var onAdd: (() -> Void)?

    /// The viewfinder's button: offered once the countdown starts, then lets you undo it.
    var deskButton: String? {
        guard phase == .watching else { return nil }
        return desk ? "Undo" : seconds > 0 ? "I'm writing / reading" : nil
    }
    var onClear: (() -> Void)?
    var onSound: ((Bool) -> Void)?
    var onSettings: (() -> Void)?
    var onQuit: (() -> Void)?

    var running: Bool { [.starting, .calibrating, .noFace, .watching].contains(phase) }

    var status: String {
        switch phase {
        case .off:         return "Camera off"
        case .starting:    return "Starting…"
        case .calibrating:
            if positions == 0 { return "Look at the middle of your screen" }
            return wait > 0 ? "Get into position… \(wait)" : "Hold still…"
        case .noFace:      return "Can't see you. Check the camera"
        case .denied:      return "Camera access needed"
        case .failed:      return error
        case .watching:
            if justSaved { return "Position \(positions) saved" }
            if level > 0 { return ["Posture check", "Time for a break?", "Look up and stretch"][min(level, 3) - 1] }
            if desk && seconds == 0 { return "Writing / reading" }
            return seconds > 0 ? "Looking down" : face ? "Looking good" : "You're away"
        }
    }

    /// What set it off, in plain words.
    var reason: String {
        var why: [String] = []
        if head { why.append("head down \(tilt)°") }
        if eyes { why.append("eyes down") }
        if phone { why.append("phone in view") }
        let s = why.joined(separator: ", ")
        return s.prefix(1).uppercased() + s.dropFirst()
    }

    /// Second line of the viewfinder: what happens next.
    var next: String {
        guard phase == .watching, seconds > 0 else { return phase == .watching ? reason : "" }
        guard level == 0, alertIn > 0 else { return reason }
        return "\(reason.isEmpty ? "" : reason + " · ")\(sound ? "sound" : "warning") in \(alertIn)s"
    }

    var tint: Color { Color(nsColor: levelColor(level) ?? .controlAccentColor) }

    func clear() { face = true; head = false; eyes = false; phone = false; level = 0; seconds = 0; tilt = 0; alertIn = 0; desk = false }
}

func levelColor(_ level: Int) -> NSColor? {
    level <= 0 ? nil : level == 1 ? .systemYellow : level == 2 ? .systemOrange : .systemRed
}

// ── Panel ─────────────────────────────────────────────────────────

/// Grouped rounded section.
struct Card<C: View>: View {
    @ViewBuilder let content: C
    var body: some View {
        VStack(alignment: .leading, spacing: 2) { content }
            .padding(4)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 12).fill(Color.primary.opacity(0.05)))
            .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Color.primary.opacity(0.08)))
    }
}

/// Read-only tile that fills while its signal is firing.
struct Signal: View {
    let icon: String, label: String, on: Bool, tint: Color
    var body: some View {
        VStack(spacing: 3) {
            Image(systemName: icon).font(.system(size: 12, weight: .medium)).frame(height: 15)
            Text(label).font(.system(size: 11))
        }
        .foregroundStyle(on ? Color.white : Color.primary)
        .frame(maxWidth: .infinity).padding(.vertical, 6)
        .background(RoundedRectangle(cornerRadius: 8).fill(on ? tint : Color.primary.opacity(0.06)))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label).accessibilityValue(on ? "Detected" : "Clear")
    }
}

struct RoundIcon: View {
    let name: String
    var body: some View {
        Image(systemName: name).font(.system(size: 12, weight: .semibold))
            .frame(width: 26, height: 26)
            .background(Circle().fill(Color.primary.opacity(0.1)))
    }
}

/// Small floating camera view that says what the detector sees and why.
struct Viewfinder: View {
    static let button = CGSize(width: 140, height: 26)
    @ObservedObject var m: UIModel
    var body: some View {
        ZStack(alignment: .bottomLeading) {
            Color.black
            if let i = m.image {
                Image(nsImage: i).resizable().aspectRatio(contentMode: .fill)
                    .frame(width: 256, height: 144).clipped()
            } else {
                Image(systemName: "video").font(.system(size: 20)).foregroundStyle(.white.opacity(0.5))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            VStack(alignment: .leading, spacing: 1) {
                Text(m.phase == .starting ? "Connecting to \(m.camera)…" : m.status)
                    .font(.system(size: 12, weight: .semibold))
                if !m.next.isEmpty {
                    Text(m.next).font(.system(size: 11).monospacedDigit()).opacity(0.85)
                }
            }
            .lineLimit(1).foregroundStyle(.white)
            .padding(.horizontal, 10).padding(.bottom, 8).padding(.top, 24)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(LinearGradient(colors: [.clear, .black.opacity(0.75)], startPoint: .top, endPoint: .bottom))
        }
        .frame(width: 256, height: 144)
        .overlay(alignment: .topTrailing) {
            if let label = m.deskButton {
                Button { m.onDesk?(!m.desk) } label: {
                    Text(label).font(.system(size: 11, weight: .semibold)).foregroundStyle(.black)
                        .frame(width: Self.button.width, height: Self.button.height)
                        .background(Capsule().fill(.white.opacity(0.92)))
                }
                .buttonStyle(.plain).padding(8)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12)
            .strokeBorder(m.level > 0 ? m.tint : Color.white.opacity(0.15), lineWidth: m.level > 0 ? 3 : 1))
    }
}

/// Lets you drag the viewfinder from anywhere on it.
final class DragView: NSHostingView<Viewfinder> {
    // SwiftUI swallows the click otherwise, so take it and start the drag ourselves.
    override func hitTest(_ point: NSPoint) -> NSView? { super.hitTest(point) == nil ? nil : self }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override func mouseDown(with event: NSEvent) {
        let p = event.locationInWindow, b = Viewfinder.button, m = rootView.m
        let button = NSRect(x: bounds.width - b.width - 8, y: bounds.height - b.height - 8, width: b.width, height: b.height)
        if m.deskButton != nil, button.contains(p) { m.onDesk?(!m.desk) } else { window?.performDrag(with: event) }
    }
}

struct Panel: View {
    @ObservedObject var m: UIModel
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Image(systemName: m.running ? "eye" : "eye.slash").font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(m.level > 0 ? Color.white : Color.primary)
                    .frame(width: 32, height: 32)
                    .background(Circle().fill(m.level > 0 ? m.tint : Color.primary.opacity(0.1)))
                VStack(alignment: .leading, spacing: 1) {
                    Text("Doom Scroll").font(.system(size: 13, weight: .semibold))
                    Text(m.status).font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(1)
                }
                Spacer(minLength: 0)
                if m.seconds > 0 {
                    Text(String(format: "%d:%02d", m.seconds / 60, m.seconds % 60))
                        .font(.system(size: 12, weight: .medium).monospacedDigit())
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(Capsule().fill(Color.primary.opacity(0.08)))
                }
                Toggle("Monitoring", isOn: Binding(get: { m.running }, set: { m.onPower?($0) }))
                    .toggleStyle(.switch).controlSize(.small).labelsHidden()
            }
            .padding(.horizontal, 4)

            Card {
                HStack(spacing: 4) {
                    Signal(icon: "person.fill", label: "Head", on: m.head, tint: m.tint)
                    Signal(icon: "eye.fill", label: "Eyes", on: m.eyes, tint: m.tint)
                    Signal(icon: "iphone", label: "Phone", on: m.phone, tint: m.tint)
                }
                .padding(4)
            }
            .opacity(m.phase == .watching ? 1 : 0.45)

            Card {
                HStack(spacing: 10) {
                    RoundIcon(name: m.sound ? "speaker.wave.2.fill" : "speaker.slash.fill")
                    Text("Sound").font(.system(size: 13))
                    Spacer(minLength: 0)
                    Toggle("Sound", isOn: Binding(get: { m.sound }, set: { m.sound = $0; m.onSound?($0) }))
                        .toggleStyle(.switch).controlSize(.small).labelsHidden()
                }
                .padding(.horizontal, 8).padding(.vertical, 6)

                HStack(spacing: 10) {
                    RoundIcon(name: "pip.fill")
                    Text("Keep Viewfinder Open").font(.system(size: 13))
                    Spacer(minLength: 0)
                    Toggle("Keep Viewfinder Open", isOn: Binding(get: { m.keepOpen }, set: { m.keepOpen = $0; m.onKeepOpen?($0) }))
                        .toggleStyle(.switch).controlSize(.small).labelsHidden()
                }
                .padding(.horizontal, 8).padding(.vertical, 6)

                Button { m.onCamera?() } label: {
                    HStack(spacing: 10) {
                        RoundIcon(name: "video.fill")
                        Text("Camera").font(.system(size: 13))
                        Spacer(minLength: 0)
                        Text(m.camera).font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(1)
                    }
                    .padding(.horizontal, 8).padding(.vertical, 6)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain).help("Switch to the next camera")

                // Same row in both cases, so the panel never changes height.
                HStack(spacing: 10) {
                    Button { m.phase == .denied ? m.onSettings?() : m.onAdd?() } label: {
                        HStack(spacing: 10) {
                            RoundIcon(name: m.phase == .denied ? "gearshape.fill" : "plus")
                            Text(m.phase == .denied ? "Open Camera Settings" : "Add Position").font(.system(size: 13))
                            Spacer(minLength: 0)
                            if m.positions > 0 && m.phase != .denied {
                                Text("\(m.positions) saved").font(.system(size: 11)).foregroundStyle(.secondary)
                            }
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain).help("Save how you're sitting as fine")
                    .disabled(!canAdd).opacity(canAdd ? 1 : 0.45)
                    if m.positions > 0 && m.phase != .denied {
                        Button { m.onClear?() } label: {
                            Image(systemName: "trash").font(.system(size: 11)).foregroundStyle(.secondary)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain).help("Forget all positions").accessibilityLabel("Forget all positions")
                    }
                }
                .padding(.horizontal, 8).padding(.vertical, 6)
            }

            HStack {
                Spacer()
                Button { m.onQuit?() } label: {
                    Image(systemName: "power").font(.system(size: 11, weight: .semibold))
                        .frame(width: 24, height: 24)
                        .background(Circle().fill(Color.primary.opacity(0.1)))
                }
                .buttonStyle(.plain).help("Quit").accessibilityLabel("Quit")
            }
            .padding(.horizontal, 4)
        }
        .padding(12)
        .frame(width: 300)
    }

    private var canAdd: Bool { [.watching, .noFace, .denied].contains(m.phase) }
}

/// OpenCV opens cameras by position in this list, sorted by ID.
func allCameras() -> [AVCaptureDevice] {
    (AVCaptureDevice.devices(for: .video) + AVCaptureDevice.devices(for: .muxed))
        .sorted { $0.uniqueID < $1.uniqueID }
}

/// Suspended cameras open but never send a frame: the built-in one with the lid shut.
func usableCameras() -> [AVCaptureDevice] { allCameras().filter { !$0.isSuspended } }

/// Your last choice if it's there, else the Mac's own camera, else whatever is.
func pickCamera() -> AVCaptureDevice? {
    let usable = usableCameras(), saved = UserDefaults.standard.string(forKey: "camera")
    return usable.first { $0.uniqueID == saved }
        ?? usable.first { $0.deviceType == .builtInWideAngleCamera && !$0.isContinuityCamera }
        ?? usable.first
}

// ── Sound ─────────────────────────────────────────────────────────

/// A quiet, slowly breathing chord that plays for as long as you're distracted.
final class Hum {
    static let volume: [Float] = [0, 0.08, 0.12, 0.17]   // by warning level; raise to taste
    private let player = try? AVAudioPlayer(data: Hum.wav())
    private var level = 0

    func set(_ new: Int) {
        guard new != level, let p = player else { return }
        level = new
        if new > 0 {
            p.numberOfLoops = -1
            if !p.isPlaying { p.volume = 0; p.play() }
            p.setVolume(Hum.volume[min(new, 3)], fadeDuration: 3)
        } else {
            p.setVolume(0, fadeDuration: 1)
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.1) { if self.level == 0 { p.stop() } }
        }
    }

    /// 8 seconds, mono. Every frequency fits the loop a whole number of times, so it has no seam.
    static func wav() -> Data {
        let rate = 44100, n = rate * 8
        // (Hz, loudness, swells per loop): a low A major chord, each note breathing at its own pace
        let notes: [(Double, Double, Double)] = [(220, 0.40, 1), (277.25, 0.22, 2), (329.625, 0.26, 1), (440, 0.12, 3)]
        var d = Data()
        func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        d.append(Data("RIFF".utf8)); put(UInt32(36 + n * 2)); d.append(Data("WAVEfmt ".utf8))
        put(UInt32(16)); put(UInt16(1)); put(UInt16(1)); put(UInt32(rate)); put(UInt32(rate * 2)); put(UInt16(2)); put(UInt16(16))
        d.append(Data("data".utf8)); put(UInt32(n * 2))
        for i in 0..<n {
            let t = Double(i) / Double(rate)
            let x = notes.enumerated().reduce(0.0) { sum, e in
                let (f, a, s) = e.element
                let swell = 0.7 + 0.3 * sin(2 * .pi * (s * t / 8 + Double(e.offset) / 4))
                return sum + a * swell * sin(2 * .pi * f * t)
            }
            put(Int16(x * 32000))
        }
        return d
    }
}

// ── App ───────────────────────────────────────────────────────────

final class App: NSObject, NSApplicationDelegate, NSMenuDelegate {
    let si = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    let ui = UIModel()
    private var engine: Process?
    private var input: Pipe?
    private var buffer = Data()
    private let hum = Hum()
    private var lastNeeded = Date.distantPast   // when the viewfinder last had something to show
    private var iconKey = ""
    private lazy var viewfinder: NSPanel = {
        let p = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 256, height: 144),
                        styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        p.contentView = DragView(rootView: Viewfinder(m: ui))
        p.level = .floating
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        p.backgroundColor = .clear
        p.isOpaque = false
        p.hasShadow = true
        p.hidesOnDeactivate = false
        if let s = NSScreen.main?.visibleFrame {
            p.setFrameOrigin(NSPoint(x: s.maxX - 256 - 16, y: s.maxY - 144 - 16))
        }
        p.setFrameAutosaveName("viewfinder")       // comes back where you left it
        return p
    }()

    func applicationDidFinishLaunching(_ n: Notification) {
        ui.onPower = { [weak self] on in on ? self?.start() : self?.stop() }
        ui.onDesk = { [weak self] on in self?.send(on ? "desk on" : "desk off") }
        ui.onAdd = { [weak self] in
            self?.send("add")
            self?.si.menu?.cancelTracking()     // get out of the way of looking at the screen
        }
        ui.onClear = { [weak self] in
            self?.savePoses([])
            self?.send("clear")
        }
        ui.onSound = { [weak self] on in
            UserDefaults.standard.set(on, forKey: "sound")
            self?.updateHum()
        }
        ui.onSettings = {
            NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera")!)
        }
        ui.onKeepOpen = { [weak self] on in
            UserDefaults.standard.set(on, forKey: "keepOpen")
            self?.updateViewfinder()
        }
        ui.onCamera = { [weak self] in self?.nextCamera() }
        ui.onQuit = { NSApp.terminate(nil) }

        let host = NSHostingView(rootView: Panel(m: ui))
        host.frame = NSRect(origin: .zero, size: host.fittingSize)
        let row = NSMenuItem()
        row.view = host
        let menu = NSMenu()
        menu.addItem(row)
        menu.delegate = self
        showCamera()
        si.menu = menu
        updateIcon()
        // The camera stays off until you switch it on.
    }

    func applicationWillTerminate(_ n: Notification) { stop() }

    // Cameras come and go (lid, iPhones), so look again each time the menu opens.
    func menuWillOpen(_ menu: NSMenu) { showCamera() }

    // ── Camera ──
    private func showCamera() {
        ui.camera = pickCamera()?.localizedName.replacingOccurrences(of: " Camera", with: "") ?? "None"
        ui.positions = UserDefaults.standard.array(forKey: posesKey)?.count ?? 0
    }

    // Positions depend on where the camera is, so each camera keeps its own.
    private var posesKey: String { "poses " + (pickCamera()?.uniqueID ?? "") }

    private func savePoses(_ p: [[Double]]) {
        UserDefaults.standard.set(p, forKey: posesKey)
        ui.positions = p.count
    }

    private func nextCamera() {
        let usable = usableCameras()
        guard usable.count > 1, let now = pickCamera(),
              let i = usable.firstIndex(where: { $0.uniqueID == now.uniqueID }) else { return }
        UserDefaults.standard.set(usable[(i + 1) % usable.count].uniqueID, forKey: "camera")
        showCamera()
        if ui.running { stop(); start() }
    }

    // ── Engine ──
    private func start() {
        guard engine == nil, ui.phase != .starting else { return }
        set(.starting)
        // Ask here rather than in Python, which gives up before you can answer.
        AVCaptureDevice.requestAccess(for: .video) { ok in
            DispatchQueue.main.async {
                guard self.ui.phase == .starting, self.engine == nil else { return }   // switched off meanwhile
                ok ? self.launch() : self.set(.denied)
            }
        }
    }

    private func launch() {
        guard let cam = pickCamera(), let index = allCameras().firstIndex(of: cam) else {
            return fail("No camera available")
        }
        showCamera()
        let repo = Bundle.main.object(forInfoDictionaryKey: "RepoPath") as? String ?? ""
        let p = Process(), inPipe = Pipe(), outPipe = Pipe()
        p.executableURL = URL(fileURLWithPath: repo + "/venv/bin/python")
        p.arguments = ["-u", repo + "/menubar/engine.py", String(index)]
        p.standardInput = inPipe
        p.standardOutput = outPipe
        let log = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/DoomScrollMenu.log")
        FileManager.default.createFile(atPath: log.path, contents: nil)
        p.standardError = (try? FileHandle(forWritingTo: log)) ?? FileHandle.nullDevice

        outPipe.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            DispatchQueue.main.async { if self.engine === p { self.receive(d) } }
        }
        p.terminationHandler = { _ in
            DispatchQueue.main.async {
                guard self.engine === p else { return }            // we stopped it ourselves
                self.engine = nil; self.input = nil
                if self.ui.phase != .failed { self.fail("Detector stopped unexpectedly") }
            }
        }
        buffer.removeAll()
        do { try p.run() } catch { return fail("Can't run venv/bin/python") }
        engine = p; input = inPipe
        sendPreview()
        if let saved = UserDefaults.standard.array(forKey: posesKey) as? [[Double]], !saved.isEmpty,
           let json = try? JSONEncoder().encode(saved) {
            send("poses " + String(decoding: json, as: UTF8.self))
        }
    }

    private func stop() {
        let p = engine
        engine = nil; input = nil; buffer.removeAll()
        p?.terminate()
        set(.off)
    }

    private func send(_ s: String) {
        try? input?.fileHandleForWriting.write(contentsOf: Data((s + "\n").utf8))
    }

    private func sendPreview() { send(viewfinder.isVisible ? "preview on" : "preview off") }

    /// Comes up when you're distracted or it needs something from you, goes away
    /// shortly after. A quick glance down isn't enough to bring it up.
    private func updateViewfinder() {
        let now = Date()
        if ui.phase != .watching || ui.seconds >= 3 || ui.justSaved { lastNeeded = now }
        let show = ui.running && (ui.keepOpen || now.timeIntervalSince(lastNeeded) < 3)
        guard show != viewfinder.isVisible else { return }
        if show {
            viewfinder.orderFrontRegardless()
        } else {
            viewfinder.orderOut(nil)
            ui.image = nil                         // never reopen on an old picture
        }
        sendPreview()
    }

    private func updateHum() { hum.set(ui.sound ? ui.level : 0) }

    private func receive(_ d: Data) {
        buffer.append(d)
        while let nl = buffer.firstIndex(of: 10) {
            let line = Data(buffer[buffer.startIndex..<nl])
            buffer.removeSubrange(buffer.startIndex...nl)
            // The detector also prints plain text; anything that isn't a report is skipped.
            if let r = try? JSONDecoder().decode(Report.self, from: line) { apply(r) }
        }
    }

    private func apply(_ r: Report) {
        if viewfinder.isVisible, let s = r.image, let d = Data(base64Encoded: s) { ui.image = NSImage(data: d) }
        switch r.state {
        case "calibrating":
            if ui.phase != .calibrating { set(.calibrating) }
            ui.wait = r.wait ?? 0
        case "noface":      if ui.phase != .noFace { set(.noFace) }
        case "error":       fail(r.message ?? "Something went wrong")
        case "watching":
            if let p = r.poses {
                savePoses(p)
                ui.justSaved = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 2) { self.ui.justSaved = false }
            }
            ui.phase = .watching
            ui.face = r.face ?? true
            ui.head = r.head ?? false
            ui.eyes = r.eyes ?? false
            ui.phone = r.phone ?? false
            ui.level = r.level ?? 0
            ui.seconds = r.seconds ?? 0
            ui.tilt = r.tilt ?? 0
            ui.desk = r.desk ?? false
            ui.alertIn = r.alert_in ?? 0
            updateHum()
            updateIcon()
            updateViewfinder()
        default: break
        }
    }

    private func fail(_ why: String) { ui.error = why; set(.failed) }

    private func set(_ phase: UIModel.Phase) {
        ui.phase = phase
        ui.clear()
        updateHum()
        updateIcon()
        updateViewfinder()
    }

    /// Plain template eye normally; tinted, with a nudge beside it, when warning.
    private func updateIcon() {
        let key = "\(ui.level) \(ui.running) \(ui.status)"
        if key == iconKey { return }               // reports arrive ten times a second
        iconKey = key
        let name = ui.level > 0 ? "eye.fill" : ui.running ? "eye" : "eye.slash"
        var img = NSImage(systemSymbolName: name, accessibilityDescription: "Doom Scroll: \(ui.status)")
        if let c = levelColor(ui.level) {
            img = img?.withSymbolConfiguration(.init(paletteColors: [c]))
            img?.isTemplate = false
        } else {
            img?.isTemplate = true
        }
        si.button?.image = img
        si.button?.imagePosition = .imageLeading
        si.button?.title = ui.level >= 2 ? " Look up" : ""
    }
}

// ── Entry point ───────────────────────────────────────────────────

// `--selftest` clicks the viewfinder's button, which is hit-tested by hand.
if CommandLine.arguments.contains("--selftest") {
    let m = UIModel(); m.phase = .watching; m.seconds = 4
    var got: [Bool] = []
    m.onDesk = { got.append($0); m.desk = $0 }
    let w = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 256, height: 144),
                    styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
    w.contentView = DragView(rootView: Viewfinder(m: m))
    func click(_ x: CGFloat, _ y: CGFloat) {
        w.contentView?.hitTest(NSPoint(x: x, y: y))?.mouseDown(with: NSEvent.mouseEvent(
            with: .leftMouseDown, location: NSPoint(x: x, y: y), modifierFlags: [], timestamp: 0,
            windowNumber: w.windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1)!)
    }
    click(180, 122); click(180, 122)
    precondition(got == [true, false], "button: \(got)")
    print("selftest ok"); exit(0)
}

// `--hum out.wav` saves the alert sound, to check or listen to it.
if let k = CommandLine.arguments.firstIndex(of: "--hum"), k + 1 < CommandLine.arguments.count {
    try? Hum.wav().write(to: URL(fileURLWithPath: CommandLine.arguments[k + 1]))
    exit(0)
}

// `--cameras` lists cameras and marks the one that would be used. Opens none.
if CommandLine.arguments.contains("--cameras") {
    let pick = pickCamera()
    for (i, c) in allCameras().enumerated() {
        print(c == pick ? "*" : " ", i, c.localizedName, c.isSuspended ? "(asleep)" : "")
    }
    exit(0)
}

// `--snapshot out.png` renders the panel in a few sample states
// (native switches render as placeholders there; they're fine live).
if let k = CommandLine.arguments.firstIndex(of: "--snapshot"), k + 1 < CommandLine.arguments.count {
    MainActor.assumeIsolated {
        let off = UIModel(), good = UIModel(), bad = UIModel(), denied = UIModel()
        good.phase = .watching
        bad.phase = .watching; bad.head = true; bad.phone = true; bad.level = 2; bad.seconds = 31
        denied.phase = .denied
        let all = [off, good, bad, denied]
        all.forEach { $0.camera = "iPhone XR" }
        let wait = UIModel(), soon = UIModel()
        wait.phase = .calibrating; wait.positions = 1; wait.wait = 4; good.positions = 3; bad.positions = 3; soon.phase = .watching
        soon.head = true; soon.tilt = 24; soon.seconds = 4; soon.alertIn = 6; bad.tilt = 31; bad.alertIn = 9
        // An optional second path supplies a sample camera picture.
        if k + 2 < CommandLine.arguments.count {
            let pic = NSImage(contentsOfFile: CommandLine.arguments[k + 2])
            good.desk = true
            [wait, good, soon, bad].forEach { $0.image = pic }
        }
        let view = VStack(spacing: 12) {
            HStack(alignment: .top, spacing: 12) {
                ForEach(all.indices, id: \.self) { i in Panel(m: all[i]).background(Color(white: 0.16)) }
            }
            HStack(spacing: 12) {
                Viewfinder(m: wait); Viewfinder(m: good); Viewfinder(m: soon); Viewfinder(m: bad)
            }
        }
        let r = ImageRenderer(content: view.environment(\.colorScheme, .dark))
        r.scale = 2
        if let cg = r.cgImage, let png = NSBitmapImageRep(cgImage: cg).representation(using: .png, properties: [:]) {
            try? png.write(to: URL(fileURLWithPath: CommandLine.arguments[k + 1]))
        }
    }
    exit(0)
}

signal(SIGPIPE, SIG_IGN)   // writing to an engine that just died must not kill the app
let nsApp = NSApplication.shared
nsApp.setActivationPolicy(.accessory)
let appDelegate = App()
nsApp.delegate = appDelegate
nsApp.run()
