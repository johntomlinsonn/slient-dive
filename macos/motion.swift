// Writes every frame of the pebble's motion as a PNG. motion.sh builds and runs it.
import AppKit
import SwiftUI

enum AccessibilityDisplay { static let reduceMotion = false }  // the real one is in DesignSystem.swift

let folder = URL(fileURLWithPath: CommandLine.arguments[1])
MainActor.assumeIsolated {
    for dark in [false, true] {
        let tone: (UInt32, UInt32) -> Color = { light, night in
            let hex = dark ? night : light
            return Color(red: Double(hex >> 16 & 255) / 255, green: Double(hex >> 8 & 255) / 255, blue: Double(hex & 255) / 255)
        }
        let pens = DoodlePens(ink: tone(0x18181A, 0xF3F3EF), paper: tone(0xFAFAF8, 0x1E1E1C), ochre: tone(0xA8660A, 0xE5A443),
                              sage: tone(0x1F7A55, 0x74CBA1), rose: tone(0xB4233F, 0xF58A98))
        for (doodle, clip) in PebbleMotion.clips {
            let place = folder.appendingPathComponent("\(dark ? "dark" : "light")/\(doodle.rawValue)")
            try! FileManager.default.createDirectory(at: place, withIntermediateDirectories: true)
            let count = Int((clip.seconds * 20).rounded())
            for i in 0..<(clip.loops ? count : count + 1) {
                let view = DoodleFrame(doodle: doodle, pens: pens, time: min(Double(i) / 20, clip.seconds))
                    .frame(width: 100, height: 100).background(pens.paper)
                let renderer = ImageRenderer(content: view)
                renderer.scale = 2.4
                let picture = NSBitmapImageRep(cgImage: renderer.cgImage!)
                try! picture.representation(using: .png, properties: [:])!.write(to: place.appendingPathComponent(String(format: "%03d.png", i)))
            }
            print(dark ? "dark" : "light", doodle.rawValue, clip.seconds, "s", clip.loops ? "loop" : "once")
        }
    }
}
