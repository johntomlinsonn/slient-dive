// Which drawings there are (Pebble.swift) and how they are played (PebbleMotion.swift).
import SwiftUI

enum Doodle: String, CaseIterable {
    case ready, starting, listening, lost, thinking, acting, confirm, typing, question, done, unsure, stopped
    case pointer  // its fingertip is at the top centre, where the click goes
}

struct DoodlePens { let ink, paper, ochre, sage, rose: Color }

/// How long a motion takes, and whether it starts again or ends on its last picture.
struct Clip { let seconds: Double; var loops = true }

struct DoodleIcon: View {
    let doodle: Doodle, pens: DoodlePens

    var body: some View {
        if let clip = PebbleMotion.clips[doodle], !AccessibilityDisplay.reduceMotion {
            Moving(doodle: doodle, pens: pens, clip: clip).id(doodle)  // a new doodle starts at its first picture
        } else {
            DoodleFrame(doodle: doodle, pens: pens)
        }
    }

    private struct Moving: View {
        let doodle: Doodle, pens: DoodlePens, clip: Clip
        final class Start: ObservableObject { let date = Date() }
        @StateObject private var start = Start()

        var body: some View {
            if clip.loops {
                TimelineView(.periodic(from: start.date, by: 1.0 / 30)) { frame($0.date) }
            } else {
                TimelineView(.explicit((0...Int(clip.seconds * 30) + 1).map { start.date + Double($0) / 30 })) { frame($0.date) }
            }
        }

        private func frame(_ now: Date) -> some View {
            let t = max(0, now.timeIntervalSince(start.date))
            return DoodleFrame(doodle: doodle, pens: pens, time: clip.loops ? t.truncatingRemainder(dividingBy: clip.seconds) : min(t, clip.seconds))
        }
    }
}

/// One picture: the still drawing, or the motion at `time`.
struct DoodleFrame: View {
    let doodle: Doodle, pens: DoodlePens
    var time: Double?

    var body: some View {
        Canvas { context, size in
            let side = min(size.width, size.height)
            context.translateBy(x: (size.width - side) / 2, y: (size.height - side) / 2)
            context.scaleBy(x: side / 100, y: side / 100)
            let brush = PebbleBrush(context: context, pens: pens)
            if let time { PebbleMotion.draw(doodle, at: time, with: brush) } else { brush.still(doodle) }
        }
    }
}
