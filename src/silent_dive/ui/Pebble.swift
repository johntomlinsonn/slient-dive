// Character doodles: clumsy four-fingered hands and one pebble creature, drawn in a 100 by 100 space.
import SwiftUI

/// "x,y x,y ..." as points.
func points(_ list: String) -> [CGPoint] {
    list.split(separator: " ").map { pair in
        let xy = pair.split(separator: ",").map { Double($0)! }
        return CGPoint(x: xy[0], y: xy[1])
    }
}

/// A smooth line through hand-placed points (Catmull-Rom).
func smooth(_ p: [CGPoint]) -> [CGPoint] {
    var out = [p[0]]
    for i in 0..<p.count - 1 {
        let a = p[max(i - 1, 0)], b = p[i], c = p[i + 1], d = p[min(i + 2, p.count - 1)]
        for step in 1...7 {
            let t = CGFloat(step) / 7, t2 = t * t, t3 = t2 * t
            func at(_ a: CGFloat, _ b: CGFloat, _ c: CGFloat, _ d: CGFloat) -> CGFloat {
                0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (3 * b - a - 3 * c + d) * t3)
            }
            out.append(CGPoint(x: at(a.x, b.x, c.x, d.x), y: at(a.y, b.y, c.y, d.y)))
        }
    }
    return out
}

struct PebbleBrush {
    var context: GraphicsContext
    let pens: DoodlePens

    func moved(_ x: CGFloat, _ y: CGFloat, turn: Double = 0, scale: CGFloat = 1) -> PebbleBrush {
        var copy = self
        copy.context.translateBy(x: x, y: y)
        copy.context.rotate(by: .degrees(turn))
        copy.context.scaleBy(x: scale, y: scale)
        return copy
    }

    /// A brush-pen line: thin where the pen lands and leaves, fuller in between, never quite even.
    func ink(_ list: String, _ width: CGFloat = 5.6) {
        let line = smooth(points(list))
        let seed = Double(line[0].x + line[0].y)
        for i in 1..<line.count {
            let t = Double(i) / Double(line.count - 1)
            let w = width * (0.7 + 0.38 * sin(.pi * (0.12 + 0.76 * t)) + 0.09 * sin(9 * t + seed))
            context.stroke(Path { $0.move(to: line[i - 1]); $0.addLine(to: line[i]) }, with: .color(pens.ink),
                           style: StrokeStyle(lineWidth: w, lineCap: .round))
        }
    }

    func fill(_ list: String, _ color: Color? = nil) {
        context.fill(Path { $0.addLines(smooth(points(list))); $0.closeSubpath() }, with: .color(color ?? pens.paper))
    }

    /// Paper with an ink outline.
    func shape(_ list: String, _ color: Color? = nil, _ width: CGFloat = 5.6) {
        fill(list, color)
        ink(list, width)
    }

    func dot(_ x: CGFloat, _ y: CGFloat, _ r: CGFloat = 4) {
        context.fill(Path(ellipseIn: CGRect(x: x - r, y: y - r * 1.1, width: r * 2, height: r * 2.2)), with: .color(pens.ink))
    }

    /// The pebble, centred on zero, about 54 wide. Its outline runs past its own start.
    func pebble() {
        shape("-6,-23 12,-22 24,-11 27,5 17,18 0,21 -17,20 -27,8 -25,-8 -15,-19 0,-24 9,-21")
    }

    func eyes(_ x: CGFloat = 0, _ y: CGFloat = 0) {
        dot(x - 8.5, y - 3, 4.2)
        dot(x + 8.5, y - 5, 3.9)
    }

    /// The still drawing: the one shown when nothing moves, or with Reduce Motion.
    func still(_ doodle: Doodle) {
        let pose = [.starting: 1, .listening: 2, .thinking: 2, .acting: 1][doodle] ?? 0
        switch doodle {
        case .ready:  // sits on a ledge, legs dangling, and waits
            ink("40,62 38,83 29,88", 4.8)
            ink("60,62 65,86 75,88", 4.8)
            ink("6,71 24,69 50,72 74,68 95,70", 5.2)
            let body = moved(50, 42)
            body.pebble()
            body.eyes(1, -1)
            ink("26,47 18,56 19,69", 4.6)
            ink("74,45 82,55 81,68", 4.6)
        case .starting:  // wakes with a big stretch, one eye still shut
            ink("43,79 41,93 32,94", 4.8)
            ink("60,79 63,93 73,92", 4.8)
            let up: CGFloat = pose == 0 ? 8 : 0
            ink("28,57 15,47 15,\(26 + up)", 4.8)
            ink("72,52 87,41 84,\(21 + up)", 4.8)
            little(15, 19 + up, turn: -14)
            little(84, 14 + up, turn: 12)
            let body = moved(50, 61)
            body.pebble()
            body.dot(8.5, -5, 4.2)
            body.ink("-15,-4 -9,-1 -3,-4", 4.4)
        case .listening:  // leans in, a hand cupped by its head
            ink("20,76 14,92 5,92", 4.8)
            ink("40,79 43,93 53,92", 4.8)
            let body = moved(31, 58, turn: 14)
            body.pebble()
            body.eyes(8, 0)
            shape("56,66 62,56 65,44 61,36 60,28 65,27 69,35 68,22 71,16 76,18 76,32 78,23 83,21 85,27 82,38 83,52 75,65 65,73 56,66", nil, 4.6)
            ink("65,56 70,50 76,52", 3.8)
            ink("91,35 94,44 92,53", 4.4)
            if pose > 0 { ink("91,18 97,23", 4.4) }
            if pose > 1 { ink("88,66 95,70", 4.4) }
        case .lost:  // looks for you through a magnifying glass
            ink("33,75 30,91 20,92", 4.8)
            ink("51,76 55,92 65,91", 4.8)
            let body = moved(41, 53, turn: -5)
            body.pebble()
            body.dot(-10, -4, 4.2)
            ink("76,59 82,70 90,82", 8)
            shape("64,24 78,27 85,40 81,54 67,60 53,55 46,42 51,29 64,23 72,25", nil, 5.4)
            dot(67, 41, 7)
            ink("62,68 72,77 82,73", 4.8)
        case .thinking:  // scratches its head over a knot of a thought
            ink("47,82 45,94 36,95", 4.8)
            ink("65,82 69,94 79,93", 4.8)
            let body = moved(56, 63, turn: -7)
            body.pebble()
            body.eyes(-5, -3)
            let x = CGFloat([0, 4, -3][pose])
            ink("81,66 96,52 92,34 \(79 + x),32", 4.8)
            ink("\(80 + x),32 \(70 + x),27 \(63 + x),31", 4.6)
            ink("\(80 + x),33 \(70 + x),34 \(65 + x),41", 4.6)
            ink("\(80 + x),34 \(75 + x),41 \(75 + x),47", 4.6)
            let knot = ["33,35 24,28 27,15 39,13 39,24 26,27 15,19 21,7 31,11 24,21 9,28",
                        "33,35 25,26 14,24 13,12 25,9 31,18 21,23 24,7 38,8 39,20 28,27",
                        "33,35 38,24 30,11 17,11 14,22 25,27 34,19 27,9 13,6 8,15 13,29"][pose]
            ink(knot, 4)
        case .question:  // puts its hand up; a question
            ink("26,82 23,94 14,95", 4.8)
            ink("42,83 45,94 54,93", 4.8)
            let body = moved(35, 66, turn: -10, scale: 0.9)
            body.pebble()
            body.eyes(4, -3)
            ink("56,26 58,13 70,7 83,11 85,23 76,32 70,40 70,52", 7.6)
            dot(71, 68, 5.6)
        case .unsure:  // shrugs, both hands out
            ink("43,75 40,92 31,93", 4.8)
            ink("58,76 61,92 71,91", 4.8)
            ink("31,62 21,70 16,57", 4.8)
            ink("69,59 80,65 83,50", 4.8)
            little(16, 51, turn: -48)
            little(82, 44, turn: 40)
            let body = moved(50, 52, turn: 11, scale: 0.93)
            body.pebble()
            body.eyes(0, -1)
            ink("39,17 46,12 52,18 61,13", 4.4)
        case .confirm:  // an open palm: wait
            fill("12,30 34,8 68,2 93,20 97,52 82,82 50,90 18,76 6,54 12,30", pens.ochre)
            moved(1, 1).palm()
        case .stopped:  // lets it go
            shape("68,4 82,7 91,19 89,33 79,42 69,43 59,34 56,20 62,9 72,4", pens.rose, 5)
            ink("71,44 65,50 75,50 70,44", 4.4)
            ink("70,52 63,61 70,69 62,79 65,88", 3.8)
            moved(-4, 45, turn: -22, scale: 0.57).palm(9)
        case .done:  // thumb up
            fill("46,8 74,6 94,26 92,52 70,66 48,50 38,28 46,8", pens.sage)
            shape("24,52 37,49 44,36 45,17 52,9 61,13 62,25 56,45 72,44 85,47 87,55 80,60 86,66 83,73 76,74 79,81 72,89 55,90 37,86 25,85", nil, 5.4)
            ink("80,60 71,61 62,59", 4.6)
            ink("77,74 69,75 62,73", 4.6)
            shape("7,50 24,48 26,69 25,89 8,91 9,70 7,50", nil, 5)
        case .typing:  // a hand writing with a pencil
            fill("14,82 20,64 66,12 74,9 82,16 82,23 34,75 14,82", pens.ochre)
            ink("14,82 17,73 20,63 45,35 71,9", 4.6)
            ink("14,82 24,79 34,75 58,50 85,20", 4.6)
            ink("70,9 80,13 85,21", 4.6)
            ink("20,64 29,66 34,75", 3.8)
            dot(16, 80, 3.2)
            shape("97,42 80,36 65,38 50,45 39,53 37,59 43,62 55,56 64,55 54,63 47,70 48,76 55,76 65,68 62,76 64,83 72,84 80,77 88,74 97,75", nil, 5.2)
            ink("64,55 72,52", 4.4)
            ink("65,68 75,63", 4.4)
            ink("8,94 24,90 30,95 42,91 54,95 68,92", 4.6)
        case .acting:  // carries a sheet of paper to where it belongs
            ink(pose == 0 ? "26,71 24,83 26,92 35,92" : "25,71 13,81 14,92 23,93", 4.8)
            ink(pose == 0 ? "41,72 45,84 43,92 53,91" : "42,72 52,81 53,92 63,90", 4.8)
            let hop: CGFloat = pose == 0 ? 0 : 3
            let body = moved(33, 47 + hop, turn: 7)
            body.pebble()
            body.eyes(2, -2)
            let page = moved(73, 43 + hop, turn: pose == 0 ? 5 : 9)
            page.context.fill(Path { $0.addLines(points("-18,-27 8,-29 20,-16 19,26 -19,27")) }, with: .color(pens.ochre))
            page.ink("8,-29 -5,-28 -18,-27 -18.5,0 -19,27 0,27.5 19,26 20.5,5 20,-16 14,-23 7,-30", 5)
            page.ink("7,-28 7,-16 19,-15", 4.2)
            page.ink("-8,-10 -2,-12 3,-10", 4.4)
            page.ink("-8,2 1,0 10,2", 4.4)
            ink("36,\(61 + hop) 46,\(68 + hop) 57,\(64 + hop) 65,\(61 + hop)", 5)
        case .pointer:  // one finger, its tip at the top centre
            shape("40,62 42,36 42,14 45,6 50,4.6 56,7 58,15 58,34 59,47 66,41 73,44 74,50 80,47 86,51 86,57 90,58 92,66 86,82 77,95 62,97 47,95 37,82 23,69 19,61 26,57 35,62 41,68 40,62", nil, 5.4)
            ink("59,47 59,58", 4.4)
            ink("74,50 73,60", 4.4)
            ink("86,57 84,65", 4.4)
        }
    }

    /// The creature's own hand: three stubby fingers.
    func little(_ x: CGFloat, _ y: CGFloat, turn: Double) {
        moved(x, y, turn: turn).shape("-5,7 -11,0 -9,-4 -5,0 -5,-9 0,-11 1,-1 6,-9 11,-6 7,3 3,8 -5,7", nil, 4.2)
    }

    /// Thumb and three fingers, palm towards you.
    func palm(_ width: CGFloat = 5.6) {
        shape("37,94 35,81 24,70 11,56 10,47 17,44 27,53 33,57 30,36 28,19 34,12 42,16 44,32 46,46 47,26 48,10 55,5 63,9 63,27 62,45 67,30 72,17 80,16 84,24 79,42 78,56 76,71 69,83 68,94", nil, width)
        ink("34,70 45,65 52,72", width * 0.75)
    }
}
