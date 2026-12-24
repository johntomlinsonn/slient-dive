// How the pebble moves while you wait: each wait is a tiny story with a beginning, a small gag, and an end that leads back to the start.
import SwiftUI

enum PebbleMotion {
    /// The doodles that move. The others stay still: there a person decides or types.
    static let clips: [Doodle: Clip] = [
        .ready: Clip(seconds: 9), .starting: Clip(seconds: 9), .listening: Clip(seconds: 6), .lost: Clip(seconds: 8),
        .thinking: Clip(seconds: 8.5), .acting: Clip(seconds: 8.1), .done: Clip(seconds: 0.9, loops: false),
    ]

    /// The picture at `t` seconds into the clip. It depends on nothing else, so motion.sh can film it.
    static func draw(_ doodle: Doodle, at t: Double, with brush: PebbleBrush) {
        switch doodle {
        case .ready: ready(t, brush)
        case .starting: starting(t, brush)
        case .listening: listening(t, brush)
        case .lost: lost(t, brush)
        case .thinking: thinking(t, brush)
        case .acting: acting(t, brush)
        case .done: done(t, brush)
        default: brush.still(doodle)
        }
    }

    // MARK: - Helpers

    private typealias P = CGPoint
    private static func p(_ x: CGFloat, _ y: CGFloat) -> P { P(x: x, y: y) }

    /// Eased path through (time, value) keys; a repeated value is a hold.
    private static func key(_ t: Double, _ keys: [(Double, CGFloat)]) -> CGFloat {
        guard let next = keys.firstIndex(where: { $0.0 > t }) else { return keys.last!.1 }
        if next == 0 { return keys[0].1 }
        let a = keys[next - 1], b = keys[next], u = CGFloat((t - a.0) / (b.0 - a.0))
        return a.1 + (b.1 - a.1) * u * u * (3 - 2 * u)
    }

    private static func mix(_ a: P, _ b: P, _ u: CGFloat) -> P { p(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u) }

    private static func blinking(_ t: Double, _ at: [Double]) -> Bool { at.contains { t >= $0 && t < $0 + 0.13 } }

    /// Ink whose weight does not flicker when its first point moves.
    private static func line(_ brush: PebbleBrush, _ points: [P], _ width: CGFloat) {
        let o = points[0]
        brush.moved(o.x, o.y).ink(points.map { "\($0.x - o.x),\($0.y - o.y)" }.joined(separator: " "), width)
    }

    /// The pebble's place. Limbs start at `at(_:)`, so they stay attached whatever the body does.
    private struct Body {
        var x: CGFloat, y: CGFloat
        var turn: CGFloat = 0, wide: CGFloat = 1  // wide > 1 is a squash; the height gives way

        func at(_ lx: CGFloat, _ ly: CGFloat) -> CGPoint {
            let a = turn * .pi / 180, u = lx * wide, v = ly / wide
            return CGPoint(x: x + u * cos(a) - v * sin(a), y: y + u * sin(a) + v * cos(a))
        }

        func brush(_ brush: PebbleBrush) -> PebbleBrush {
            var b = brush.moved(x, y, turn: Double(turn))
            b.context.scaleBy(x: wide, y: 1 / wide)
            return b
        }
    }

    private enum Lid { case open, shut, glad }

    private static func eye(_ brush: PebbleBrush, _ x: CGFloat, _ y: CGFloat, _ r: CGFloat, _ lid: Lid = .open, height: CGFloat = 1) {
        let at = brush.moved(x, y)
        switch lid {
        case .open where height > 0.3:
            var b = at
            b.context.scaleBy(x: 1, y: height)
            b.dot(0, 0, r)
        case .glad: at.ink("-5,2 0,-3 5,2", 4.2)
        default: at.ink("-5,0 0,1.5 5,0", 4.2)
        }
    }

    private static func eyes(_ brush: PebbleBrush, _ x: CGFloat, _ y: CGFloat, _ lid: Lid = .open) {
        eye(brush, x - 8.5, y - 3, 4.2, lid)
        eye(brush, x + 8.5, y - 5, 3.9, lid)
    }

    // MARK: - Starting: stretches, nods off, peeks, nearly goes again, stretches

    private static func starting(_ t: Double, _ brush: PebbleBrush) {
        // 0 asleep ... 1 arms up
        let up = key(t, [(0, 1), (1.3, 1), (2.3, 0), (6.9, 0), (7.3, 0), (7.6, -0.08), (8.3, 1.04), (8.8, 1)])
        let reach = key(t, [(0, 0), (0.2, 0), (0.8, 1), (1.2, 1), (1.6, 0), (8.0, 0), (8.45, 0.7), (9, 0)])
        let breath = key(t, [(2.4, 0), (3.2, 1), (4.0, 0), (4.8, 0.7), (5.6, 0)])
        let droop = key(t, [(5.5, 0), (6.6, 1), (6.75, 1), (6.95, -0.35), (7.25, 0)])
        let crouch = key(t, [(7.1, 0), (7.6, 1), (8.1, 0)])
        var body = Body(x: 50, y: 61 + 6 * (1 - up) - 3 * reach - 2.5 * breath + 4 * droop + 3 * crouch)
        body.turn = -3 * (1 - up) * (1 - abs(droop)) + 11 * droop
        body.wide = 1 + 0.07 * (1 - up) - 0.07 * reach - 0.03 * breath + 0.08 * crouch

        for (hip, foot, toe) in [(body.at(-7, 18), p(41, 93), p(32, 94)), (body.at(10, 18), p(63, 93), p(73, 92))] {
            let side: CGFloat = foot.x < 50 ? -1 : 1
            let knee = mix(hip, foot, 0.5)
            line(brush, [hip, p(knee.x + side * max(0, body.y - 61) * 0.5, knee.y), foot, toe], 4.8)
        }
        // asleep, it tucks its hands under itself: arms and hands are drawn behind the body
        let u = max(0, up)
        for side: CGFloat in [-1, 1] {
            let left = side < 0
            let shoulder = body.at(22 * side, left ? -3 : -8)
            let elbow = mix(p(left ? 11 : 89, 73), p(left ? 15 : 87, left ? 47 : 41), u)
            var wrist = mix(p(left ? 34 : 66, left ? 78 : 77), p(left ? 16 : 83.5, left ? 34 : 29), u)
            wrist.y -= 8 * reach
            wrist.x += side * 9 * sin(.pi * min(u, 1))  // the hand swings out, clear of the body
            line(brush, [shoulder, elbow, wrist], 4.8)
            let turn = -Double(side) * 100 + Double(side * u) * (left ? 114 : 112)
            let dir = CGFloat(turn) * .pi / 180
            brush.little(wrist.x + (2 + 2 * (1 - u)) * sin(dir), wrist.y - 7 * cos(dir), turn: turn)
        }

        let b = body.brush(brush)
        b.pebble()
        let open = key(t, [(0, 1), (1.6, 1), (2.1, 0), (4.3, 0), (4.6, 1), (5.7, 1), (6.55, 0), (6.75, 0), (6.85, 1.2), (7.3, 1),
                           (7.5, 0), (8.0, 0), (8.2, 1)])
        let look = key(t, [(4.7, 0), (4.95, -5), (5.25, -5), (5.45, 2), (5.8, 0)])
        eye(b, 8.5 + look, -5 + 2 * max(droop, 0), 4.2, height: open)
        eye(b, -9, -3 + 2 * max(droop, 0), 4.2, .shut)

        // z's float up while it sleeps
        for (start, x) in [(2.5, CGFloat(70)), (3.4, 75)] where t > start && t < start + 1.7 {
            let u = CGFloat((t - start) / 1.7)
            let size = min(1, min(u * 5, (1 - u) * 4)) * (0.8 + 0.5 * u)
            brush.moved(x + 11 * u, 34 - 22 * u, turn: 8, scale: size).ink("-5,-5 5,-5 5,-5 -5,5 -5,5 5,5", 4.4)
        }
    }

    // MARK: - Thinking: pulls its knotted thought straight, is pleased, and it knots again

    private static let knot = points("33,35 24,28 27,15 39,13 39,24 26,27 15,19 21,7 31,11 24,21 9,28")
    private static let knot2 = points("33,35 38,24 30,11 17,11 14,22 25,27 34,19 27,9 13,6 8,15 13,29")

    private static func thinking(_ t: Double, _ brush: PebbleBrush) {
        // the hand: scratching at rest, holding the thread's end, pulled out
        let rest = p(80, 33), grab = p(55, 28)
        let handX = key(t, [(0, rest.x), (0.25, 86), (0.55, 73), (0.85, 85), (1.15, 74), (1.45, 80), (1.8, 80), (2.3, grab.x), (2.65, grab.x), (3.05, 75),
                            (3.3, 75), (3.6, 65), (3.95, 61), (4.45, 89), (4.65, 86), (6.0, 86), (6.6, rest.x)])
        let handY = key(t, [(1.8, rest.y), (2.05, 22), (2.3, grab.y), (2.65, grab.y), (3.05, 24), (3.6, 29), (3.95, 31), (4.45, 19),
                            (4.65, 21), (5.0, 19), (5.3, 22), (5.6, 20), (6.0, 21), (6.6, rest.y)])
        let grip = key(t, [(1.8, 0), (2.3, 1), (5.9, 1), (6.3, 0)])
        let hand = p(handX, handY)
        let lean = key(t, [(2.3, 0), (2.65, -4), (3.05, 8), (3.3, 8), (3.6, 1), (3.95, -7), (4.45, 11), (4.8, 6), (6.0, 6), (6.6, 0)])
        let happy = t > 4.75 && t < 6.15
        let bounce = key(t, [(4.7, 0), (4.9, 3), (5.15, -4), (5.45, 1), (5.7, 0)])
        let scratch = t < 1.5 ? handX - rest.x : 0
        var body = Body(x: 56 + 0.2 * lean, y: 63 + bounce + 0.2 * abs(scratch), turn: -7 + lean + 0.45 * scratch)
        body.wide = 1 + 0.012 * bounce + key(t, [(3.6, 0), (3.95, 0.07), (4.4, -0.06), (4.8, 0)])

        line(brush, [body.at(-7.5, 20), p(45, 94), p(36, 95)], 4.8)
        line(brush, [body.at(11.5, 17), p(69, 94), p(79, 93)], 4.8)
        let b = body.brush(brush)
        b.pebble()
        let lookX = key(t, [(0, -5), (1.4, -5), (1.65, 2), (2.3, 1), (2.7, -5), (3.6, -5), (3.9, 3), (4.3, -4), (4.7, 0), (6.2, 0),
                            (6.5, -6), (7.6, -6), (7.85, 0), (8.1, 0), (8.35, -5)])
        let lookY = key(t, [(1.4, -3), (1.65, -5), (3.9, -4), (4.7, -1), (6.2, -1), (6.5, -5), (7.6, -5), (7.85, -1), (8.1, -1), (8.35, -3)])
        if happy { eyes(b, lookX, lookY, .glad) } else { eyes(b, lookX, lookY, blinking(t, [1.45, 3.35, 7.9]) ? .shut : .open) }

        // arm over the head, with its fingers
        let shoulder = body.at(23, 6)
        line(brush, [shoulder, p(mix(p(96, 52), p(95, 45), grip).x, 52 - 5 * grip), p(min(95, max(92, hand.x + 5)), 34 - 4 * grip), hand], 4.8)
        let fingers: [(P, P)] = [(p(-10, -6), p(-17, -1)), (p(-10, 1), p(-15, 7)), (p(-5, 7), p(-5, 13))]
        for (mid, tip) in fingers where grip < 0.7 {
            let k = 1 - grip
            line(brush, [hand, p(hand.x + mid.x * k, hand.y + mid.y * k), p(hand.x + tip.x * k, hand.y + tip.y * k)], 4.6)
        }

        // the thought: knot (tightens on the first tug) -> straight thread -> a new knot
        let tight = key(t, [(2.65, 0), (3.05, 1), (3.3, 1), (3.65, 0)])
        let undo = key(t, [(3.95, 0), (4.55, 1)])
        let redo = key(t, [(6.3, 0), (7.5, 1)])
        let wobble = key(t, [(6.3, 0), (7.5, 0), (7.8, 1), (8.1, -0.5), (8.5, 0)])
        var thread: [P] = []
        for i in 0..<knot.count {
            let s = CGFloat(i) / CGFloat(knot.count - 1)  // 0 at the held end
            var at = knot[i]
            at = mix(at, p(24 + (at.x - 24) * 0.72, 19 + (at.y - 19) * 0.72), tight * min(1, s * 5))
            let straight = p(70 - 62 * s, 17 + 2.5 * sin(.pi * 2 * s + CGFloat(t) * 5) * (1 - abs(2 * s - 1)) * key(t, [(4.5, 1), (5.2, 0.3)]))
            let u = max(0, min(1, undo * 1.7 - s * 0.7))
            at = mix(at, straight, u)
            // the far end curls up first
            let v = max(0, min(1, redo * 1.7 - (1 - s) * 0.7))
            at = mix(at, knot[i], v)
            at.y += 2.5 * wobble * s
            thread.append(at)
        }
        // the held end follows the hand, then lets go
        let held = p(hand.x - 8, hand.y - 3)
        thread[0] = mix(thread[0], held, grip)
        thread[1] = mix(thread[1], p((held.x + thread[2].x) / 2, (held.y + thread[2].y) / 2), grip * undo)
        line(brush, thread, 4)
        // its hand closes on the loose end
        if grip > 0.25 { brush.moved(hand.x - 2, hand.y - 1, turn: -80, scale: 0.85 * grip).little(0, 0, turn: 0) }
    }

    // MARK: - Acting: carries the page, trips, saves it, checks that nobody saw, walks on

    private static func acting(_ t: Double, _ brush: PebbleBrush) {
        let cycle = 0.9
        // 0...1 how far the trip has pitched it, held until it dares to move
        let trip = key(t, [(2.7, 0), (3.05, 1), (3.2, 0.82), (3.35, 0.9), (5.7, 0.9), (6.25, -0.12), (6.55, 0)])
        let fly = key(t, [(2.75, 0), (3.1, 1), (3.45, -0.15), (3.65, 0)])
        let walking = t < 2.7 || t >= 6.3
        let phase = walking ? (t < 2.7 ? t : t - 6.3) / cycle * 2 * .pi : 0
        let stride = walking ? CGFloat(cos(phase)) : 1  // 1 is the still drawing's step
        let hop = 3 * stride * stride
        let peek = key(t, [(4.0, 0), (4.3, -1), (4.85, -1), (5.15, 0)])
        var body = Body(x: 33 + 5 * trip + 1.5 * peek, y: 47 + hop + 9 * trip, turn: 7 + 17 * trip + 5 * peek)
        body.wide = 1 + 0.012 * (hop - 1.5) + key(t, [(3.3, 0), (3.5, 0.08), (3.75, 0)])

        // feet: the planted one goes back, the other swings forward, lifted
        let hips = [body.at(-6, 19), body.at(10, 18)]
        for leg in 0..<2 {
            let side: CGFloat = leg == 0 ? -1 : 1
            var foot = p(33 + side * 1.5 + side * 17.5 * stride * (leg == 0 ? 1 : 1), 92)
            let swing = CGFloat(-sin(phase)) * side
            foot.y -= walking ? 8 * max(0, swing) : 0
            if !walking {
                // one foot catches behind, the other stamps ahead
                if leg == 0 {
                    foot = mix(foot, p(12, 82), min(1, key(t, [(2.7, 0), (2.95, 1), (3.3, 1), (3.55, 0)])))
                } else {
                    foot.x += 6 * max(0, trip)
                }
            }
            let knee = mix(hips[leg], foot, 0.5)
            line(brush, [hips[leg], p(knee.x + (leg == 0 ? -2 : 3) + 2 * max(0, trip), knee.y), foot, p(foot.x + 9, foot.y - (leg == 0 ? 0 : 0.5))], 4.8)
        }

        let b = body.brush(brush)
        b.pebble()
        let lookX = key(t, [(2.75, 2), (3.0, 7), (3.9, 7), (4.15, -9), (4.8, -9), (5.05, 0), (5.75, 0), (6.0, 2)])
        let lookY = key(t, [(2.75, -2), (3.0, -7), (3.9, -5), (4.15, -2), (4.8, -2), (5.05, 0), (5.75, 0), (6.0, -2)])
        if t > 3.0 && t < 3.7 {  // wide-eyed
            eye(b, lookX - 8.5, lookY - 3, 5.2)
            eye(b, lookX + 8.5, lookY - 5, 4.9)
        } else {
            eyes(b, lookX, lookY, blinking(t, [1.3, 5.4, 7.4]) ? .shut : .open)
        }

        // the page lags a little behind each step
        let lag = walking ? CGFloat(cos(phase - 0.7)) : 1
        let pageX = 73 - 2 * fly
        let pageY = 43 + 3 * lag * lag + 8 * trip - 17 * fly
        let tilt = 5 + 4 * lag * lag + 3 * trip - 24 * fly
        let page = brush.moved(pageX, pageY, turn: Double(tilt))
        page.context.fill(Path { $0.addLines(points("-18,-27 8,-29 20,-16 19,26 -19,27")) }, with: .color(brush.pens.ochre))
        page.ink("8,-29 -5,-28 -18,-27 -18.5,0 -19,27 0,27.5 19,26 20.5,5 20,-16 14,-23 7,-30", 5)
        page.ink("7,-28 7,-16 19,-15", 4.2)
        page.ink("-8,-10 -2,-12 3,-10", 4.4)
        page.ink("-8,2 1,0 10,2", 4.4)

        let shoulder = body.at(1, 15)
        let a = tilt * .pi / 180
        func onPage(_ x: CGFloat, _ y: CGFloat) -> P { p(pageX + x * cos(a) - y * sin(a), pageY + x * sin(a) + y * cos(a)) }
        // it lets go for a moment while the page is in the air
        let hand = mix(onPage(-7, 18), p(70, 68), max(0, fly) * 0.4)
        let sag = 1 - min(1, abs(trip))  // the arm straightens as it reaches
        line(brush, [shoulder, mix(shoulder, hand, 0.33).applying(.init(translationX: 0, y: 6 * sag)),
                     mix(shoulder, hand, 0.68).applying(.init(translationX: 0, y: 4 * sag)), hand], 5)
    }

    // MARK: - Listening: leans closer to catch it, closes its eyes, nods

    private static func listening(_ t: Double, _ brush: PebbleBrush) {
        let near = key(t, [(1.6, 0), (2.2, 1), (3.9, 1), (4.5, 0)])
        let nod = key(t, [(3.0, 0), (3.2, 1), (3.4, 0), (3.6, 0.7), (3.85, 0)])
        let body = Body(x: 32.2 + 3 * near, y: 58 + 2.5 * nod + 1.2 * CGFloat(sin(t * .pi * 2 / 3)), turn: 14 + 7 * near + 4 * nod)
        line(brush, [body.at(-6.5, 20), p(14, 92), p(5, 92)], 4.8)
        line(brush, [body.at(13, 15), p(43, 93), p(53, 92)], 4.8)
        let b = body.brush(brush)
        b.pebble()
        eyes(b, 8, 0, t > 2.4 && t < 3.9 ? .glad : blinking(t, [0.9, 5.1]) ? .shut : .open)

        let h = brush.moved(3 * near, 2 * nod, turn: 0)
        h.shape("56,66 62,56 65,44 61,36 60,28 65,27 69,35 68,22 71,16 76,18 76,32 78,23 83,21 85,27 82,38 83,52 75,65 65,73 56,66", nil, 4.6)
        h.ink("65,56 70,50 76,52", 3.8)
        // the sound ripples in, one mark after the other
        let marks = [("91,35 94,44 92,53", 0.0), ("91,18 97,23", 0.25), ("88,66 95,70", 0.5)]
        for (mark, late) in marks {
            let wave = CGFloat(sin((t - late) * .pi * 2 / 1.5))
            brush.moved(-1.8 - 1.4 * wave * (1 - near), 0).ink(mark, 4.4)
        }
    }

    // MARK: - Lost: searches, then finds itself looking through the glass at you

    private static func lost(_ t: Double, _ brush: PebbleBrush) {
        // the arm swings glass, handle and hand about the elbow
        let swing = key(t, [(0.6, 0), (1.4, 13), (2.2, 13), (3.0, -6), (3.6, -6), (4.4, -17), (6.6, -17), (7.5, 0)])
        let lift = key(t, [(0.6, 0), (1.4, 3), (2.2, 3), (3.0, -5), (3.6, -5), (4.4, 2), (6.6, 2), (7.5, 0)])
        let lean = key(t, [(0.6, 0), (1.4, 8), (2.2, 8), (3.0, -5), (3.6, -5), (4.4, 0)])
        let body = Body(x: 41 + 0.3 * lean, y: 53 + key(t, [(4.3, 0), (4.6, 2.5), (6.5, 2.5), (6.9, 0)]), turn: -5 + lean)
        line(brush, [body.at(-10, 21), p(30, 91), p(20, 92)], 4.8)
        line(brush, [body.at(8, 24), p(55, 92), p(65, 91)], 4.8)
        let b = body.brush(brush)
        b.pebble()
        eye(b, -10 + key(t, [(1.0, 0), (1.4, 4), (2.2, 4), (2.8, -3), (3.6, -3), (4.4, -6), (6.6, -6), (7.2, 0)]), -4, 4.2,
            blinking(t, [2.5, 5.6]) ? .shut : .open)

        let shoulder = body.at(20, 16)
        let elbow = p(72, 77 + lift), a = swing * .pi / 180
        func swung(_ x: CGFloat, _ y: CGFloat) -> P {
            let dx = x - 72, dy = y - 77
            return p(72 + dx * cos(a) - dy * sin(a), 77 + lift + dx * sin(a) + dy * cos(a))
        }
        let g = brush.moved(elbow.x, elbow.y, turn: Double(swing)).moved(-72, -77)
        g.ink("76,59 82,70 90,82", 8)
        g.shape("64,24 78,27 85,40 81,54 67,60 53,55 46,42 51,29 64,23 72,25", nil, 5.4)
        let glass = swung(67, 41)
        let lookX = key(t, [(1.0, 0), (1.4, 5), (2.2, 5), (2.8, -5), (3.6, -5), (4.4, 0)])
        eye(brush, glass.x + lookX, glass.y + key(t, [(2.6, 0), (3.0, -4), (3.6, -4), (4.2, 0)]), 7,
            blinking(t, [4.9, 5.25, 5.6]) ? .shut : .open)
        line(brush, [shoulder, elbow, swung(82, 73)], 4.8)
    }

    // MARK: - Ready: swings its legs, looks about

    private static func ready(_ t: Double, _ brush: PebbleBrush) {
        let kick = key(t, [(1.0, 0), (1.5, 1), (2.1, -0.7), (2.7, 0.4), (3.3, 0)])
        let breath = CGFloat(1 - cos(t * .pi * 2 / 4.5)) / 2
        let tip = key(t, [(5.0, 0), (5.8, 1), (7.0, 1), (7.8, 0)])
        let body = Body(x: 50, y: 42 - 1.5 * breath, turn: -5 * tip, wide: 1 - 0.02 * breath)
        line(brush, [body.at(-10, 20), p(38 + 4 * kick, 83 - abs(kick)), p(29 + 9 * kick, 88 - 4 * max(0, kick))], 4.8)
        line(brush, [body.at(10, 20), p(65 - 4 * kick, 86 - abs(kick)), p(75 - 9 * kick, 88 - 4 * max(0, -kick))], 4.8)
        brush.ink("6,71 24,69 50,72 74,68 95,70", 5.2)
        let b = body.brush(brush)
        b.pebble()
        eyes(b, 1 + key(t, [(4.8, 0), (5.1, -7), (6.9, -7), (7.2, 0)]), -1 - 3 * tip, blinking(t, [0.6, 3.9, 4.15, 8.2]) ? .shut : .open)
        line(brush, [body.at(-24, 5), p(18, 56), p(19, 69)], 4.6)
        line(brush, [body.at(24, 3), p(82, 55), p(81, 68)], 4.6)
    }

    // MARK: - Done: the thumb ducks, pops up and settles

    private static func done(_ t: Double, _ brush: PebbleBrush) {
        let size = key(t, [(0, 0.86), (0.14, 0.82), (0.38, 1.02), (0.56, 0.98), (0.75, 1)])
        let turn = key(t, [(0, 14), (0.14, 18), (0.4, -5), (0.6, 2), (0.8, 0)])
        // the hand grows about its wrist
        brush.moved(30, 74, turn: Double(turn), scale: size).moved(-30, -74).still(.done)
    }
}
