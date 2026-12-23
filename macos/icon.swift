import AppKit

let folder = CommandLine.arguments[1]
for size in [16, 32, 128, 256, 512] {
    for scale in 1...2 {
        let n = size * scale
        let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: n, pixelsHigh: n,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        NSGraphicsContext.current!.cgContext.scaleBy(x: CGFloat(n)/1024, y: CGFloat(n)/1024)
        let tile = NSBezierPath(roundedRect: NSRect(x: 92, y: 92, width: 840, height: 840),
                                xRadius: 190, yRadius: 190)
        NSGradient(starting: NSColor(red: 0.01, green: 0.08, blue: 0.24, alpha: 1),
                   ending: NSColor(red: 0.02, green: 0.49, blue: 0.65, alpha: 1))!.draw(in: tile, angle: 75)
        for (i, height) in [116, 240, 372, 482, 372, 240, 116].enumerated() {
            let bar = NSRect(x: 217 + i*88, y: 512-height/2, width: 62, height: height)
            (i == 3 ? NSColor.systemMint : NSColor.white).setFill()
            NSBezierPath(roundedRect: bar, xRadius: 31, yRadius: 31).fill()
        }
        let suffix = scale == 2 ? "@2x" : ""
        try rep.representation(using: .png, properties: [:])!.write(to:
            URL(fileURLWithPath: "\(folder)/icon_\(size)x\(size)\(suffix).png"))
    }
}
