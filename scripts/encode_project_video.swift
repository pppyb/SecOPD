import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

guard CommandLine.arguments.count == 3 else {
    fatalError("usage: swift scripts/encode_project_video.swift INPUT_PNG OUTPUT_MP4")
}

let inputURL = URL(fileURLWithPath: CommandLine.arguments[1])
let outputURL = URL(fileURLWithPath: CommandLine.arguments[2])
let fileManager = FileManager.default

guard fileManager.fileExists(atPath: inputURL.path) else {
    fatalError("missing input image: \(inputURL.path)")
}
guard !fileManager.fileExists(atPath: outputURL.path) else {
    fatalError("output already exists: \(outputURL.path)")
}
guard
    let imageSource = CGImageSourceCreateWithURL(inputURL as CFURL, nil),
    let sourceImage = CGImageSourceCreateImageAtIndex(imageSource, 0, nil)
else {
    fatalError("unable to decode input image: \(inputURL.path)")
}

let width = 1600
let height = 900
let framesPerSecond: Int32 = 30
let durationSeconds = 12
let frameCount = Int(framesPerSecond) * durationSeconds

let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
let videoSettings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: 5_000_000,
        AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
    ],
]
let writerInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
writerInput.expectsMediaDataInRealTime = false

guard writer.canAdd(writerInput) else {
    fatalError("AVAssetWriter cannot add the H.264 input")
}
writer.add(writerInput)

let pixelBufferAttributes: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height,
]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(
    assetWriterInput: writerInput,
    sourcePixelBufferAttributes: pixelBufferAttributes
)

guard writer.startWriting() else {
    fatalError("unable to start video writer: \(writer.error?.localizedDescription ?? "unknown error")")
}
writer.startSession(atSourceTime: .zero)

func clamp(_ value: CGFloat, lower: CGFloat = 0, upper: CGFloat = 1) -> CGFloat {
    min(max(value, lower), upper)
}

func smoothstep(_ value: CGFloat) -> CGFloat {
    let x = clamp(value)
    return x * x * (3 - 2 * x)
}

func interpolate(_ start: CGFloat, _ end: CGFloat, _ amount: CGFloat) -> CGFloat {
    start + (end - start) * amount
}

struct FocusBand {
    let top: CGFloat
    let height: CGFloat
}

let stageA = FocusBand(top: 0.00, height: 0.32)
let stageB = FocusBand(top: 0.29, height: 0.42)
let stageC = FocusBand(top: 0.69, height: 0.31)

func focusState(at time: CGFloat) -> (band: FocusBand, strength: CGFloat, stage: Int?) {
    if time < 1.0 {
        return (stageA, 0, nil)
    }
    if time < 1.5 {
        return (stageA, smoothstep((time - 1.0) / 0.5), 0)
    }
    if time < 3.5 {
        return (stageA, 1, 0)
    }
    if time < 4.2 {
        let amount = smoothstep((time - 3.5) / 0.7)
        return (
            FocusBand(
                top: interpolate(stageA.top, stageB.top, amount),
                height: interpolate(stageA.height, stageB.height, amount)
            ),
            1,
            amount < 0.5 ? 0 : 1
        )
    }
    if time < 6.5 {
        return (stageB, 1, 1)
    }
    if time < 7.2 {
        let amount = smoothstep((time - 6.5) / 0.7)
        return (
            FocusBand(
                top: interpolate(stageB.top, stageC.top, amount),
                height: interpolate(stageB.height, stageC.height, amount)
            ),
            1,
            amount < 0.5 ? 1 : 2
        )
    }
    if time < 9.7 {
        return (stageC, 1, 2)
    }
    if time < 10.3 {
        return (stageC, 1 - smoothstep((time - 9.7) / 0.6), 2)
    }
    return (stageC, 0, nil)
}

func makeContext(for pixelBuffer: CVPixelBuffer) -> CGContext {
    let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
    guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
        fatalError("pixel buffer has no base address")
    }
    guard let context = CGContext(
        data: baseAddress,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: bytesPerRow,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue
            | CGImageAlphaInfo.premultipliedFirst.rawValue
    ) else {
        fatalError("unable to create frame drawing context")
    }
    return context
}

func renderFrame(_ frame: Int, into pixelBuffer: CVPixelBuffer) {
    let time = CGFloat(frame) / CGFloat(framesPerSecond)
    let state = focusState(at: time)
    let context = makeContext(for: pixelBuffer)
    context.interpolationQuality = .high

    let backgroundColors = [
        CGColor(red: 0.035, green: 0.075, blue: 0.145, alpha: 1),
        CGColor(red: 0.070, green: 0.145, blue: 0.255, alpha: 1),
    ] as CFArray
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    guard let gradient = CGGradient(
        colorsSpace: colorSpace,
        colors: backgroundColors,
        locations: [0, 1]
    ) else {
        fatalError("unable to create frame background gradient")
    }
    context.drawLinearGradient(
        gradient,
        start: CGPoint(x: 0, y: 0),
        end: CGPoint(x: width, y: height),
        options: []
    )

    context.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.035))
    context.setLineWidth(1)
    for x in stride(from: 0, through: width, by: 64) {
        context.move(to: CGPoint(x: x, y: 0))
        context.addLine(to: CGPoint(x: x, y: height))
    }
    for y in stride(from: 0, through: height, by: 64) {
        context.move(to: CGPoint(x: 0, y: y))
        context.addLine(to: CGPoint(x: width, y: y))
    }
    context.strokePath()

    let cardRect = CGRect(x: 32, y: 222, width: 1536, height: 456)
    let cardPath = CGPath(roundedRect: cardRect, cornerWidth: 24, cornerHeight: 24, transform: nil)
    context.setShadow(offset: CGSize(width: 0, height: 24), blur: 42, color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.34))
    context.addPath(cardPath)
    context.setFillColor(CGColor(gray: 1, alpha: 1))
    context.fillPath()
    context.setShadow(offset: .zero, blur: 0, color: nil)

    let imageRect = CGRect(x: 50, y: 250, width: 1500, height: 400)
    context.saveGState()
    context.addPath(CGPath(roundedRect: imageRect, cornerWidth: 11, cornerHeight: 11, transform: nil))
    context.clip()
    context.draw(sourceImage, in: imageRect)

    if state.strength > 0 {
        let focusRect = CGRect(
            x: imageRect.minX,
            y: imageRect.minY + imageRect.height * (1 - state.band.top - state.band.height),
            width: imageRect.width,
            height: imageRect.height * state.band.height
        ).insetBy(dx: 3, dy: 2)
        let maskPath = CGMutablePath()
        maskPath.addRect(imageRect)
        maskPath.addPath(
            CGPath(
                roundedRect: focusRect,
                cornerWidth: 13,
                cornerHeight: 13,
                transform: nil
            )
        )
        context.addPath(maskPath)
        context.setFillColor(
            CGColor(red: 0.025, green: 0.065, blue: 0.13, alpha: 0.57 * state.strength)
        )
        context.drawPath(using: .eoFill)

        context.addPath(CGPath(roundedRect: focusRect, cornerWidth: 13, cornerHeight: 13, transform: nil))
        context.setStrokeColor(
            CGColor(red: 0.38, green: 0.91, blue: 0.72, alpha: 0.92 * state.strength)
        )
        context.setLineWidth(4)
        context.strokePath()
    }
    context.restoreGState()

    let dotY: CGFloat = 165
    let dotSpacing: CGFloat = 34
    let dotStartX = CGFloat(width) / 2 - dotSpacing
    for stage in 0..<3 {
        let active = state.stage == stage
        let radius: CGFloat = active ? 7 : 5
        let dotRect = CGRect(
            x: dotStartX + CGFloat(stage) * dotSpacing - radius,
            y: dotY - radius,
            width: radius * 2,
            height: radius * 2
        )
        context.addEllipse(in: dotRect)
        context.setFillColor(
            active
                ? CGColor(red: 0.38, green: 0.91, blue: 0.72, alpha: 1)
                : CGColor(red: 1, green: 1, blue: 1, alpha: 0.28)
        )
        context.fillPath()
    }

    context.setStrokeColor(CGColor(red: 0.38, green: 0.91, blue: 0.72, alpha: 0.55))
    context.setLineWidth(4)
    context.move(to: CGPoint(x: 50, y: 195))
    let progress = CGFloat(frame + 1) / CGFloat(frameCount)
    context.addLine(to: CGPoint(x: 50 + 1500 * progress, y: 195))
    context.strokePath()
}

guard let pixelBufferPool = adaptor.pixelBufferPool else {
    fatalError("video writer did not create a pixel buffer pool")
}

for frame in 0..<frameCount {
    while !writerInput.isReadyForMoreMediaData {
        Thread.sleep(forTimeInterval: 0.002)
    }
    var pixelBuffer: CVPixelBuffer?
    let status = CVPixelBufferPoolCreatePixelBuffer(nil, pixelBufferPool, &pixelBuffer)
    guard status == kCVReturnSuccess, let pixelBuffer else {
        fatalError("unable to allocate pixel buffer for frame \(frame): \(status)")
    }
    CVPixelBufferLockBaseAddress(pixelBuffer, [])
    renderFrame(frame, into: pixelBuffer)
    CVPixelBufferUnlockBaseAddress(pixelBuffer, [])

    let presentationTime = CMTime(value: Int64(frame), timescale: framesPerSecond)
    guard adaptor.append(pixelBuffer, withPresentationTime: presentationTime) else {
        fatalError("unable to append frame \(frame): \(writer.error?.localizedDescription ?? "unknown error")")
    }
}

writerInput.markAsFinished()
let completion = DispatchSemaphore(value: 0)
writer.finishWriting {
    completion.signal()
}
completion.wait()

guard writer.status == .completed else {
    fatalError("video encoding failed: \(writer.error?.localizedDescription ?? "unknown error")")
}

print("Wrote \(outputURL.path) (\(frameCount) frames, \(durationSeconds)s, \(width)x\(height))")
