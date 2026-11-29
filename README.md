# HAP

Rust crates for working with HAP video codec - pure Rust implementation with no FFmpeg dependency for encoding.

## Overview

This workspace provides tools for encoding, decoding, and playing back HAP video files in Rust applications:

- **Encode** videos to HAP format natively (no FFmpeg required)
- **Decode** HAP frames from QuickTime containers
- **Playback** HAP video with GPU acceleration via wgpu

## Crates

| Crate | Description |
|-------|-------------|
| [`hap-parser`](./hap-parser/) | Low-level HAP frame parser |
| [`hap-qt`](./hap-qt/) | QuickTime container reader/writer |
| [`hap-wgpu`](./hap-wgpu/) | wgpu integration for GPU playback |

## Features

### Encoding
- ✅ Native HAP encoding without FFmpeg
- ✅ Formats: Hap1 (DXT1), Hap5 (DXT5), HapY (YCoCg-DXT5), HapA (BC4)
- ✅ Snappy compression
- ✅ CPU-based DXT compression via `texpresso`
- ✅ An AAC sound track beside the video (`create_with_audio`)
- ✅ QuickTime metadata (`set_metadata`, read back by `QtReader::metadata`)

### Decoding
- ✅ Parse HAP frames from QuickTime .mov files
- ✅ GPU-accelerated playback
- ✅ All standard variants: Hap, Hap Alpha, Hap Q, Hap Q Alpha (dual-plane), Hap R

`HapY` (Hap Q) is encoded as standard scaled YCoCg (id Software YCoCg-DXT5),
so the files it produces interoperate with Resolume, VDMX and ffmpeg. To
display Hap Q yourself, run the YCoCg→RGB conversion in `hap-wgpu`'s
`YCOCG_TO_RGB_WGSL` after GPU decode (any format where
`TextureFormat::needs_ycocg_convert()` is true). The CPU encoder is covered by
a round-trip test; the GPU compute shader mirrors it and is naga-validated, but
its numerical output is best confirmed on real hardware.

## Quick Start

```bash
# Clone and build
git clone https://github.com/BlueJayLouche/hap-rs.git
cd hap-rs
cargo build --workspace

# Run examples
cargo run --package hap-qt --example encode_video -- output.mov 256 256 60
cargo run --package hap-wgpu --example encode_hap -- output.mov 512 512 120
cargo run --release --package hap-wgpu --example playback_rate -- video.mov  # headless: rate, decodes, CPU
```

## Usage

### Encoding

```rust
use hap_qt::{HapFormat, HapFrameEncoder, QtHapWriter, VideoConfig, CompressionMode};

// Create encoder
let mut encoder = HapFrameEncoder::new(HapFormat::HapY, 1920, 1080)?;
encoder.set_compression(CompressionMode::Snappy);

// Create writer
let config = VideoConfig::new(1920, 1080, 30.0, HapFormat::HapY);
let mut writer = QtHapWriter::create("output.mov", config)?;

// Encode frames
for i in 0..300 {
    let rgba = get_frame_data(i);
    let hap_frame = encoder.encode(&rgba)?;
    writer.write_frame(&hap_frame)?;
}

writer.finalize()?;
```

### With sound

An AAC track can be written beside the video: packets straight from an AAC
encoder (raw access units, no ADTS headers), with the encoder's
AudioSpecificConfig. Its delay at the start is skipped by an edit list, so
the sound starts with the picture.

```rust
use hap_qt::AudioConfig;

let mut audio = AudioConfig::aac(48000, 2, audio_specific_config);
audio.priming = 2112; // Apple's AAC encoder's delay, in frames
let mut writer = QtHapWriter::create_with_audio("output.mov", config, audio)?;

// Interleaved with the frames, in time order
writer.write_frame(&hap_frame)?;
writer.write_audio(&aac_packet)?;
```

### Metadata

Keys and UTF-8 values in QuickTime's metadata (the `mdta` namespace), as
AVFoundation reads them (`AVMetadataKeySpace.quickTimeMetadata`) and FFmpeg
shows them as tags. Reverse-DNS keys by convention.

```rust
writer.set_metadata("com.example.clip", r#"{"in":12.5,"out":20.1}"#);
// …
let reader = QtHapReader::open("output.mov")?;
let clip = reader.metadata_value("com.example.clip");
```

### High-Level API

```rust
use hap_wgpu::{HapVideoEncoder, EncodeConfig, HapFormat};

let encoder = HapVideoEncoder::new(device, queue);
let config = EncodeConfig::new(1920, 1080, 30.0, 300)
    .with_format(HapFormat::HapY);

encoder.encode("output.mov", config, |frame_idx| {
    Ok(get_frame_pixels(frame_idx))
})?;
```

### Decoding

```rust
use hap_qt::QtHapReader;

let mut reader = QtHapReader::open("video.mov")?;
println!("{}x{} @ {} fps", reader.resolution().0, reader.resolution().1, reader.fps());

let frame = reader.read_frame(0)?;
println!("Format: {:?}", frame.format);
```

## HAP Video Format

HAP is a GPU-accelerated video codec using S3TC/DXT texture compression:

- [HAP Website](https://hap.video/)
- [HAP Specification](https://github.com/Vidvox/hap/blob/master/documentation/HapVideoDRAFT.md)
- Optimized for real-time playback in VJ software

### Supported Formats

| Format | Compression | Use Case |
|--------|-------------|----------|
| Hap1 (Hap) | DXT1 / BC1 | RGB, smallest size |
| Hap5 (Hap Alpha) | DXT5 / BC3 | RGBA with alpha |
| HapY (Hap Q) | scaled YCoCg DXT5 | High quality RGB (needs YCoCg→RGB on display) |
| HapM (Hap Q Alpha) | YCoCg + BC4 | High quality RGB with alpha (dual-plane, decode) |
| HapA | BC4 | Alpha only |
| Hap7 (Hap R) | BC7 | High quality RGBA |

## License

MIT OR Apache-2.0

## Contributing

Contributions welcome! Please ensure your code follows the existing style and includes tests.
