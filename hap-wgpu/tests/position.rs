//! The player's position and speed, as `update` moves them: forward,
//! and back again at the end of a palindrome loop.

use hap_qt::{CompressionMode, HapFormat, HapFrameEncoder, QtHapWriter, VideoConfig};
use hap_wgpu::{HapPlayer, LoopMode};
use pollster::block_on;
use std::sync::Arc;
use std::time::Duration;

fn make_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .ok()?;
    if !adapter
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
    {
        return None;
    }
    block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("position-test"),
        required_features: wgpu::Features::TEXTURE_COMPRESSION_BC,
        ..Default::default()
    }))
    .ok()
}

#[test]
fn position_and_speed_follow_playback() {
    let Some((device, queue)) = make_device() else {
        eprintln!("no BC-capable adapter, skipping");
        return;
    };
    // 10 frames at 100 fps: a tenth of a second, to reach its end quickly.
    let path = std::env::temp_dir().join(format!("hap-position-{}.mov", std::process::id()));
    {
        let mut writer =
            QtHapWriter::create(&path, VideoConfig::new(16, 16, 100.0, HapFormat::Hap1)).unwrap();
        let mut encoder = HapFrameEncoder::new(HapFormat::Hap1, 16, 16).unwrap();
        encoder.set_compression(CompressionMode::Snappy);
        for i in 0..10u8 {
            writer
                .write_frame(&encoder.encode(&vec![i * 20; 16 * 16 * 4]).unwrap())
                .unwrap();
        }
        writer.finalize().unwrap();
    }
    let mut player = HapPlayer::open(&path, Arc::new(device), Arc::new(queue)).unwrap();
    assert_eq!((player.position(), player.speed()), (0.0, 1.0));
    player.set_loop_mode(LoopMode::Palindrome);
    player.play();
    std::thread::sleep(Duration::from_millis(40));
    player.update();
    let forward = player.position();
    assert!(
        forward > 0.0 && player.speed() > 0.0,
        "moving forward: {forward}, speed {}",
        player.speed()
    );
    // Past the end: turned round, coming back.
    std::thread::sleep(Duration::from_millis(80));
    player.update();
    assert!(
        player.speed() < 0.0,
        "turned round at the end: speed {}",
        player.speed()
    );
    assert!(
        player.position() <= 9.0,
        "within the clip: {}",
        player.position()
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn a_loop_wraps_to_its_start() {
    let Some((device, queue)) = make_device() else {
        eprintln!("no BC-capable adapter, skipping");
        return;
    };
    let path = std::env::temp_dir().join(format!("hap-loop-start-{}.mov", std::process::id()));
    {
        let mut writer =
            QtHapWriter::create(&path, VideoConfig::new(16, 16, 100.0, HapFormat::Hap1)).unwrap();
        let encoder = HapFrameEncoder::new(HapFormat::Hap1, 16, 16).unwrap();
        for i in 0..10u8 {
            writer
                .write_frame(&encoder.encode(&vec![i * 20; 16 * 16 * 4]).unwrap())
                .unwrap();
        }
        writer.finalize().unwrap();
    }
    let mut player = HapPlayer::open(&path, Arc::new(device), Arc::new(queue)).unwrap();
    player.set_loop_mode(LoopMode::Loop);
    player.set_loop_start(4);
    player.seek_to_frame(4);
    player.play();
    // Past the end several times over: always between 4 and the end.
    for _ in 0..12 {
        std::thread::sleep(Duration::from_millis(15));
        player.update();
        let p = player.position();
        assert!((4.0..10.0).contains(&p), "looping forward: {p}");
    }
    // Backwards too: from 4 round to the end.
    player.set_speed(-1.0);
    for _ in 0..12 {
        std::thread::sleep(Duration::from_millis(15));
        player.update();
        let p = player.position();
        assert!((4.0..10.0).contains(&p), "looping backwards: {p}");
    }
    let _ = std::fs::remove_file(path);
}
