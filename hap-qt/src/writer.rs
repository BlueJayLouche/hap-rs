//! QuickTime HAP Writer
//!
//! Writes HAP video to QuickTime container format (.mov).
//! Implements the necessary atoms for a valid QuickTime file with HAP video.

use crate::frame_encoder::{HapEncodeError, HapFormat};
use byteorder::{BigEndian, WriteBytesExt};
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::Path;
use thiserror::Error;

/// Errors that can occur during QuickTime writing
#[derive(Error, Debug)]
pub enum QtWriterError {
    #[error("IO error: {0}")]
    Io(#[from] io::Error),

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("HAP encoding error: {0}")]
    HapError(#[from] HapEncodeError),

    #[error("Writer already finalized")]
    AlreadyFinalized,

    #[error("No frames written")]
    NoFrames,
}

/// Video configuration for encoding
#[derive(Clone, Debug)]
pub struct VideoConfig {
    /// Frame width in pixels
    pub width: u32,
    /// Frame height in pixels
    pub height: u32,
    /// Frame rate (frames per second)
    pub fps: f32,
    /// HAP format variant
    pub codec: HapFormat,
    /// Timescale (time units per second, usually fps * 100)
    pub timescale: u32,
}

impl VideoConfig {
    /// Create a new video configuration with default timescale
    pub fn new(width: u32, height: u32, fps: f32, codec: HapFormat) -> Self {
        Self {
            width,
            height,
            fps,
            codec,
            timescale: (fps * 100.0) as u32,
        }
    }

    /// Calculate sample duration in timescale units
    pub fn sample_duration(&self) -> u32 {
        (self.timescale as f32 / self.fps).round() as u32
    }
}

/// An AAC sound track to write beside the video (`QtHapWriter::create_with_audio`).
///
/// Packets are written as they come from an AAC encoder (raw access units,
/// no ADTS headers), each one sample of the track.
#[derive(Clone, Debug)]
pub struct AudioConfig {
    /// Samples per second, per channel (e.g. 48000)
    pub sample_rate: u32,
    /// Channel count
    pub channels: u16,
    /// PCM frames each packet decodes to: 1024 for AAC-LC
    pub frames_per_packet: u32,
    /// The decoder's setup bytes (the MPEG-4 AudioSpecificConfig), as the
    /// encoder gives them
    pub decoder_config: Vec<u8>,
    /// Frames of encoder delay at the start, skipped by an edit list (2112
    /// for Apple's AAC encoder); 0 for none
    pub priming: u32,
    /// Average bitrate in bits per second, for the decoder's description
    pub average_bitrate: u32,
}

impl AudioConfig {
    /// AAC-LC at `sample_rate` with `channels`, from its AudioSpecificConfig.
    pub fn aac(sample_rate: u32, channels: u16, decoder_config: Vec<u8>) -> Self {
        Self {
            sample_rate,
            channels,
            frames_per_packet: 1024,
            decoder_config,
            priming: 0,
            average_bitrate: 0,
        }
    }
}

/// Sample information for each frame
#[derive(Debug, Clone)]
struct SampleInfo {
    /// Size in bytes
    size: u32,
    /// Offset in file
    offset: u64,
    /// Duration in timescale units
    duration: u32,
}

/// QuickTime HAP Video Writer
///
/// Writes HAP-encoded frames to a QuickTime container.
/// Must call `finalize()` to complete the file.
pub struct QtHapWriter {
    /// Output file
    file: File,
    /// Video configuration
    config: VideoConfig,
    /// Track ID
    track_id: u32,
    /// Sample information for each frame
    samples: Vec<SampleInfo>,
    /// Current file position (for mdat data)
    mdat_position: u64,
    /// Whether the file has been finalized
    finalized: bool,
    /// MDAT start position (for calculating offsets)
    mdat_data_start: u64,
    /// The sound track, if any, and its packets
    audio: Option<(AudioConfig, Vec<SampleInfo>)>,
    /// QuickTime metadata to write: keys and UTF-8 values, in order
    metadata: Vec<(String, String)>,
}

impl QtHapWriter {
    /// Create a new HAP video file
    ///
    /// # Arguments
    ///
    /// * `path` - Output file path
    /// * `config` - Video configuration
    ///
    /// # Example
    ///
    /// ```no_run
    /// use hap_qt::{QtHapWriter, VideoConfig, HapFormat};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let config = VideoConfig::new(1920, 1080, 30.0, HapFormat::HapY);
    /// let mut writer = QtHapWriter::create("output.mov", config)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn create<P: AsRef<Path>>(path: P, config: VideoConfig) -> Result<Self, QtWriterError> {
        let mut file = File::create(path)?;

        // Write ftyp atom (file type)
        Self::write_ftyp(&mut file)?;

        // Reserve space for moov atom (will be written at the end)
        // We'll write mdat first, then moov (modern fast-start format)

        // Write mdat atom header
        let _mdat_start = file.stream_position()?;
        // Write placeholder size (will update if needed, or use extended size)
        file.write_u32::<BigEndian>(1)?; // Extended size indicator
        file.write_all(b"mdat")?;
        file.write_u64::<BigEndian>(0)?; // Placeholder for extended size

        let mdat_data_start = file.stream_position()?;

        Ok(Self {
            file,
            config,
            track_id: 1,
            samples: Vec::new(),
            mdat_position: mdat_data_start,
            finalized: false,
            mdat_data_start,
            audio: None,
            metadata: Vec::new(),
        })
    }

    /// Set a QuickTime metadata item, written with the movie: a key in the
    /// `mdta` namespace (reverse-DNS by convention, e.g.
    /// `com.example.clip`) and a UTF-8 value, as AVFoundation reads them
    /// (`AVMetadataKeySpace.quickTimeMetadata`). Setting a key again
    /// replaces its value.
    pub fn set_metadata(&mut self, key: &str, value: &str) {
        match self.metadata.iter_mut().find(|(k, _)| k == key) {
            Some((_, v)) => *v = value.to_string(),
            None => self.metadata.push((key.to_string(), value.to_string())),
        }
    }

    /// Create a new HAP video file with an AAC sound track beside it.
    ///
    /// Write packets with `write_audio`, interleaved with `write_frame` in
    /// any order (in time order keeps playback reading forward).
    pub fn create_with_audio<P: AsRef<Path>>(
        path: P,
        config: VideoConfig,
        audio: AudioConfig,
    ) -> Result<Self, QtWriterError> {
        if audio.sample_rate == 0
            || audio.sample_rate > u16::MAX as u32
            || audio.channels == 0
            || audio.frames_per_packet == 0
        {
            return Err(QtWriterError::InvalidConfig(format!(
                "audio: {} Hz, {} channels, {} frames a packet",
                audio.sample_rate, audio.channels, audio.frames_per_packet
            )));
        }
        let mut writer = Self::create(path, config)?;
        writer.audio = Some((audio, Vec::new()));
        Ok(writer)
    }

    /// Write one AAC packet (a raw access unit) of the sound track.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has no sound track, has been
    /// finalized, or writing fails
    pub fn write_audio(&mut self, packet: &[u8]) -> Result<(), QtWriterError> {
        if self.finalized {
            return Err(QtWriterError::AlreadyFinalized);
        }
        let offset = self.mdat_position;
        let Some((config, packets)) = self.audio.as_mut() else {
            return Err(QtWriterError::InvalidConfig(
                "this writer has no sound track (create_with_audio)".into(),
            ));
        };
        self.file.write_all(packet)?;
        self.mdat_position += packet.len() as u64;
        packets.push(SampleInfo {
            size: packet.len() as u32,
            offset,
            duration: config.frames_per_packet,
        });
        Ok(())
    }

    /// The number of sound packets written
    pub fn audio_packet_count(&self) -> u32 {
        self.audio.as_ref().map_or(0, |(_, p)| p.len() as u32)
    }

    /// Write a HAP-encoded frame
    ///
    /// The frame data should be encoded using `HapFrameEncoder`.
    ///
    /// # Arguments
    ///
    /// * `hap_frame` - Encoded HAP frame data
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has been finalized or writing fails
    pub fn write_frame(&mut self, hap_frame: &[u8]) -> Result<(), QtWriterError> {
        if self.finalized {
            return Err(QtWriterError::AlreadyFinalized);
        }

        let offset = self.mdat_position;
        let size = hap_frame.len() as u32;
        let duration = self.config.sample_duration();

        // Write frame data
        self.file.write_all(hap_frame)?;
        self.mdat_position += size as u64;

        // Record sample info
        self.samples.push(SampleInfo {
            size,
            offset,
            duration,
        });

        Ok(())
    }

    /// Get the number of frames written
    pub fn frame_count(&self) -> u32 {
        self.samples.len() as u32
    }
}

impl Drop for QtHapWriter {
    fn drop(&mut self) {
        // Try to finalize if not already finalized and we have frames
        if !self.finalized && !self.samples.is_empty() {
            // Mark as finalized first to prevent double attempts
            self.finalized = true;
            // We can't report errors in drop, but we can try to finalize
            let _ = self.try_finalize();
        }
    }
}

impl QtHapWriter {
    /// Try to finalize without consuming self (used by Drop)
    fn try_finalize(&mut self) -> Result<(), QtWriterError> {
        if self.samples.is_empty() {
            return Err(QtWriterError::NoFrames);
        }

        // Calculate mdat size
        let mdat_end = self.mdat_position;
        let mdat_data_size = mdat_end - self.mdat_data_start;
        let mdat_atom_size = mdat_data_size + 16;

        // Update mdat size
        self.file.seek(SeekFrom::Start(self.mdat_data_start - 16))?;
        self.file.write_u32::<BigEndian>(1)?;
        self.file.write_all(b"mdat")?;
        self.file.write_u64::<BigEndian>(mdat_atom_size)?;

        // Seek to end to write moov
        self.file.seek(SeekFrom::End(0))?;

        // Write moov atom
        self.write_moov()?;

        // Ensure all data is flushed to disk
        self.file.flush()?;

        Ok(())
    }

    /// Finalize and write moov atom
    ///
    /// This must be called to complete a valid video file.
    /// After finalization, no more frames can be written.
    ///
    /// # Errors
    ///
    /// Returns an error if no frames were written or writing fails
    pub fn finalize(mut self) -> Result<(), QtWriterError> {
        if self.finalized {
            return Ok(());
        }

        if self.samples.is_empty() {
            return Err(QtWriterError::NoFrames);
        }

        // Mark as finalized first to prevent Drop from trying again
        self.finalized = true;

        // Calculate mdat size
        let mdat_end = self.mdat_position;
        let mdat_data_size = mdat_end - self.mdat_data_start;
        let mdat_atom_size = mdat_data_size + 16; // +16 for mdat header

        // Update mdat size at the beginning of mdat atom
        self.file.seek(SeekFrom::Start(self.mdat_data_start - 16))?;
        self.file.write_u32::<BigEndian>(1)?; // Extended size indicator
        self.file.write_all(b"mdat")?;
        self.file.write_u64::<BigEndian>(mdat_atom_size)?;

        // Seek to end to write moov
        self.file.seek(SeekFrom::End(0))?;

        // Write moov atom
        self.write_moov()?;

        // Ensure all data is flushed to disk
        self.file.flush()?;

        Ok(())
    }

    /// Write ftyp atom (file type)
    fn write_ftyp(file: &mut File) -> io::Result<()> {
        // ftyp atom structure:
        // - Size (4 bytes)
        // - "ftyp" (4 bytes)
        // - Major brand "qt   " (4 bytes)
        // - Minor version (4 bytes)
        // - Compatible brands (variable)
        
        let brands: [&[u8]; 2] = [b"qt  ", b"qt  "];
        let size = 8 + 4 + 4 + (brands.len() * 4);

        file.write_u32::<BigEndian>(size as u32)?;
        file.write_all(b"ftyp")?;
        file.write_all(b"qt  ")?; // Major brand
        file.write_u32::<BigEndian>(0x00000200)?; // Minor version
        
        for brand in &brands {
            file.write_all(brand)?;
        }

        Ok(())
    }

    /// Write moov atom (movie metadata)
    fn write_moov(&mut self) -> io::Result<()> {
        // Build moov content
        let mut moov_content = Vec::new();

        // Write mvhd (movie header)
        self.write_mvhd(&mut moov_content)?;

        // Write trak (track)
        self.write_trak(&mut moov_content)?;

        // And the sound's, if there is one
        if self.has_audio() {
            self.write_audio_trak(&mut moov_content)?;
        }

        // And the metadata, if any
        if !self.metadata.is_empty() {
            self.write_meta(&mut moov_content)?;
        }

        // Write moov atom header + content
        let moov_size = 8 + moov_content.len();
        self.file.write_u32::<BigEndian>(moov_size as u32)?;
        self.file.write_all(b"moov")?;
        self.file.write_all(&moov_content)?;

        Ok(())
    }

    /// Write mvhd atom (movie header)
    fn write_mvhd(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Version (1 byte) - 0 for 32-bit times
        content.write_u8(0)?;
        // Flags (3 bytes)
        content.write_all(&[0, 0, 0])?;
        // Creation time (4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        // Modification time (4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        // Timescale (4 bytes)
        content.write_u32::<BigEndian>(self.config.timescale)?;
        // Duration (4 bytes): the longer track's
        let total_duration = self.samples.iter().map(|s| s.duration as u64).sum::<u64>() as u32;
        content.write_u32::<BigEndian>(total_duration.max(self.audio_movie_duration()))?;
        // Preferred rate (4 bytes) - 1.0 (16.16 fixed point)
        content.write_u32::<BigEndian>(0x00010000)?;
        // Preferred volume (2 bytes) - 1.0 (8.8 fixed point)
        content.write_u16::<BigEndian>(0x0100)?;
        // Reserved (10 bytes)
        content.write_all(&[0; 10])?;
        // Matrix (36 bytes) - identity matrix
        let matrix = [
            0x00010000u32, 0, 0,
            0, 0x00010000u32, 0,
            0, 0, 0x40000000u32,
        ];
        for val in &matrix {
            content.write_u32::<BigEndian>(*val)?;
        }
        // Preview time (4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        // Preview duration (4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        // Poster time (4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        // Selection time (4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        // Selection duration (4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        // Current time (4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        // Next track ID (4 bytes)
        let tracks = if self.has_audio() { 2 } else { 1 };
        content.write_u32::<BigEndian>(self.track_id + tracks)?;

        // Write mvhd atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"mvhd")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write trak atom (track)
    fn write_trak(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Write tkhd (track header)
        self.write_tkhd(&mut content)?;

        // Write mdia (media)
        self.write_mdia(&mut content)?;

        // Write trak atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"trak")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write tkhd atom (track header)
    fn write_tkhd(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Version (1 byte) - 0
        content.write_u8(0)?;
        // Flags (3 bytes) - 0x000007 (track enabled, in movie, in preview)
        content.write_all(&[0, 0, 0x0F])?;
        // Creation time (4 bytes)
        content.write_u32::<BigEndian>(0)?;
        // Modification time (4 bytes)
        content.write_u32::<BigEndian>(0)?;
        // Track ID (4 bytes)
        content.write_u32::<BigEndian>(self.track_id)?;
        // Reserved (4 bytes)
        content.write_u32::<BigEndian>(0)?;
        // Duration (4 bytes)
        let total_duration = self.samples.iter().map(|s| s.duration as u64).sum::<u64>() as u32;
        content.write_u32::<BigEndian>(total_duration)?;
        // Reserved (8 bytes)
        content.write_u64::<BigEndian>(0)?;
        // Layer (2 bytes) - 0
        content.write_u16::<BigEndian>(0)?;
        // Alternate group (2 bytes) - 0
        content.write_u16::<BigEndian>(0)?;
        // Volume (2 bytes) - 0 for video
        content.write_u16::<BigEndian>(0)?;
        // Reserved (2 bytes)
        content.write_u16::<BigEndian>(0)?;
        // Matrix (36 bytes) - identity
        let matrix = [
            0x00010000u32, 0, 0,
            0, 0x00010000u32, 0,
            0, 0, 0x40000000u32,
        ];
        for val in &matrix {
            content.write_u32::<BigEndian>(*val)?;
        }
        // Width (4 bytes) - 16.16 fixed point
        content.write_u32::<BigEndian>(self.config.width << 16)?;
        // Height (4 bytes) - 16.16 fixed point
        content.write_u32::<BigEndian>(self.config.height << 16)?;

        // Write tkhd atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"tkhd")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write mdia atom (media)
    fn write_mdia(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Write mdhd (media header)
        self.write_mdhd(&mut content)?;

        // Write hdlr (handler)
        self.write_hdlr(&mut content)?;

        // Write minf (media info)
        self.write_minf(&mut content)?;

        // Write mdia atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"mdia")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write mdhd atom (media header)
    fn write_mdhd(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Version (1 byte) - 0
        content.write_u8(0)?;
        // Flags (3 bytes)
        content.write_all(&[0, 0, 0])?;
        // Creation time (4 bytes)
        content.write_u32::<BigEndian>(0)?;
        // Modification time (4 bytes)
        content.write_u32::<BigEndian>(0)?;
        // Timescale (4 bytes)
        content.write_u32::<BigEndian>(self.config.timescale)?;
        // Duration (4 bytes)
        let total_duration = self.samples.iter().map(|s| s.duration as u64).sum::<u64>() as u32;
        content.write_u32::<BigEndian>(total_duration)?;
        // Language (2 bytes) - 0 (English)
        content.write_u16::<BigEndian>(0)?;
        // Predefined (2 bytes) - 0
        content.write_u16::<BigEndian>(0)?;

        // Write mdhd atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"mdhd")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write hdlr atom (handler)
    fn write_hdlr(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Version (1 byte) - 0
        content.write_u8(0)?;
        // Flags (3 bytes)
        content.write_all(&[0, 0, 0])?;
        // Predefined (4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        // Handler type (4 bytes) - "vide" for video
        content.write_all(b"vide")?;
        // Reserved (12 bytes)
        content.write_all(&[0; 12])?;
        // Component name (null-terminated string) - empty
        content.write_u8(0)?;

        // Write hdlr atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"hdlr")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write minf atom (media info)
    fn write_minf(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Write vmhd (video media header)
        self.write_vmhd(&mut content)?;

        // Write dinf (data info)
        self.write_dinf(&mut content)?;

        // Write stbl (sample table)
        self.write_stbl(&mut content)?;

        // Write minf atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"minf")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write vmhd atom (video media header)
    fn write_vmhd(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Version (1 byte) - 0
        content.write_u8(0)?;
        // Flags (3 bytes) - 1
        content.write_all(&[0, 0, 1])?;
        // Graphics mode (2 bytes) - 0 (copy)
        content.write_u16::<BigEndian>(0)?;
        // Opcolor (6 bytes) - 0, 0, 0
        content.write_all(&[0; 6])?;

        // Write vmhd atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"vmhd")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write dinf atom (data info)
    fn write_dinf(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Write dref (data reference)
        self.write_dref(&mut content)?;

        // Write dinf atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"dinf")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write dref atom (data reference)
    fn write_dref(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Version (1 byte) - 0
        content.write_u8(0)?;
        // Flags (3 bytes)
        content.write_all(&[0, 0, 0])?;
        // Entry count (4 bytes) - 1
        content.write_u32::<BigEndian>(1)?;

        // Self-contained data reference entry (url)
        // Size (4 bytes)
        content.write_u32::<BigEndian>(12)?;
        // Type (4 bytes) - "url "
        content.write_all(b"url ")?;
        // Version/flags (4 bytes) - 1 (self-contained)
        content.write_u32::<BigEndian>(1)?;

        // Write dref atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"dref")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write stbl atom (sample table)
    fn write_stbl(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Write stsd (sample description) - HAP specific
        self.write_stsd(&mut content)?;

        // Write stts (time to sample)
        self.write_stts(&mut content)?;

        // Write stsc (sample to chunk)
        self.write_stsc(&mut content)?;

        // Write stsz (sample size)
        self.write_stsz(&mut content)?;

        // Write chunk offsets (co64 for large files, stco for small)
        self.write_chunk_offsets(&mut content)?;

        // Write stbl atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"stbl")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write stsd atom (sample description)
    fn write_stsd(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Version (1 byte) - 0
        content.write_u8(0)?;
        // Flags (3 bytes)
        content.write_all(&[0, 0, 0])?;
        // Entry count (4 bytes) - 1
        content.write_u32::<BigEndian>(1)?;

        // Video sample entry
        self.write_video_sample_entry(&mut content)?;

        // Write stsd atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"stsd")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write video sample entry for HAP
    fn write_video_sample_entry(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Sample entry base:
        // Reserved (6 bytes)
        content.write_all(&[0; 6])?;
        // Data reference index (2 bytes) - 1
        content.write_u16::<BigEndian>(1)?;

        // Visual sample entry:
        // Predefined (2 bytes) - 0
        content.write_u16::<BigEndian>(0)?;
        // Reserved (2 bytes) - 0
        content.write_u16::<BigEndian>(0)?;
        // Predefined (3 * 4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        content.write_u32::<BigEndian>(0)?;
        content.write_u32::<BigEndian>(0)?;
        // Width (2 bytes)
        content.write_u16::<BigEndian>(self.config.width as u16)?;
        // Height (2 bytes)
        content.write_u16::<BigEndian>(self.config.height as u16)?;
        // Horizontal resolution (4 bytes) - 72 dpi (16.16 fixed point)
        content.write_u32::<BigEndian>(0x00480000)?;
        // Vertical resolution (4 bytes) - 72 dpi
        content.write_u32::<BigEndian>(0x00480000)?;
        // Reserved (4 bytes) - 0
        content.write_u32::<BigEndian>(0)?;
        // Frame count (2 bytes) - 1
        content.write_u16::<BigEndian>(1)?;

        // Compressor name (32 bytes) - null-terminated string
        let codec_name = self.config.codec.codec_name();
        let mut name_bytes = vec![0u8; 32];
        name_bytes[0] = codec_name.len() as u8;
        name_bytes[1..1 + codec_name.len()].copy_from_slice(codec_name.as_bytes());
        content.write_all(&name_bytes)?;

        // Depth (2 bytes) - 24
        content.write_u16::<BigEndian>(24)?;
        // Predefined (2 bytes) - -1 (0xFFFF)
        content.write_i16::<BigEndian>(-1)?;

        // Write sample entry
        let codec_fourcc = self.config.codec.codec_name().as_bytes();
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(codec_fourcc)?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write stts atom (time to sample)
    fn write_stts(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Version (1 byte) - 0
        content.write_u8(0)?;
        // Flags (3 bytes)
        content.write_all(&[0, 0, 0])?;
        // Entry count (4 bytes)
        content.write_u32::<BigEndian>(1)?;
        // Sample count (4 bytes)
        content.write_u32::<BigEndian>(self.samples.len() as u32)?;
        // Sample duration (4 bytes)
        content.write_u32::<BigEndian>(self.config.sample_duration())?;

        // Write stts atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"stts")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write stsc atom (sample to chunk)
    fn write_stsc(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut content = Vec::new();

        // Version (1 byte) - 0
        content.write_u8(0)?;
        // Flags (3 bytes)
        content.write_all(&[0, 0, 0])?;
        // Entry count (4 bytes) - 1 (one chunk per sample for simplicity)
        content.write_u32::<BigEndian>(1)?;
        // First chunk (4 bytes) - 1
        content.write_u32::<BigEndian>(1)?;
        // Samples per chunk (4 bytes)
        content.write_u32::<BigEndian>(1)?;
        // Sample description index (4 bytes) - 1
        content.write_u32::<BigEndian>(1)?;

        // Write stsc atom
        writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
        writer.write_all(b"stsc")?;
        writer.write_all(&content)?;

        Ok(())
    }

    /// Write stsz atom (sample size)
    fn write_stsz(&self, writer: &mut dyn Write) -> io::Result<()> {
        write_stsz_of(&self.samples, writer)
    }

    /// Write chunk offset atom — uses co64 (64-bit) if any offset exceeds 4 GB,
    /// otherwise uses stco (32-bit) for maximum compatibility.
    fn write_chunk_offsets(&self, writer: &mut dyn Write) -> io::Result<()> {
        write_chunk_offsets_of(&self.samples, writer)
    }
}

/// Write stsz atom (sample size) for `samples`
fn write_stsz_of(samples: &[SampleInfo], writer: &mut dyn Write) -> io::Result<()> {
    let mut content = Vec::new();

    // Version (1 byte) - 0
    content.write_u8(0)?;
    // Flags (3 bytes)
    content.write_all(&[0, 0, 0])?;
    // Sample size (4 bytes) - 0 (variable size)
    content.write_u32::<BigEndian>(0)?;
    // Sample count (4 bytes)
    content.write_u32::<BigEndian>(samples.len() as u32)?;

    // Sample sizes
    for sample in samples {
        content.write_u32::<BigEndian>(sample.size)?;
    }

    atom(writer, b"stsz", &content)
}

/// Write chunk offset atom for `samples`, one chunk each — co64 (64-bit) if
/// any offset exceeds 4 GB, otherwise stco (32-bit) for maximum compatibility.
fn write_chunk_offsets_of(samples: &[SampleInfo], writer: &mut dyn Write) -> io::Result<()> {
    let needs_64bit = samples.iter().any(|s| s.offset > u32::MAX as u64);

    let mut content = Vec::new();

    // Version (1 byte) + Flags (3 bytes)
    content.write_u8(0)?;
    content.write_all(&[0, 0, 0])?;
    // Entry count
    content.write_u32::<BigEndian>(samples.len() as u32)?;

    if needs_64bit {
        for sample in samples {
            content.write_u64::<BigEndian>(sample.offset)?;
        }
        atom(writer, b"co64", &content)
    } else {
        for sample in samples {
            content.write_u32::<BigEndian>(sample.offset as u32)?;
        }
        atom(writer, b"stco", &content)
    }
}

/// Write an atom: its size, its type, then `content`
fn atom(writer: &mut dyn Write, kind: &[u8; 4], content: &[u8]) -> io::Result<()> {
    writer.write_u32::<BigEndian>(8 + content.len() as u32)?;
    writer.write_all(kind)?;
    writer.write_all(content)
}

/// An MPEG-4 descriptor: its tag, its length (in the four-byte form Apple's
/// writers use), then `body`
fn descriptor(tag: u8, body: &[u8]) -> Vec<u8> {
    let n = body.len() as u32;
    let mut d = vec![
        tag,
        0x80 | ((n >> 21) & 0x7F) as u8,
        0x80 | ((n >> 14) & 0x7F) as u8,
        0x80 | ((n >> 7) & 0x7F) as u8,
        (n & 0x7F) as u8,
    ];
    d.extend_from_slice(body);
    d
}

/// The movie's metadata
impl QtHapWriter {
    /// Write the meta atom as AVFoundation writes it: an `mdta` handler, the
    /// `keys`, and an `ilst` of UTF-8 `data`, one item per key (by its
    /// 1-based place in `keys`)
    fn write_meta(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut meta = Vec::new();

        let mut hdlr = Vec::new();
        hdlr.write_u32::<BigEndian>(0)?; // version, flags
        hdlr.write_u32::<BigEndian>(0)?; // predefined
        hdlr.write_all(b"mdta")?;
        hdlr.write_all(&[0; 12])?; // reserved
        hdlr.write_all(&[0, 0])?; // name
        atom(&mut meta, b"hdlr", &hdlr)?;

        let mut keys = Vec::new();
        keys.write_u32::<BigEndian>(0)?; // version, flags
        keys.write_u32::<BigEndian>(self.metadata.len() as u32)?;
        for (key, _) in &self.metadata {
            atom(&mut keys, b"mdta", key.as_bytes())?;
        }
        atom(&mut meta, b"keys", &keys)?;

        let mut ilst = Vec::new();
        for (i, (_, value)) in self.metadata.iter().enumerate() {
            let mut data = Vec::new();
            data.write_u32::<BigEndian>(1)?; // type: UTF-8
            data.write_u32::<BigEndian>(0)?; // locale
            data.write_all(value.as_bytes())?;
            let mut item = Vec::new();
            atom(&mut item, b"data", &data)?;
            atom(&mut ilst, &(i as u32 + 1).to_be_bytes(), &item)?;
        }
        atom(&mut meta, b"ilst", &ilst)?;

        atom(writer, b"meta", &meta)
    }
}

/// The sound track's atoms
impl QtHapWriter {
    /// Whether there is a sound track with something in it
    fn has_audio(&self) -> bool {
        self.audio.as_ref().is_some_and(|(_, p)| !p.is_empty())
    }

    /// The sound's length in the movie's timescale: its frames, less the
    /// encoder delay skipped
    fn audio_movie_duration(&self) -> u32 {
        let Some((config, packets)) = &self.audio else {
            return 0;
        };
        let frames = (packets.len() as u64 * config.frames_per_packet as u64)
            .saturating_sub(config.priming as u64);
        (frames * self.config.timescale as u64 / config.sample_rate as u64) as u32
    }

    /// Write the sound's trak atom
    fn write_audio_trak(&self, writer: &mut dyn Write) -> io::Result<()> {
        let Some((config, packets)) = &self.audio else {
            return Ok(());
        };
        let mut trak = Vec::new();

        // tkhd: enabled, in movie and preview; full volume
        let mut tkhd = Vec::new();
        tkhd.write_u8(0)?;
        tkhd.write_all(&[0, 0, 0x0F])?;
        tkhd.write_u32::<BigEndian>(0)?; // creation time
        tkhd.write_u32::<BigEndian>(0)?; // modification time
        tkhd.write_u32::<BigEndian>(self.track_id + 1)?;
        tkhd.write_u32::<BigEndian>(0)?; // reserved
        tkhd.write_u32::<BigEndian>(self.audio_movie_duration())?;
        tkhd.write_u64::<BigEndian>(0)?; // reserved
        tkhd.write_u16::<BigEndian>(0)?; // layer
        tkhd.write_u16::<BigEndian>(0)?; // alternate group
        tkhd.write_u16::<BigEndian>(0x0100)?; // volume 1.0
        tkhd.write_u16::<BigEndian>(0)?; // reserved
        for val in [0x00010000u32, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000] {
            tkhd.write_u32::<BigEndian>(val)?;
        }
        tkhd.write_u32::<BigEndian>(0)?; // width
        tkhd.write_u32::<BigEndian>(0)?; // height
        atom(&mut trak, b"tkhd", &tkhd)?;

        // edts: the encoder's delay skipped, so the sound starts with the picture
        if config.priming > 0 {
            let mut elst = Vec::new();
            elst.write_u32::<BigEndian>(0)?; // version, flags
            elst.write_u32::<BigEndian>(1)?; // entry count
            elst.write_u32::<BigEndian>(self.audio_movie_duration())?; // segment duration (movie timescale)
            elst.write_i32::<BigEndian>(config.priming as i32)?; // media time (media timescale)
            elst.write_u32::<BigEndian>(0x00010000)?; // rate 1.0
            let mut edts = Vec::new();
            atom(&mut edts, b"elst", &elst)?;
            atom(&mut trak, b"edts", &edts)?;
        }

        // mdia: mdhd, hdlr, minf
        let mut mdia = Vec::new();
        let media_duration = packets.len() as u64 * config.frames_per_packet as u64;
        let mut mdhd = Vec::new();
        mdhd.write_u32::<BigEndian>(0)?; // version, flags
        mdhd.write_u32::<BigEndian>(0)?; // creation time
        mdhd.write_u32::<BigEndian>(0)?; // modification time
        mdhd.write_u32::<BigEndian>(config.sample_rate)?; // timescale
        mdhd.write_u32::<BigEndian>(media_duration as u32)?;
        mdhd.write_u16::<BigEndian>(0)?; // language
        mdhd.write_u16::<BigEndian>(0)?; // quality
        atom(&mut mdia, b"mdhd", &mdhd)?;

        let mut hdlr = Vec::new();
        hdlr.write_u32::<BigEndian>(0)?; // version, flags
        hdlr.write_all(b"mhlr")?; // component type: a media handler (QuickTime)
        hdlr.write_all(b"soun")?;
        hdlr.write_all(&[0; 12])?; // reserved
        hdlr.write_u8(0)?; // component name
        atom(&mut mdia, b"hdlr", &hdlr)?;

        let mut minf = Vec::new();
        let mut smhd = Vec::new();
        smhd.write_u32::<BigEndian>(0)?; // version, flags
        smhd.write_i16::<BigEndian>(0)?; // balance
        smhd.write_u16::<BigEndian>(0)?; // reserved
        atom(&mut minf, b"smhd", &smhd)?;
        self.write_dinf(&mut minf)?;

        // stbl: one packet a sample, one sample a chunk
        let mut stbl = Vec::new();
        Self::write_audio_stsd(config, &mut stbl)?;
        let mut stts = Vec::new();
        stts.write_u32::<BigEndian>(0)?; // version, flags
        stts.write_u32::<BigEndian>(1)?; // entry count
        stts.write_u32::<BigEndian>(packets.len() as u32)?;
        stts.write_u32::<BigEndian>(config.frames_per_packet)?;
        atom(&mut stbl, b"stts", &stts)?;
        let mut stsc = Vec::new();
        stsc.write_u32::<BigEndian>(0)?; // version, flags
        stsc.write_u32::<BigEndian>(1)?; // entry count
        stsc.write_u32::<BigEndian>(1)?; // first chunk
        stsc.write_u32::<BigEndian>(1)?; // samples per chunk
        stsc.write_u32::<BigEndian>(1)?; // sample description index
        atom(&mut stbl, b"stsc", &stsc)?;
        write_stsz_of(packets, &mut stbl)?;
        write_chunk_offsets_of(packets, &mut stbl)?;
        atom(&mut minf, b"stbl", &stbl)?;

        atom(&mut mdia, b"minf", &minf)?;
        atom(&mut trak, b"mdia", &mdia)?;
        atom(writer, b"trak", &trak)
    }

    /// Write the sound's stsd atom: one mp4a entry, with its esds
    fn write_audio_stsd(config: &AudioConfig, writer: &mut dyn Write) -> io::Result<()> {
        // esds: ES_Descriptor(DecoderConfigDescriptor(DecoderSpecificInfo), SLConfigDescriptor)
        let mut decoder = vec![
            0x40, // object type: MPEG-4 audio
            0x15, // stream type: audio (0x05 << 2), reserved bit set
            0, 0, 0, // buffer size
        ];
        decoder.write_u32::<BigEndian>(config.average_bitrate)?; // max bitrate
        decoder.write_u32::<BigEndian>(config.average_bitrate)?; // average bitrate
        decoder.extend(descriptor(0x05, &config.decoder_config));
        let mut es = vec![0, 0, 0]; // ES_ID, flags
        es.extend(descriptor(0x04, &decoder));
        es.extend(descriptor(0x06, &[0x02]));
        let mut esds = vec![0, 0, 0, 0]; // version, flags
        esds.extend(descriptor(0x03, &es));

        // QuickTime's sound sample description, version 1, as Apple's and
        // FFmpeg's .mov writers make it: the esds inside a wave atom
        let mut entry = Vec::new();
        entry.write_all(&[0; 6])?; // reserved
        entry.write_u16::<BigEndian>(1)?; // data reference index
        entry.write_u16::<BigEndian>(1)?; // version
        entry.write_u16::<BigEndian>(0)?; // revision
        entry.write_u32::<BigEndian>(0)?; // vendor
        entry.write_u16::<BigEndian>(config.channels)?;
        entry.write_u16::<BigEndian>(16)?; // sample size
        entry.write_i16::<BigEndian>(-2)?; // compression id: compressed, variable
        entry.write_u16::<BigEndian>(0)?; // packet size
        entry.write_u32::<BigEndian>(config.sample_rate << 16)?; // sample rate (16.16)
        entry.write_u32::<BigEndian>(config.frames_per_packet)?; // samples per packet
        entry.write_u32::<BigEndian>(0)?; // bytes per packet (variable)
        entry.write_u32::<BigEndian>(0)?; // bytes per frame (variable)
        entry.write_u32::<BigEndian>(2)?; // bytes per sample
        let mut wave = Vec::new();
        atom(&mut wave, b"frma", b"mp4a")?;
        atom(&mut wave, b"mp4a", &[0; 4])?;
        atom(&mut wave, b"esds", &esds)?;
        wave.write_all(&[0, 0, 0, 8, 0, 0, 0, 0])?; // terminator atom
        atom(&mut entry, b"wave", &wave)?;

        let mut stsd = Vec::new();
        stsd.write_u32::<BigEndian>(0)?; // version, flags
        stsd.write_u32::<BigEndian>(1)?; // entry count
        atom(&mut stsd, b"mp4a", &entry)?;
        atom(writer, b"stsd", &stsd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn test_video_config() {
        let config = VideoConfig::new(1920, 1080, 30.0, HapFormat::HapY);
        assert_eq!(config.width, 1920);
        assert_eq!(config.height, 1080);
        assert_eq!(config.fps, 30.0);
        assert_eq!(config.timescale, 3000);
        assert_eq!(config.sample_duration(), 100);
    }

    #[test]
    fn test_write_hap_file() {
        let temp_dir = std::env::temp_dir();
        let output_path = temp_dir.join("test_hap_writer.mov");

        {
            let config = VideoConfig::new(64, 64, 30.0, HapFormat::Hap1);
            let mut writer = QtHapWriter::create(&output_path, config).unwrap();

            // Write a few dummy frames (not valid HAP, but tests structure)
            for i in 0..5 {
                let mut frame_data = vec![0u8; 100];
                frame_data[0] = 0xAB;
                frame_data[4] = i as u8;
                writer.write_frame(&frame_data).unwrap();
            }

            assert_eq!(writer.frame_count(), 5);

            writer.finalize().unwrap();
        }

        // Verify file was created
        assert!(output_path.exists());

        // Read and verify basic structure
        let mut file = File::open(&output_path).unwrap();
        let mut data = Vec::new();
        file.read_to_end(&mut data).unwrap();

        // Check ftyp signature
        assert_eq!(&data[4..8], b"ftyp");
        assert_eq!(&data[8..12], b"qt  ");

        // Check mdat atom exists
        let mdat_pos = data.windows(4).position(|w| w == b"mdat").unwrap();
        assert!(mdat_pos > 0);

        // Check moov atom exists at end
        let moov_pos = data.windows(4).rposition(|w| w == b"moov").unwrap();
        assert!(moov_pos > 0);

        // Cleanup
        let _ = std::fs::remove_file(&output_path);
    }

    #[test]
    fn test_write_hap_file_with_audio() {
        let output_path = std::env::temp_dir().join("test_hap_writer_audio.mov");
        // AAC-LC, 48 kHz, stereo
        let asc = vec![0x11, 0x90];
        {
            let config = VideoConfig::new(64, 64, 30.0, HapFormat::Hap1);
            let mut audio = AudioConfig::aac(48000, 2, asc.clone());
            audio.priming = 2112;
            let mut writer = QtHapWriter::create_with_audio(&output_path, config, audio).unwrap();
            for i in 0..5u8 {
                writer.write_frame(&[0xAB, 0, 0, 0, i]).unwrap();
                writer.write_audio(&[0x21, i, 0x7F]).unwrap();
                writer.write_audio(&[0x21, i, 0x7E, 0x00]).unwrap();
            }
            assert_eq!((writer.frame_count(), writer.audio_packet_count()), (5, 10));
            writer.finalize().unwrap();
        }

        let mut data = Vec::new();
        File::open(&output_path)
            .unwrap()
            .read_to_end(&mut data)
            .unwrap();
        let count = |what: &[u8]| data.windows(what.len()).filter(|w| *w == what).count();
        // Two tracks: the video's and the sound's, which skips the encoder's delay
        assert_eq!(count(b"trak"), 2);
        assert_eq!(count(b"soun"), 1);
        assert_eq!(count(b"elst"), 1);
        // QuickTime's sound description: mp4a, its esds in a wave atom,
        // carrying the decoder's setup
        assert_eq!(count(b"wave"), 1);
        let esds = data.windows(4).position(|w| w == b"esds").unwrap();
        assert!(data[esds..esds + 64]
            .windows(asc.len())
            .any(|w| w == asc.as_slice()));

        // The reader still finds the video, and only it
        let reader = crate::QtHapReader::open(&output_path).unwrap();
        assert_eq!((reader.resolution(), reader.frame_count()), ((64, 64), 5));

        // No sound track: writing sound is refused
        let plain = std::env::temp_dir().join("test_hap_writer_no_audio.mov");
        let mut writer =
            QtHapWriter::create(&plain, VideoConfig::new(64, 64, 30.0, HapFormat::Hap1)).unwrap();
        assert!(matches!(
            writer.write_audio(&[1, 2, 3]),
            Err(QtWriterError::InvalidConfig(_))
        ));
        writer.write_frame(&[0xAB; 8]).unwrap();
        writer.finalize().unwrap();

        let _ = std::fs::remove_file(&output_path);
        let _ = std::fs::remove_file(&plain);
    }

    #[test]
    fn test_metadata_reads_back() {
        let output_path = std::env::temp_dir().join("test_hap_writer_metadata.mov");
        {
            let config = VideoConfig::new(64, 64, 30.0, HapFormat::Hap1);
            let mut writer = QtHapWriter::create(&output_path, config).unwrap();
            writer.set_metadata("com.example.clip", r#"{"in":1.5,"out":9.25}"#);
            writer.set_metadata("com.example.source", "film.mov");
            writer.set_metadata("com.example.clip", r#"{"in":2.0,"out":9.25}"#);
            writer.write_frame(&[0xAB; 8]).unwrap();
            writer.finalize().unwrap();
        }
        let reader = crate::QtHapReader::open(&output_path).unwrap();
        assert_eq!(
            reader.metadata(),
            &[
                (
                    "com.example.clip".to_string(),
                    r#"{"in":2.0,"out":9.25}"#.to_string()
                ),
                ("com.example.source".to_string(), "film.mov".to_string()),
            ]
        );
        assert_eq!(
            reader.metadata_value("com.example.source"),
            Some("film.mov")
        );
        assert_eq!(reader.metadata_value("com.example.none"), None);
        assert_eq!(reader.frame_count(), 1);
        let _ = std::fs::remove_file(&output_path);
    }

    #[test]
    fn test_write_no_frames() {
        let temp_dir = std::env::temp_dir();
        let output_path = temp_dir.join("test_empty.mov");

        let config = VideoConfig::new(64, 64, 30.0, HapFormat::Hap1);
        let writer = QtHapWriter::create(&output_path, config).unwrap();

        // Try to finalize without writing frames
        let result = writer.finalize();
        assert!(matches!(result, Err(QtWriterError::NoFrames)));

        // Cleanup if file exists
        let _ = std::fs::remove_file(&output_path);
    }

    #[test]
    fn test_ftyp_atom_size() {
        let temp_dir = std::env::temp_dir();
        let output_path = temp_dir.join("test_ftyp_size.mov");

        let config = VideoConfig::new(64, 64, 30.0, HapFormat::Hap1);
        let mut writer = QtHapWriter::create(&output_path, config).unwrap();
        writer.write_frame(&[0xABu8; 100]).unwrap();
        writer.finalize().unwrap();

        let mut file = File::open(&output_path).unwrap();
        let mut data = Vec::new();
        file.read_to_end(&mut data).unwrap();

        // ftyp declared size must match actual content
        let ftyp_size = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
        assert_eq!(&data[4..8], b"ftyp");
        // The next atom must start exactly at ftyp_size offset
        let next_atom_type = &data[ftyp_size + 4..ftyp_size + 8];
        assert_eq!(next_atom_type, b"mdat", "atom after ftyp must be mdat");

        let _ = std::fs::remove_file(&output_path);
    }

    #[test]
    #[cfg(feature = "cpu-compression")]
    fn test_roundtrip_encode_decode() {
        use crate::{QtHapReader, HapFrameEncoder, CompressionMode};

        let temp_dir = std::env::temp_dir();
        let output_path = temp_dir.join("test_roundtrip.mov");

        let width = 64u32;
        let height = 64u32;
        let frame_count = 5u32;

        // Encode
        {
            let config = VideoConfig::new(width, height, 30.0, HapFormat::Hap1);
            let mut encoder = HapFrameEncoder::new(HapFormat::Hap1, width, height).unwrap();
            encoder.set_compression(CompressionMode::Snappy);
            let mut writer = QtHapWriter::create(&output_path, config).unwrap();

            for _ in 0..frame_count {
                let rgba = vec![128u8; (width * height * 4) as usize];
                let hap_frame = encoder.encode(&rgba).unwrap();
                writer.write_frame(&hap_frame).unwrap();
            }

            writer.finalize().unwrap();
        }

        // Decode and verify
        {
            let mut reader = QtHapReader::open(&output_path).unwrap();
            assert_eq!(reader.resolution(), (width, height));
            assert_eq!(reader.frame_count(), frame_count);

            // Read every frame
            for i in 0..frame_count {
                let frame = reader.read_frame(i).unwrap();
                assert!(!frame.data.is_empty());
            }
        }

        let _ = std::fs::remove_file(&output_path);
    }
}
