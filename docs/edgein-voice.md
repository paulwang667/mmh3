# EdgeIn multimodal conversation and duplex voice on mmh3 Metal

`mmh3-edgein` runs a single local conversation in one Rust process on Apple
Silicon. The binary reads safetensors, config and tokenizer data directly.
It uses mmh3's native Metal backend throughout inference. It has no dependency
on Python, libtorch, Candle, or model-supplied executable code.

- `mmh3-core` provides the memory-mapped tensor reader and BPE tokenizer.
- `mmh3-ace` supplies the [Q8_0 Thinker](edgein-benchmarks.md), weight decoding,
  CPU math and sampling RNG. The independent acoustic window uses the first
  eight layers and final norm without changing conversation KV or recurrent
  state. Decision taps use layers 8, 10 and 12.
- `mmh3-metal` runs the audio encoder, learned state and decision heads,
  Talker and causal codec. Talker receives normalized embeddings and the
  layer 16 and 24 activations. A packed BF16 projection feeds a single
  kernel for Q/K normalization, rotary positions and KV writes. Talker
  grows its KV buffers geometrically and reuses them across resets.
  The codec overwrites the oldest slot of a 72-frame ring and reads in
  chronological order. Causal window gathering, depthwise convolution and
  overlap-add each update their history in the same pass as their output.
- The 3.84 s acoustic window moves by 16 mel hops. Convolution chunks
  realign every three input frames. When the overlapping PCM is identical,
  365 of 387 spectra are reused before normalization. The encoder recomputes
  both edges and the running peak. It reuses complete convolution chunks or
  individual rows when their normalized inputs and padding match exactly.
  It recomputes bidirectional attention on changed windows. An identical
  PCM window can reuse the entire classification input. By default, playback timing and StateHead still
  update every frame.
- The tower's dense projections use 64-output by 32-input tiles. A
  lossless 16-bit encoding reduces weight reads when every value in
  the matrix can be reconstructed exactly. Other matrices use FP32.
  The encoder, eight Thinker layers and
  StateHead pass Metal arrays directly. Only the eight state scores return
  to the host. Both scheduling modes restore the fixed prompt's recurrent
  state and K/V history for every new acoustic window. Tests also compute
  the combined prompt and audio from zero state for comparison.
- RustFFT computes microphone spectra. hound handles WAV files. Base64 and
  serde_json carry the streaming protocol. Native clients can instead use
  [Session](../crates/mmh3-edgein/src/session.rs) and receive PCM directly.

## Build and weights

Run from the repository root on macOS with the Rust and Metal toolchains.
The locked earshot 2.0.0 crate requires Rust 1.95 or newer.

```sh
cargo build --locked --release -p mmh3-edgein
cargo tree --locked -p mmh3-edgein --depth 1
```

Use the [EdgeIn-Omni-2B 2.0.1 checkpoint](https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B/tree/be129bcbf3248bd3144fd6fb69126ea74af5510c).
Layer sizes, thresholds and the token layout target that release. The
[EdgeInstant reference implementation](https://github.com/EdgeInstant/EdgeIn-Omni-2B/tree/ce60d86f8f25127a1659fc9dfb05f5825c7750f4)
documents the model architecture. Keep the license files with the weights.
Allow about 6.4 GB for the release and additional space for the embedding cache.

```sh
(
  set -eu
  mkdir -p models/edgein
  cd models/edgein
  base=https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B/resolve/be129bcbf3248bd3144fd6fb69126ea74af5510c
  for f in MD5SUMS LICENSE LICENSE-CODE NOTICE config.json tokenizer.json \
      model-lm-0.safetensors model-v2m-audio.safetensors \
      model-duplex.safetensors decision.safetensors; do
    if [ ! -f "$f" ]; then
      curl -fLsS --retry 3 -C - -o "$f.part" "$base/$f"
      mv "$f.part" "$f"
    fi
    if [ "$f" = MD5SUMS ]; then
      echo "1424c4b6ed96895728dadbf86da88e1fc0759406ce8158f961e2549167357746  MD5SUMS" | shasum -a 256 -c -
    else
      test "$(md5 -q "$f")" = "$(awk -v file="$f" '$2 == file {print $1}' MD5SUMS)"
    fi
  done
)
```

The CLI defaults to `models/edgein`. To select another copy use `--checkpoint DIR`.

## Replay one question

```sh
say -v Samantha --file-format=WAVE --data-format=LEI16@16000 \
  -o target/question.wav 'What is the capital of France?'
target/release/mmh3-edgein --wav target/question.wav --max-new 32 \
  --output target/edgein-native.wav
```

The WAV reader accepts mono PCM16 at 16 kHz. It adds 12 silent frames to
allow endpoint detection and stops feeding frames when an answer starts.
Each generated block is immediately acknowledged in this mode. The output
is mono PCM16 at 24 kHz. The generation limit defaults to 64 text tokens.

## Text, images and video

Use one question per invocation. Choose a typed prompt or a spoken WAV.
Both produce an `end` event with the answer text and a 24 kHz WAV. Add one
optional image or video to either question type.

```sh
target/release/mmh3-edgein --prompt 'What is the capital of France?' --output target/text.wav
target/release/mmh3-edgein --image photo.png --prompt 'Describe this image.' --output target/photo.wav
target/release/mmh3-edgein --video clip.mp4 --prompt 'What changed?' --output target/clip.wav
target/release/mmh3-edgein --image photo.jpg --wav target/question.wav \
  --parallel-listen --duplex-bench --output target/visual-answer.wav
```

Local media files are limited to 96 MiB each. The Rust image reader accepts
JPEG and PNG up to 24 megapixels and applies EXIF orientation. The MP4 reader
and VideoToolbox decode an H.264 video track with at most 3,600 frames and
even dimensions up to 4,096 × 2,160 pixels in area. Sampling selects at most
eight frames spanning the first to last presentation timestamps. Short events
between samples can be missed. Supply the question audio separately.
The MP4 soundtrack is ignored.

The visual transformer loads lazily from the Thinker shard. Projection
weights go straight from BF16 checkpoint bytes to 64 × 32 tiles. A 64-row
Metal kernel expands them in registers for FP32 accumulation and fuses
bias, residual addition or the appropriate GELU. It projects
16 × 16 patches across pairs of frames, repeats a still or the last odd
frame, runs 24 Metal attention blocks, then merges groups of four patches.
The Thinker uses temporal and spatial rotary coordinates while tracking the
actual context rows separately. The implementation follows the checkpoint
configuration and the [Qwen3.5 visual model](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py).
Video blocks carry the midpoint timestamp of each pair. When both RGB
images of a temporal pair match a prepared pair exactly, encoding can
reuse its features. The Thinker still receives every block with its own
timestamp and positions. A new turn clears pending camera features.

For files, the runtime prepares a separate conversation snapshot before
the question. `visual_ready.seconds` includes file decoding, lazy vision
loading, visual encoding and Thinker prefill. `first_audio_s` starts at
the question after this preparation. Add the two for latency from file
processing to first audio, excluding base model startup. On an M1 a
two-second 256 × 256 red-to-blue H.264 fixture took 5.48 s to prepare and
0.51 s from the typed question to the first audio block in one run. The
answer was “从红色变成了蓝色。” Moving prefill before the question preserved
all 42,240 samples byte for byte.

## Measure listening during playback

```sh
target/release/mmh3-edgein --wav target/question.wav --max-new 32 \
  --duplex-bench --output target/edgein-duplex.wav
```

The benchmark acknowledges each block immediately and feeds the listening
path after every two blocks. Each input frame contains 160 ms
of deterministic background noise at ±32 PCM16 counts, with playback
marked active. The simulated clock follows generated samples. The command
fails if the model interrupts its own reply. Use the semantic interruption
test below to exercise actual overlapping speech.

Both replay modes report the following fields in the final `saved` event.

| Field | Measurement |
|---|---|
| `first_audio_s` | Start of WAV replay through the first output block, including the question |
| `mean_listen_ms`, `listen_frames` | Mean cost and count of pre-reply input frames, excluding the first frame and turn decisions |
| `playback_input_frames` | Number of 160 ms frames processed while answering |
| `playback_listen_ms` | Total time spent processing these frames, including any CPU detection |
| `playback_overlap_ms` | Time in acoustic evaluation with speech generation in flight, including host scheduling and GPU waits |
| `playback_overlap_frames` | Playback frames with a positive overlap interval |
| `vad_skipped_frames` | Frames retained in the microphone buffers that bypassed the GPU classifier |
| `state_deferred_frames` | Playback frames retained between scheduled window evaluations |
| `playback_state_frames` | Playback frames evaluated by StateHead, including identical-window cache hits |
| `min_start_buffer_ms` | Largest positive delay relative to each block's due time from first output, assuming immediate ACKs |
| `prebuffer_blocks` | Simulated startup threshold, default 3 for parallel duplex WAV and 4 for other file replays |
| `prebuffer_delay_ms` | Extra time from the first block to release of the startup buffer |
| `immediate_stall_ms` | Estimated total playback gaps with first-block delivery and a six-block limit |
| `buffered_stall_ms` | Estimated gaps on the same trace with the selected startup threshold and six-block limit |
| `mean_output_block_ms` | Time from first output through reply finalization divided by remaining 80 ms blocks |
| `rtf` | Mean output block time divided by 80 ms, including any listening during playback |
| `elapsed` | Replay through WAV finalization, excluding model initialization |

An RTF above 1 means generation fell behind playback. An average below 1
does not guarantee gap-free playback. A missing interval yields JSON `null`.
`min_start_buffer_ms` assumes an unbounded queue. The two stall estimates
replay the measured inter-block intervals against a continuous 24 kHz
clock. Production waits for one free slot at the six-block limit and
playback resumes as soon as the next block arrives. Transport latency,
coarse ACKs and hardware buffers are excluded. In WAV mode
`--prebuffer-blocks N` changes only this simulation. The measured RTF and
first block still use the original generation timeline.

## Concurrent listening and generation

Use `--parallel-listen` to give the complete acoustic pipeline its own
Metal queue. The following commands leave VAD off and evaluate every
160 ms frame during playback. On the tested M1, start with four
blocks (320 ms) for playback. Three blocks (240 ms) reduce the startup
threshold but occasionally underrun on long answers. The streaming API
keeps immediate first-block delivery unless a threshold is specified.

```sh
target/release/mmh3-edgein --stdio --parallel-listen --playback-stride 1 --prebuffer-blocks 4
target/release/mmh3-edgein --wav target/bench-input.wav --max-new 32 \
  --duplex-bench --parallel-listen --playback-stride 1 --prebuffer-blocks 4 \
  --output target/edgein-parallel.wav
```

The default session uses one queue. Both modes use independent listening
and conversation stacks with Metal buffers over the same immutable Q8_0 weight pages
for the first eight Thinker layers. AudioEncoder and StateHead stay on
the listening queue. A persistent worker runs the live Thinker, Talker
and codec on the original queue. Each queue has private mutable state.
In parallel mode both contexts reuse one serial Metal compute encoder
across consecutive dispatches, ending it at MPS calls and command buffer
boundaries. These contexts submit automatically after 24 operations and
leave at most one batch outstanding after each submission. A later serial
dispatch can write a discarded temporary of the same size. CPU uploads
use only fresh or completed buffers. Small uploads up to 32 KiB can also
return to the pool. The overlap counters measure host tasks in flight.
Their time is already included in `playback_listen_ms`.

The worker can prepare at most two unpublished blocks. Staged, unpublished
and unacknowledged audio together must fit within six blocks. Each poll
refreshes the absolute block limit for the current turn, so an active job
can use newly available space while the session classifies the next
microphone frame. Repeated polls with the same limit create no extra work.
While classifying a microphone frame with at least four released blocks
still unplayed, the session allows only one new block ahead of publication.
This leaves more GPU time for the listener. It can finish an already
started step. Startup audio still held by the session does not count
towards this margin. The listener checks for a free slot between the
tower and the Thinker.
At the limit the worker may decode one token requested by the Talker
without generating another audio block. At speech EOS, the
worker computes the provisional turn delimiter while queued PCM plays.
Confirmation or a stop still determines the final history. The worker
returns steps individually. Only the session publishes them and advances
the ACK ceiling. A normal microphone frame returns `consumed` as soon as
its classification finishes. A semantic decision or stop asks the
worker to pause between steps before using the live conversation. On
stop the session discards unpublished output and restores only tokens
whose audio the player confirmed.

Native clients can use `Session::open_parallel` and the same `feed`,
`acknowledge` and `tick` calls. In an event loop, use `can_tick()?` to
start work and check for ready steps, then call `tick()?` for each
available step. A direct `tick()?` can block. Keep serving microphone
and player commands while waiting for generation.

### Multimodal decoding

The 256-channel Thinker decoder scores keys with eight SIMD groups
per head and accumulates values in the original key order. Visual
prefill and single-token decode append rows in place when the cache
has room and is exclusively owned. A cloned snapshot forces a copy
on the first append. Logical length excludes unused capacity. The
remaining space is bounded to 512 rows per allocation. Prefill of
visual rows skips the unused final normalization and host readback.
The snapshot includes both physical row count and rotary position
so that stopping or replacing a pending visual restores both.

## Playback without VAD

The default evaluates every 160 ms input frame. To measure the same
full model at a slower decision cadence during confirmed playback, use
`--playback-stride N` (1–6) or Rust's `Session::with_playback_stride(N)?`.
The CLI rejects combining this option with `--playback-vad`. In Rust,
selecting either policy replaces the other.

```sh
target/release/mmh3-edgein --wav target/bench-input.wav --max-new 32 \
  --duplex-bench --prebuffer-blocks 5 --playback-stride 1
target/release/mmh3-edgein --stdio --prebuffer-blocks 5 --playback-stride 5
```

Input remains 16 kHz, one frame per 160 ms. The runtime evaluates the
first playback frame and then every Nth frame using the full 3.84 s
window. All samples enter both the rolling window and pending turn audio.
The `consumed` event carries `"state_deferred":true` between scans.
Intermediate decisions are never computed. A playback pause or detected
speech resumes per-frame evaluation. Explicit interrupts still take
priority at command boundaries.

With N = 5, consecutive scans are 800 ms apart. An interruption can
wait four extra frames (640 ms) for evaluation, plus processing time.
Brief speech may be missed entirely. Prefer N = 1 when interruption
latency matters. Increased prebuffering delays startup and cannot make
the classifier faster.

## Optional speech detection during playback

```sh
target/release/mmh3-edgein --wav target/question.wav --max-new 32 \
  --duplex-bench --playback-vad --output target/edgein-vad.wav
target/release/mmh3-edgein --stdio --playback-vad
```

The default uses EdgeIn on every frame. With `--playback-vad` or Rust's
`Session::with_playback_vad()`, the earshot crate also monitors every 16 ms
slice on the CPU. During an active reply with playback confirmed, quiet
frames can bypass the acoustic encoder, eight Thinker layers and StateHead.
The microphone window, pending audio and playback clock still advance.
The corresponding `consumed` event includes `"vad_skipped":true`.

A score of 0.35 or higher on any slice enables the full classifier for the
current frame and at least the next two frames (320 ms). Full processing
continues while EdgeIn tracks active speech. EdgeIn makes every turn
decision, including `yield`. This option can miss or delay soft speech.
Echo or background voices can keep the expensive path active. Use it with
echo-controlled input and compare against the default on the target device.

## Streaming protocol

Run `target/release/mmh3-edgein --stdio`. Use one UTF-8 JSON object per
line. Keep stdin open and drain stdout while the model runs. EOF ends the
session. The parser bounds each line to 32 KiB and queues up to 32 commands.
Use `EDGEIN_TRACE=1` to log acoustic probabilities on stderr.
Between generation steps the runtime handles queued commands in FIFO order,
up to 32 commands or the first microphone frame, typed prompt or file command. This lets a waiting
interrupt follow an ACK without an intervening model step.

### Multimodal commands

The same session accepts typed turns and microphone turns. These are
examples of individual inputs. Wait for the corresponding event before
proceeding. File paths are local to the process. Only give trusted clients
access to the file commands.

```jsonl
{"type":"image","path":"photo.png"}
{"type":"text","text":"What is in the image?"}
{"type":"video","path":"clip.mp4"}
{"type":"frames","frames":[{"seconds":0,"path":"a.jpg"},{"seconds":0.5,"path":"b.jpg"}]}
{"type":"camera","seconds":1.0,"data":"<base64 JPEG or PNG>"}
{"type":"clear_visual"}
```

- Send `image`, `video` or `frames` between turns. Wait for
  `visual_ready` with the frame count before starting the question.
  Preparation is synchronous. For `frames`, supply 1–8 equally sized
  images with strictly increasing nonnegative presentation times in seconds.
- Alternatively, send sampled `camera` images even during playback.
  The reader accepts up to 307,200 pixels per image within the 32 KiB
  JSON line limit. A compact 320 × 180 JPEG is a useful starting point.
  Wait for `camera_buffered` with the timestamp and retained frame count.
  Keep dimensions fixed and timestamps increasing within each batch.
  Only the latest eight samples are retained. Camera frames use CPU
  decoding during playback. With `--parallel-listen`, the session can
  load the visual tower and encode complete temporal pairs on the idle
  generation queue between replies. It allows one background job at a
  time. The worker checks microphone priority at each layer boundary
  before submitting more work. Playback gets the generation queue to itself.
  At a typed turn or accepted speech endpoint, the session collects any
  outstanding job, encodes missing pairs and prefills the Thinker. Serial
  mode does all the work at that boundary. Either mode can add latency.
  The client supplies the frames and controls capture.
- Each new file attachment replaces the previous pending visual input.
  A new camera sample starts or extends a camera batch and supersedes
  pending files. `clear_visual` discards pending visuals. Successful
  answers consume the pending visual once and retain it in history.
  The speech decision head evaluates the normal acoustic candidate before
  the visual snapshot is selected for the answer.
- Send `text` when idle, or stream microphone `input` as below. For a
  typed interruption, send `interrupt`, complete any stop confirmation
  and wait for `stop` before the new prompt. Both modes require playback
  acknowledgements. A rejected prompt returns `error` and preserves pending
  media.

Rust clients can use `Session::prompt`, `attach_image`, `attach_video`,
`push_camera_frame` and `clear_visual` directly. Native camera frames
accept RGB images up to 1,920 × 1,080 pixels in area. File helpers are
in [media.rs](../crates/mmh3-edgein/src/media.rs).

### Startup buffering

```sh
target/release/mmh3-edgein --stdio --playback-vad --prebuffer-blocks 3
```

Streaming defaults to one block for immediate delivery. Set
`--prebuffer-blocks N` or call `Session::with_prebuffer_blocks(N)?` to
hold 1–6 blocks at the beginning of each reply. Three blocks represent
240 ms of audio. The actual wait depends on how fast those blocks are
generated. The runtime releases them together in order, then streams
each subsequent block immediately. Short replies flush at speech EOS.
Keep reading the complete burst and continue sending microphone input
with `playing:false` until sound actually starts. An interruption before
release discards all staged audio with zero played samples. After release
only actual playback advances the ACK. If the player already buffers at
startup, keep the default to avoid additional latency.

### Message sequence

1. Wait for `ready`. Send one mono 16 kHz signed little-endian PCM16 frame
   per `input`, exactly 2,560 samples (160 ms or 5,120 bytes) before base64.
   Set `playing` from actual playback. Wait for `consumed` before sending the
   next frame. Continue feeding silence and speech during playback.
2. Watch for `speech_started`, `speech_stopped` and `decision`. A reply emits
   `start`, cumulative `text` and `audio`. Decode the base64 `pcm` as mono
   PCM16 little-endian at the event's `rate` (24 kHz). The sample interval
   `[sample_start, sample_end)` is relative to the current `turn`.
3. Send `ack` with the cumulative sample count actually played. Keep it
   monotonic and within the emitted range. The model pauses after six
   unacknowledged blocks. A normal reply emits `end` once playback finishes.
4. A semantic `yield` or an explicit `interrupt` can trigger `stop_requested`.
   Stop playback, discard queued audio for that turn and send `confirm_stop`
   with the final played count. The runtime restores the reply snapshot,
   replays only tokens completed by that offset and emits `stop`. When no
   audio is outstanding the runtime can emit `stop` directly.

Example client messages with a placeholder for the full input frame

```jsonl
{"type":"input","playing":true,"pcm":"<base64 PCM16>"}
{"type":"ack","turn":1,"sample_end":3840}
{"type":"interrupt"}
{"type":"confirm_stop","turn":1,"sample_end":3840}
```

## Verification

```sh
cargo test --locked --release -p mmh3-edgein -- --include-ignored --test-threads=1
cargo test --locked --release -p mmh3-metal --test voice -- --test-threads=1
cargo test --locked --release -p mmh3-ace --test edgein_block_golden --test probe_simd \
  -- --include-ignored --test-threads=1
```

The `tower_matches_separate_fp32_projections` test compares each of the
24 tower layers with separate FP32 projections on the same 48 input
rows. It checks every FP32 bit pattern and times both paths in alternating
order after warmup. Run it with `--ignored --nocapture` on an idle GPU.

The opt-in [duplex tests](../crates/mmh3-edgein/tests/duplex.rs) use the
macOS Samantha voice to create input fixtures. Startup tests interrupt the
Rust session after its first codec step, before release of the startup
buffer. They check that an early ACK is rejected and the stop commits no
audio or text, including when a parallel job is outstanding. Four
protocol tests send a second question about Japan
while the first answer about France is playing. They check recovery
from malformed input, a learned `yield` without sending
`interrupt`, the confirmed stop offset, contiguous audio and a second reply
naming Tokyo. The VAD case uses four-block startup buffering, inserts
six quiet frames (960 ms) before the interruption and requires at least
one bypassed classification. The stride case injects speech immediately
after the first scan with VAD off.

The clock test exercises the actual JSON Lines process. Set
`EDGEIN_CLOCK_VIDEO` to a local H.264 MP4 to stage visual context before
the spoken question. For an A/B check, `EDGEIN_CLOCK_BINARY` selects a
previously built local executable. Set `EDGEIN_CLOCK_LONG=1` to ask for
a bedtime story with a 96-token limit instead of the 40-token capital
question. The final playback acknowledgement and
a microphone frame can fall on the same deadline. The test waits for
both `end` and the last due `consumed` before checking coverage. From the first
audio burst it acknowledges a block only after its 80 ms deadline and
supplies new background frames on 160 ms deadlines, waiting for
`consumed` before sending the next one. The test reports total audio
gap duration, gap count, longest gap, frames due by the end of playback, completed frames, maximum
submission delay, the 95th percentile from submission to `consumed`,
and completions past the next 160 ms deadline. Timing varies by machine,
so assertions cover protocol correctness, consecutive frame numbers and
classification of all frames due. The parallel test always uses stride 1
and defaults to three startup blocks. The serial test defaults to five.
Set `EDGEIN_CLOCK_PREBUFFER` to override the block count and
`EDGEIN_CLOCK_STRIDE=1` for a serial comparison at the same cadence.
`first_delivery` measures the interval from the reply's `start` event to
the first released audio block, including the wait for startup audio.

```sh
EDGEIN_CLOCK_STRIDE=1 cargo test --locked --release -p mmh3-edgein \
  --test duplex playback_wall_clock -- --ignored --nocapture --test-threads=1
```

## Scope and limits

The player supplies microphone capture, speaker output and echo control.
Tests simulate playback acknowledgements. Live hardware underruns remain
untested. The runtime retains the latest 96 uncommitted
input frames (15.36 s) and supports 16,384 tokens per session. It has no
history compaction, built-in camera capture, backchannel clips or separate normalization
for numbers and pictographs. Speech code sampling uses mmh3's seeded RNG.

### M1 replay measurement

Release builds on a 16 GB M1 used the same 16 kHz PCM16 conversion of a
Samantha AIFF recording of “What is the capital of France?” with a limit
of 32 text tokens. Each run produced a 7.04 s answer naming Paris
(88 blocks, 168,960 samples). The two optimized CLI runs produced identical
WAV files. Direct WAV synthesis with `say` can change the endpoint frame.
To reproduce the benchmark conversion with FFmpeg installed, run

```sh
say -v Samantha -o target/question.aiff 'What is the capital of France?'
ffmpeg -i target/question.aiff -ar 16000 -ac 1 -c:a pcm_s16le target/bench-input.wav
shasum -a 256 target/bench-input.wav
```

The input used here had 29,571 samples and SHA-256
`a537f2f85bc12f73e1d500e18191c684e3486b8c8a8609b64b73c30645fc7cc5`.

#### Initial optimization runs

| Replay | First block | Total | Mean per 80 ms after first | RTF |
|---|---:|---:|---:|---:|
| Original Rust voice path, instrumented | 10.43 s | 25.24 s | 170.3 ms | 2.13 |
| Optimized, instrumented | 3.44 s | 9.09 s | 64.8 ms | 0.81 |
| Optimized CLI, output only during reply | 3.62 s | 10.44 s | 78.4 ms | 0.98 |
| Optimized CLI, 44 input frames during reply | 3.67 s | 17.79 s | 162.3 ms | 2.03 |

The instrumented runs timed individual calls and estimated block time from
first audio through file save. The CLI measures through reply finalization
before file I/O. The first block column includes processing the input WAV
as fast as possible. It cannot measure latency from the user's last word.

| Warm stage, instrumented | Original | Optimized |
|---|---:|---:|
| Acoustic encoder per 160 ms | 84.3 ms | 70.2 ms |
| Eight Thinker layers per 160 ms | 511.8 ms | 77.2 ms |
| StateHead per 160 ms | 4.8 ms | 3.6 ms |
| Talker per step | 110.2 ms | 20.8 ms |
| Codec per 80 ms | 34.4 ms | 20.9 ms |

Each stage excludes its first invocation. The changes include tiled Q8_0
matrix products, 48-row acoustic projections, convolution reuse, native
BF16 Talker weights and short-sequence projections. The two CLI repetitions
averaged 169.0 and 169.9 ms per pre-reply listening frame, compared with
roughly 151 ms across the three instrumented listening stages. These are
individual runs with variable system load. Continuous full-rate listening
and generation share the GPU and currently exceed the real-time budget.

#### Playback VAD and codec measurements

The next revision keeps the codec transformer's attention and feed-forward
matrices in checkpoint BF16 format, saving about 58 MiB of resident weights.
It also specializes the Metal Gated DeltaNet scan for the 128-wide heads
already required by the Rust shape check. On synthetic 52-row input, the
median scan time per layer fell from 3.65–3.73 ms to 0.88–0.94 ms across
two runs. The scan preserves the original reduction order.

The paired CLI runs below used the same 44 background frames and immediate
playback acknowledgements. The VAD processed all 440 slices on the CPU and
bypassed all 44 full acoustic evaluations during this quiet reply. The
output WAV matched the earlier optimized file byte for byte.

| Listening during reply | Listening total | Mean per output block | RTF | Estimated start buffer |
|---|---:|---:|---:|---:|
| Full classifier | 7,582 ms | 177.7 ms | 2.22 | 8,199 ms |
| Playback VAD | 1.83 ms | 79.3 ms | 0.99 | 267 ms |
| Playback VAD, repeat | 2.12 ms | 74.2 ms | 0.93 | 168 ms |

The repeat used the same binary and input after the regression suite.
Both VAD runs kept up on average but had late blocks. These short runs
measure quiet playback. A user speaking over the reply
reactivates the full model. The interruption tests exercise that transition
with speech and simulated acknowledgements. They do not measure physical
microphone-to-speaker latency.

#### Acoustic projection and reply prefill

The 48-row encoder projections now share FP32 activation and weight tiles
across eight SIMD groups. The 52-row Thinker classification pass decodes
each Q8_0 weight block once per window. Both use the same Metal matrix
product and FP32 accumulation. Single-token generation uses the existing
SIMD reduction.

For a turn decision, the Thinker now processes the audio and reply prompt
as one causal sequence. It reads the first and last audio rows and the
last prompt row from the same three layers as before. Blocks contain up to
64 rows. When a full block would leave fewer than 16 rows, the runtime
moves 16 rows to the final block to keep the tiled kernel active.

The following checkpoint test compares the two schedules from the same
conversation snapshot. It substitutes token embeddings for audio rows to
isolate prefill. It checks the position, decision features and final hidden
state with an absolute tolerance of 0.001. The timings below are individual
observations with the split schedule first.

```sh
cargo test --locked --release -p mmh3-edgein --lib joint_prefill_matches_split_decision_taps \
  -- --ignored --nocapture --test-threads=1
cargo test --locked --release -p mmh3-ace --test probe_simd -- --test-threads=1
```

| Audio rows | Separate prompt | Joint prefill |
|---:|---:|---:|
| 26 | 218 ms | 184 ms |
| 48 | 298 ms | 282 ms |
| 66 | 561 ms | 297 ms |

The same M1 replayed the 7.04 s answer in four consecutive release runs
after compilation and the test suite finished. The previous binary includes
the codec and playback VAD changes. Both VAD runs bypassed all 44 GPU
classifications during the reply. All four WAV files matched the reference
byte for byte.

| Run order | Mean pre-reply frame | First block | Listening during reply | RTF | Estimated start buffer |
|---|---:|---:|---:|---:|---:|
| Previous, full | 157.5 ms | 3.29 s | 6.79 s | 1.87 | 5,793 ms |
| Current, full | 122.9 ms | 2.83 s | 5.77 s | 1.69 | 4,501 ms |
| Current, playback VAD | 141.5 ms | 3.25 s | 2.10 ms | 0.83 | 187 ms |
| Previous, playback VAD | 142.2 ms | 3.25 s | 2.11 ms | 0.84 | 154 ms |

Full listening still trails playback. The VAD difference is small relative
to run-to-run variation. In an earlier pass the current binary measured
1.78 with full listening and 1.15 with VAD while a build overlapped the
VAD run. These measurements do not establish glitch-free playback.

#### Talker cache, streaming codec and playback scheduling

The same M1 replayed the 88-block answer with playback VAD in the order
below. Temporary instrumentation timed Talker steps (including EOS) and
codec calls separately. Each mean excludes the first call to that stage.
The previous binary already included joint prefill and BF16 projections.

| Run | Talker per step | Codec per block | Mean per output block | RTF |
|---|---:|---:|---:|---:|
| Updated | 19.17 ms | 18.46 ms | 60.84 ms | 0.76 |
| Previous | 20.50 ms | 19.85 ms | 63.13 ms | 0.79 |
| Updated, repeat | 19.04 ms | 18.68 ms | 60.33 ms | 0.75 |

Replaying each updated trace with the six-block limit gave these
estimates. Startup delay is relative to the first available audio block.

| Startup blocks | Extra delay, run 1 / repeat | Total gaps, run 1 / repeat |
|---|---:|---:|
| 1 | 0 / 0 ms | 124 / 109 ms |
| 2 | 104 / 105 ms | 20 / 4 ms |
| 3 | 209 / 210 ms | 0 / 0 ms |
| 4 | 321 / 325 ms | 0 / 0 ms |

Three blocks gave the shortest gap-free start on these two traces.
An uninstrumented CLI run with four blocks measured 65.10 ms per block
(RTF 0.81), 340 ms startup delay and 0 ms simulated gaps, down from
135 ms with immediate playback. These are short quiet runs. Under heavier
load an earlier intermediate build measured an RTF of 1.15 with VAD.
Startup buffering cannot compensate for sustained slow generation.

With VAD disabled the CLI spent 5.52 s on the 44 background frames.
Mean production time was 124.05 ms per 80 ms block (RTF 1.55). A
three-block start added 333 ms and still left 3.29 s of simulated gaps.
Every final WAV matched the reference byte for byte, including the run
with full listening. No hardware playback or echo cancellation was tested.

#### Resident acoustic windows and playback stride

The next pass kept acoustic activations on Metal and packed the tower
projections into FP32 tiles. On the same M1 the initial instrumented
baseline spent 69.9 ms encoding a playback window, 64.6 ms classifying
it and 4.0 ms running StateHead. The resident path submits all three
stages before reading the scores, so CPU timers around individual
submissions no longer measure the GPU work for each stage. Compare the
combined playback time instead.

The following intermediate CLI runs used the same input and 44 varying
background frames with VAD disabled. They preceded the split SwiGLU
kernel, which removes the temporary concatenation of gate and up matrices.

| Playback policy | State evaluations | Playback listening | RTF | Startup blocks | Estimated gaps |
|---|---:|---:|---:|---:|---:|
| Previous, every frame | 44 | 6,067 ms | 1.79 | 4 | 4,765 ms |
| Resident, every frame | 44 | 5,766 ms | 1.71 | 4 | 4,200 ms |
| Resident, every 4 frames | 11 | 1,417 ms | 1.01 | 4 | 145 ms |
| Resident, every 5 frames | 9 | 1,140 ms | 0.94 | 5 | 0 ms |

All four WAV files matched the reference. These short runs used
immediate ACKs with simulated queue limits. The five-frame schedule
added 557 ms before startup. In the separate interruption test, an
utterance starting just after a scan triggered a learned yield on the
next scheduled scan, followed by a correct reply naming Tokyo.

The final release comparison used five startup blocks throughout, with
the updated full-rate run first. The previous binary was saved before
the acoustic changes. All three files matched the 168,960-sample WAV.

| Run | State evaluations | Listening time | Mean output block | RTF | Estimated gaps |
|---|---:|---:|---:|---:|---:|
| Updated, every frame | 44 | 5,518 ms | 133.47 ms | 1.67 | 3,680 ms |
| Previous, every frame | 44 | 6,229 ms | 145.59 ms | 1.82 | 4,705 ms |
| Updated, every 5 frames | 9 | 1,253 ms | 84.34 ms | 1.05 | 117 ms |

Full-rate listening averaged 125.4 ms per microphone frame, down from
141.6 ms in this comparison. The remaining work took about 70 ms per
80 ms output block. At that generation speed only about 20 ms per
160 ms microphone frame remain for listening. Variability between runs
is substantial. Neither schedule establishes sustained real-time duplex.

The separate wall-clock test used direct Samantha WAV synthesis and
produced 174,720 samples (7.28 s) each time. With five blocks buffered,
two stride-5 runs showed 198 and 407 ms of total gaps. A stride-6 run
showed 52 ms, with scans up to 960 ms apart. These gaps include JSON
Lines transport and waiting for simulated speaker ACKs. The test begins
background input at the first audio burst and excludes physical devices.

#### Full-rate parallel replay

The same 16 GB M1 ran the parallel and serial paths consecutively in
one release build. Both used the 29,571-sample benchmark input above,
immediate ACKs, five simulated startup blocks, stride 1 and no VAD.
Each completed 44 of 44 playback classifications with zero bypasses or
deferrals. Both WAVs matched the earlier 168,960-sample reference byte
for byte. Peak memory is the process footprint from macOS
`/usr/bin/time -l`, including initialization.

| Mode | First block | Mean per 80 ms | RTF | Estimated gaps | Peak memory |
|---|---:|---:|---:|---:|---:|
| Serial | 3.23 s | 130.58 ms | 1.63 | 3.29 s | 5.85 GB |
| Parallel | 3.49 s | 99.43 ms | 1.24 | 0.92 s | 6.12 GB |

Over 44 changing windows, cumulative input processing increased from
5.36 to 6.62 s, with 6.43 s overlapping generation on the host. Both
queues compete for the same GPU. Mean output time fell by 24% in
this comparison. It still exceeded the 80 ms budget by 19.4 ms.
The measured first block includes the question and precedes simulated
prebuffering. Short runs vary with load.

In the separate JSON Lines clock tests, the player acknowledged each
80 ms block at its playback deadline. Both modes delivered 174,720
samples (7.28 s) with a five-block startup buffer. Noise continued
during gaps, so longer runs accumulated more microphone deadlines.
Both completed every frame due by the end of playback, with VAD off,
stride 1 and no deferred evaluations.

| Mode | Completed / due | Late | Input P95 | Max submission delay | Total audio gaps |
|---|---:|---:|---:|---:|---:|
| Serial | 100 / 100 | 70 | 185.4 ms | 94.5 ms | 8.80 s |
| Parallel | 65 / 65 | 3 | 149.0 ms | 7.9 ms | 3.18 s |

The two-queue test also compared two separate 48-row acoustic windows
with the serial path. All 2048 values in each row matched exactly.
During the parallel interruption test the model yielded after 3,840
samples had played, discarded the rest of the first reply and answered
the follow-up question about Japan. Continuous real-time playback
remains unachieved on this M1.

#### Lossless weights and matrix kernels on M1

The microphone tower can store a matrix in 16 bits per value when all
its FP32 elements meet two conditions. Each value must lie within
−4 to +3 FP32 ULPs of a BF16 bit pattern, and the biased exponent of
that pattern must be in 96–127. Loading checks the whole matrix and
falls back to 32 bits on any exception. Metal restores each original
FP32 bit pattern before multiplication. On the 2.0.1 checkpoint, the
24 layers' projection buffers fell from 1,152 to 820 MiB. This is a
332 MiB reduction in weight storage. Process peaks include other
buffers, memory mappings and initialization.

Each tower layer projects Q, K and V together. Attention reads the
packed rows directly, including in StateHead. Tower projections apply
bias and, where needed, GELU or a residual addition in the same dispatch.
The Thinker uses a 56-row tile for 48–56 input rows, including the
52-row acoustic window. The previous tile computed 64 rows. Input
length, Q8_0 weights, FP32 accumulation and classification cadence
are unchanged.

The comparison used the saved previous release, the new release twice,
then the previous release again. Each invocation used the same input
and the parallel WAV command above, with immediate ACKs, five simulated
prebuffer blocks, VAD off and stride 1. All four answers matched the
reference WAV byte for byte. All four evaluated 44 of 44 playback frames.

| Parallel build | RTF per run | Mean per 80 ms | Mean cumulative listening | Mean estimated gaps |
|---|---:|---:|---:|---:|
| Previous | 1.268, 1.189 | 98.28 ms | 6.53 s | 941 ms |
| Updated | 1.185, 1.179 | 94.53 ms | 6.09 s | 652 ms |

Mean output time improved by 3.8% in these short runs. Variation in
the previous build exceeded the difference between the means. An
80 ms output block still took 14.5 ms longer than its playback budget.

The separate tower test used real checkpoint weights with deterministic
48-row activations. Each layer matched the separate FP32 implementation
bit for bit. Summing the mean times for all 24 layers gave 51.62 ms
for the separate operations and 45.39 ms for the updated kernels.
This excludes the convolution front end, alignment, Thinker, StateHead
and speech generation.

The updated JSON Lines process also ran twice with the independent
playback clock. Both runs played 174,720 samples (7.28 s) with five
startup blocks and evaluated every due frame. The first run completed
65/65 frames with 10 late, 167.1 ms input P95 and 3.18 s of audio gaps.
The repeat completed 63/63 with 3 late, 150.8 ms input P95 and 2.93 s
of gaps. Both include new input during gaps. Continuous playback and
the 160 ms input deadline remain unmet.

#### Single-token Thinker decode and Codec convolution on M1

For a single input row, an Apple Silicon SIMD group reuses each 32-value
activation block across four Q8_0 output rows. The fast path requires at
least 1,024 columns and a multiple of 32 output rows. Intermediate layer
activations stay on the GPU until the final norm is ready. The voice
decoder still scores all 248,320 tokens. Metal selects one candidate per
256 scores, and Rust selects the winner from 7,760 bytes of candidates.
The previous host read was 993,280 bytes. Ties keep the last index under
`f32::total_cmp`, as in the full-logits reference.

The Codec packs short convolution matrices once at load when all weights
are exactly representable as BF16. Four-row projections share weights
across samples and preserve the M1 dense kernel's FP32 reduction order.
The 32-row stage and the first two transposed convolutions use tiled
products. Other shapes and higher-precision weights keep the dense path.
Residual units combine bias with the following Snake activation or skip
addition, saving two dispatches per unit.

Isolated kernel timings below are medians of five warmed batches with
synthetic inputs and preloaded weights. The Q8_0 test used uniform weight
bytes. Convolution tests used deterministic BF16 values. These timings
exclude packing, CPU readback and the competing listening queue.

| Projection (rows × outputs × inputs) | Previous | Updated |
|---|---:|---:|
| Q8_0 vocabulary, 1 × 248320 × 2048 | 11.758 ms | 8.980 ms |
| Codec, 4 × 1536 × 7168 | 1.988 ms | 0.668 ms |
| Codec, 4 × 12288 × 1536 | 1.807 ms | 0.742 ms |
| Codec, 32 × 768 × 5376 | 0.658 ms | 0.399 ms |

The parallel WAV benchmark ran the updated release, the previous release
twice, then the updated release again. All four runs used stride 1, VAD
off, immediate ACKs and five simulated startup blocks. Each evaluated
44/44 playback frames with no skipped or deferred decisions. All four
WAVs matched the 168,960-sample reference byte for byte.

| Parallel build | RTF per run | Mean per 80 ms | Mean cumulative listening | Mean estimated gaps |
|---|---:|---:|---:|---:|
| Previous | 1.175, 1.201 | 95.02 ms | 6.17 s | 711 ms |
| Updated | 1.124, 1.110 | 89.33 ms | 5.96 s | 308 ms |

Mean output time fell by 6.0% across these short runs. Each block still
exceeded its playback budget by 9.33 ms on average.

The independent JSON Lines playback clock continued to send microphone
frames during gaps. All runs played the same 174,720 samples (7.28 s)
with five startup blocks, VAD off, stride 1 and zero deferred decisions.
Longer stalls increase the number of microphone frames due.

| Updated build | Completed / due | Late | Input P95 | Max submission delay | Total audio gaps |
|---|---:|---:|---:|---:|---:|
| Parallel, first | 60 / 60 | 5 | 158.1 ms | 35.6 ms | 2.39 s |
| Parallel, repeat | 57 / 57 | 2 | 153.6 ms | 10.0 ms | 1.96 s |
| Serial | 92 / 92 | 51 | 188.3 ms | 205.2 ms | 7.51 s |

Both parallel runs completed all due classifications. Some missed their
160 ms deadline, and playback still had gaps. The clock simulates the
player and microphone and does not measure hardware echo cancellation.

#### Shared Thinker weights and fixed acoustic prompt on M1

The 18 Gated DeltaNet layers each project a 2,048-element row to two
16-element vectors. A Metal SIMD group now evaluates both projections
in one dispatch. Each lane performs ordered FP32 fused multiply-adds.
The 4–15 row and out-of-range cases retain the dense implementation.
The gate test compares both outputs with MPS for every length from
1 through 64. The single-token path avoids 36 small MPS products.
The `compare_prefill_modes` diagnostic reported about 57.8 ms per
steady forward step in the preceding build and 33.4 ms in this build.
Each mean covers 24 steps over four prompts and two prefill modes.
These separate test runs exclude vocabulary projection, sampling and
concurrent listening.

The loader quantizes the common eight layers once. Their 50
Q8_0 matrices occupy 463.25 MiB of shared backing pages instead of two
copies. Both queues still read the weights when executing the model.
The listener submits the encoder tail and then pairs of Thinker layers
without waiting for a full queue drain. The command buffer limit stays
at two in flight. Speech generation still reserves at most two blocks
within the six-block playback limit.

The four fixed prompt positions are causal. During initialization the
listener pads the prompt to the matrix kernel's minimum batch of 16
and saves history for only the four real positions. Each microphone
window starts from that same history. All 48 audio rows go through all
eight layers and the final norm using a 48-row Q8_0 tile. An A/B/A
test checks each output bit against the 52-row combined calculation.
The bidirectional audio tower still runs on the complete changed window.
Its lossless encoding now chooses a contiguous range of 32 biased
exponents per matrix. Matrices outside that range or the allowed
residual range keep FP32 storage.
On the 2.0.1 checkpoint the 24 layers' projection buffers went from
820 to 784 MiB. Every output element matched the unpacked FP32
reference bit for bit in the layer test.

Four parallel WAV replays ran in updated, previous, previous, updated
order on the 16 GB M1. They used the same 29,571-sample question,
stride 1, VAD off, immediate ACKs and five simulated startup blocks.
Each ran all 44 playback classifications with no deferrals. Every WAV
matched the previous 168,960-sample reference byte for byte.

| Build | RTF per run | Mean per 80 ms | Mean cumulative listening | Mean estimated gaps | Mean peak footprint |
|---|---:|---:|---:|---:|---:|
| Previous | 1.155, 1.140 | 91.78 ms | 6.12 s | 474 ms | 5.58 GB |
| Updated | 0.992, 1.021 | 80.51 ms | 5.76 s | 30 ms | 4.98 GB |

Mean block time decreased by 12.3%. The updated runs straddled the
80 ms deadline. Mean RTF was 1.006 and the individual simulated gaps
were 0 and 60 ms. Process footprints include model initialization and
use the peak reported by macOS `/usr/bin/time -l`.

In the subsequent serial regression run, the old single-queue window
path reported nonfinite classifier scores in five integration tests.
Tracing one replay found nonfinite values before the audio tower's
attention layers. The low-level cause was not isolated. Both modes now use the
dedicated fixed-prompt stack, with the same queue as generation in
serial mode. All eight duplex tests passed on rerun. The final parallel
WAV check took 79.15 ms per block (RTF 0.989) and matched the reference
with all 44 frames evaluated. Serial replay also matched with 44/44
frames and took 95.84 ms per block (RTF 1.198).

The final JSON Lines checks used independent 80 ms playback and 160 ms
microphone deadlines, five startup blocks, VAD off and stride 1.
The player acknowledged 174,720 samples (7.28 s) on each run. No
classification was skipped or deferred. Input continued during stalls.

| Mode | Completed / due | Late | Input P95 | Max submission delay | Total audio gaps |
|---|---:|---:|---:|---:|---:|
| Parallel, first | 49 / 49 | 6 | 165.0 ms | 54.1 ms | 673 ms |
| Parallel, repeat | 47 / 47 | 1 | 146.8 ms | 5.0 ms | 365 ms |
| Serial | 62 / 62 | 0 | 139.2 ms | 5.2 ms | 2,793 ms |

The parallel process can reach real-time throughput on short WAV
replays. It has yet to sustain gap-free playback with an independent
clock. No physical microphone, loudspeaker or echo canceller was tested.

#### M1 convolution failure and queue scheduling

The earlier serial failure reproduced with the combined 52-row listener.
A temporary diagnostic retained the operands and results until the command
buffer completed and inspected them in dispatch order. Two runs first saw
nonfinite values in the first mel convolution, a 6,144 × 480 × 9 MPS
product. In the run that also checked both operands they were finite and
497,280 output values were NaN. After replacing that operation, the same
symptom appeared in a 3,072 × 480 × 4,320 mel projection, then a
1,920 × 96 × 96 Codec projection. In the latter case 92,160 of 184,320
outputs were NaN. These observations locate the first bad values at
the matrix results. They do not identify a specific driver defect.

Ten isolated nine-input products with a previously NaN-filled destination
matched an ordered FP32 reference. Separate trials disabling buffer pooling,
disabling MPS product caching or submitting before the MPS product still
failed in the old serial workload. The first mel kernel now evaluates the
nine terms directly. The first two activations scatter into the next
stride-two patches with bias, GELU and padding in one pass. The larger
mel and waveform convolutions use the native FP32 64 × 64 matrix kernel
with a 32-channel tail. An isolated replay of the earlier serial listener
with these kernels completed 44/44 playback frames and reproduced the
168,960-sample reference WAV byte for byte. The application retains
the independent fixed-prompt stack in both modes.

The 256-wide attention kernel uses eight K/V rows per tile. This halves
its threadgroup storage to 16 KiB so shader validation fits on M1.
The validation-only memory limit was separate from the NaN diagnosis.
In this earlier build the audio tower submitted every three layers and
the acoustic Thinker every two. Explicit submissions leave at most one outstanding
batch on return. Automatic batching still uses the two-batch limit.

The independent clock replay used five startup blocks, stride 1 and VAD
off. All runs acknowledged 174,720 samples at 24 kHz. The microphone kept
sending new PCM through stalls. No input was skipped or deferred.

| M1 build | Completed / due | Late | Input P95 | Gap count | Longest gap | Total gaps |
|---|---:|---:|---:|---:|---:|---:|
| Parallel before this change | 47 / 47 | 0 | 143.8 ms | unmeasured | unmeasured | 333.0 ms |
| Parallel, first | 46 / 46 | 0 | 131.4 ms | 2 | 61.2 ms | 111.3 ms |
| Parallel, repeat | 46 / 46 | 0 | 134.4 ms | 3 | 98.1 ms | 198.2 ms |
| Serial | 57 / 57 | 1 | 142.2 ms | 29 | 204.0 ms | 1,976.7 ms |

Both parallel runs stalled before block 46. The mean gap time was 155 ms
across these short runs, about 54% below the single baseline replay.
These are simulated microphone and playback deadlines, not a sustained
hardware audio test. The immediate-ACK parallel WAV replay evaluated all
44 frames and exactly matched the reference. It averaged 81.45 ms per
80 ms block (RTF 1.018). A simulated five-block buffer covered that
replay, but the independent clock still measured gaps.

#### M1 multimodal playback with full listening

The test used the same two-second 256 × 256 H.264 clip (four red
frames, then four blue frames) and a spoken question about the capital
of France. The model saw four timestamped visual blocks with 256 merged
image rows in total. All runs used the same Q8_0 Thinker, parallel
queues, VAD off and stride 1. The camera worker only runs for live
samples. These file measurements include file preparation separately.

```sh
target/release/mmh3-edgein --parallel-listen --playback-stride 1 \
  --video clip.mp4 --wav target/bench-input.wav --max-new 32 \
  --duplex-bench --output target/edgein-video.wav
EDGEIN_CLOCK_PREBUFFER=5 EDGEIN_CLOCK_VIDEO="$PWD/clip.mp4" cargo test --locked --release \
  -p mmh3-edgein --test duplex parallel_playback_wall_clock \
  -- --ignored --nocapture
```

The immediate-ACK comparison used the 29,571-sample benchmark WAV.
All three runs evaluated 26/26 new playback inputs. Each produced the same
99,840-sample WAV, including its PCM and header.

| Build | Visual preparation | Time per 80 ms | RTF | Cumulative listening |
|---|---:|---:|---:|---:|
| Previous | 6.181 s | 83.73 ms | 1.047 | 3.335 s |
| Updated | 4.599 s | 81.57 ms | 1.020 | 3.261 s |
| Updated repeat | 3.661 s | 82.19 ms | 1.027 | 3.285 s |

Independent deadlines used a fresh Samantha fixture, five startup blocks,
80 ms playback ACKs and 160 ms microphone input. The startup buffer covers
400 ms. Each run played 103,680 samples. Input continues during gaps and
the last ACK can arrive before the last microphone classification.
The first three runs were interleaved across builds. A final repeat
followed the scheduling experiments. When an ACK or the turn delimiter
is slow the client may submit another input before receiving the end event.

| Build | Completed / due | Late frames | Input P95 | Playback gaps | Total gap time |
|---|---:|---:|---:|---:|---:|
| Updated | 27 / 27 | 0 | 138.3 ms | 2 | 42.5 ms |
| Previous | 30 / 29 | 3 | 162.4 ms | 6 | 370.2 ms |
| Updated | 28 / 28 | 0 | 129.7 ms | 6 | 292.0 ms |
| Updated repeat | 27 / 27 | 0 | 140.2 ms | 0 | 0.0 ms |

An experiment decoded up to two unrequested text tokens with audio
already queued. Even with five blocks outstanding at dispatch, one
run had 682 ms of gaps. The final scheduler only decodes requested
tokens. These short timings vary with load. They do not establish
sustained real-time playback or physical microphone latency.

#### M1 scheduling and reuse within a convolution chunk

The listening queue now submits after reconstructing missing convolution
rows, every two encoder layers and every acoustic Thinker layer. This
gives speech generation more opportunities to run while the listener
keeps at most one submitted batch outstanding after each explicit
submission. The short Q8_0 product reads eight signed bytes per load
with two-byte alignment. A two-token turn delimiter uses two valid rows
per SIMD product, avoiding duplicate work on the last token.

The three stride-two convolutions have a receptive field of 15 mel hops.
For each of the six centers in a changed chunk, the cache compares the
entire normalized receptive field. The first center only matches another
first center because it depends on padding at every stage. Equal-length
runs of misses share one GPU batch. Interior runs include eight hops of
left context whose output is discarded. Restoring the original order
before projection keeps the sinusoidal positions and matrix shapes
unchanged. Caching the extra FP32 rows costs up to 4.22 MiB for 24 chunks,
excluding transient allocations. A Metal test checks shifted chunks,
interior changes and both ends of the receptive field against full
convolutions bit for bit.

The short video and 29,571-sample question above were replayed on the same
16 GB M1 with VAD off, stride 1 and immediate ACKs. The default WAV
simulation used four startup blocks. The RTF includes listening during
generation and excludes visual preparation and time to first audio.
All four runs completed 26/26 playback classifications with zero skips
and deferrals. All produced byte-identical 99,840-sample WAV files.

| Build | Mean per 80 ms | RTF | Cumulative listening |
|---|---:|---:|---:|
| Previous | 86.41 ms | 1.080 | 3.439 s |
| Updated | 76.80 ms | 0.960 | 3.068 s |
| Previous repeat | 80.26 ms | 1.003 | 3.247 s |
| Updated repeat | 76.50 ms | 0.956 | 3.040 s |

The independent playback test uses a freshly synthesized question,
a five-block startup buffer, an 80 ms speaker clock and new microphone
samples every 160 ms. Longer stalls increase the number of frames due.

| Build and question | Completed / due | Late | Input P95 | Gaps | Total gap time |
|---|---:|---:|---:|---:|---:|
| Previous, capital | 32 / 32 | 1 | 159.2 ms | 18 | 928.2 ms |
| Updated, capital | 27 / 27 | 0 | 131.7 ms | 0 | 0 ms |
| Updated, capital repeat | 27 / 27 | 0 | 122.7 ms | 0 | 0 ms |
| Updated, story | 86 / 86 | 0 | 130.6 ms | 0 | 0 ms |
| Previous, story | 86 / 86 | 1 | 148.9 ms | 5 | 113.9 ms |

The story used the same visual clip and a 96-token limit. Both builds
played 330,240 samples over 13.76 seconds of audio. To run this case
with an independent clock use

```sh
EDGEIN_CLOCK_LONG=1 EDGEIN_CLOCK_PREBUFFER=5 EDGEIN_CLOCK_VIDEO="$PWD/clip.mp4" \
  cargo test --locked --release -p mmh3-edgein --test duplex \
  parallel_playback_wall_clock -- --ignored --nocapture
```

The story also ran with immediate ACKs on one fixed Samantha WAV.
All four outputs matched byte for byte, with 86/86 classifications
and zero skipped or deferred inputs in each run.

| Build in run order | Mean per 80 ms | RTF | Cumulative listening |
|---|---:|---:|---:|
| Updated | 74.91 ms | 0.936 | 10.101 s |
| Previous | 74.40 ms | 0.930 | 10.146 s |
| Previous repeat | 74.06 ms | 0.926 | 10.159 s |
| Updated repeat | 72.52 ms | 0.907 | 9.722 s |

The updated story mean was 0.921 versus 0.928 before. Variation between
runs exceeds this difference. No run met the 0.900 target of 72 ms per
block. The three updated clock runs had no gaps or late frames, with
400 ms of startup audio. These tests use simulated deadlines and a
prerecorded video. They do not establish sustained hardware duplex
performance with live camera, microphone and speaker traffic.

#### Lower startup buffering on M1

The following tests use the same two-second video, full microphone
model, VAD off and stride 1. The number of merged visual rows remains
256. All tests use the original six-block lead limit. Short and long
replies contain 99,840 and 330,240 PCM samples respectively in the WAV
replay. With immediate ACKs the player has no outstanding blocks, so the
four-block microphone priority rule only affects the clocked test.

The WAV benchmark measures generation after first output through turn
finalization. The 0.900 target allows 72 ms per 80 ms block. The rows
below include all repeats after enabling the rolling worker limit with
24-operation Metal batches. The first two passes preceded the adjustment
for four unplayed blocks. The slow long replay coincided with a period of
variable machine load. The replay alone cannot establish the cause.

| WAV replay | Short RTF | Long RTF | Short ms/block | Long ms/block |
|---|---:|---:|---:|---:|
| Initial | 0.890 | 0.845 | 71.23 | 67.60 |
| Repeat | 0.919 | 1.074 | 73.50 | 85.95 |
| Final A | 0.965 | 0.868 | 77.23 | 69.41 |
| Final B | 0.925 | 0.945 | 74.01 | 75.58 |

All eight WAVs matched their respective previous-build SHA-256 digests.
The short replays evaluated 26/26 frames each, the long replays 86/86.
No frame was skipped or deferred. The two final runs averaged 0.945
and 0.906 RTF for the short and long answers. The previous two-run
averages were 0.958 and 0.921. The ranges overlap.

In the clocked tests the client synthesized a new question each time.
The short response had 103,680 samples and the story had 330,240.
Delivery is measured from the reply start event and includes generation
of the initial audio. It excludes model loading and video preparation.
The late count uses the original microphone deadlines, including any
delay before the client actually submits the input.

| Run | Buffer | Delivery | Completed / due | Late | Input P95 | Gaps | Total gap time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous, short | 240 ms | unmeasured | 27 / 27 | 0 | 141.0 ms | 1 | 50.6 ms |
| Previous, story | 240 ms | unmeasured | 86 / 86 | 0 | 125.9 ms | 0 | 0 ms |
| Before priority change, short | 160 ms | unmeasured | 27 / 27 | 0 | 124.9 ms | 1 | 17.1 ms |
| Before priority change, short | 240 ms | unmeasured | 27 / 27 | 0 | 126.5 ms | 0 | 0 ms |
| Before priority change, story | 240 ms | 476 ms | 86 / 86 | 2 | 131.4 ms | 0 | 0 ms |
| Updated, short | 240 ms | 457 ms | 27 / 27 | 0 | 127.1 ms | 0 | 0 ms |
| Updated, story | 240 ms | 566 ms | 86 / 86 | 2 | 135.8 ms | 0 | 0 ms |
| Updated, short repeat | 240 ms | 481 ms | 27 / 27 | 0 | 129.0 ms | 0 | 0 ms |
| Updated, story repeat | 240 ms | 572 ms | 86 / 86 | 1 | 132.8 ms | 2 | 36.2 ms |
| Updated, story | 320 ms | 540 ms | 86 / 86 | 0 | 129.8 ms | 0 | 0 ms |
| Updated, short | 320 ms | 567 ms | 27 / 27 | 0 | 133.5 ms | 0 | 0 ms |
| Previous, short | 400 ms | 665 ms | 27 / 27 | 0 | 140.6 ms | 2 | 54.2 ms |

Four blocks covered both answers in these runs. The 240 ms story
repeat had a 22.5 ms worst gap and a 13.6 ms late frame. Shorter
startup buffering changes when audio is released and does not reduce
the compute cost of a frame. The run-to-run spread and these late
frames preclude a guarantee of sustained RTF below 0.9. Playback was
simulated over the JSON Lines protocol with prerecorded video. No
physical speaker, open microphone or continuous camera was measured.

```sh
EDGEIN_CLOCK_PREBUFFER=4 EDGEIN_CLOCK_VIDEO="$PWD/clip.mp4" \
  cargo test --locked --release -p mmh3-edgein --test duplex \
  parallel_playback_wall_clock -- --ignored --nocapture
```

Add `EDGEIN_CLOCK_LONG=1` for the story. Omit `EDGEIN_CLOCK_PREBUFFER`
for the three-block stress case.
