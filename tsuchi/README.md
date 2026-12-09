# tsuchi

Reads the physical imprints that a recording chain and its surroundings leave in audio, or
in the audio track of a video, and reports for each whether it is **present**, **absent**,
**incoherent** or **open**. Every absence lists the processing that would also produce it.
The report is for two readers. Someone checking a recording sees which imprints of a
microphone, a converter and a place it carries. Someone making audio or video sees which
recorded-world elements their material lacks, what a recording would carry instead, and why.

Adapted from the geocoding schema of geodcat-ap-plus-consumer
(`../../../physics/sighthound/geodcat-ap-plus-consumer/schema/geocode.yaml` and its
`gdc-geocode` crate). It reuses that schema's bands, basis
ladder, outcomes that state why a system has no value, chain parts and the synchronous-grid
emitter.

## 1 Definitions

| Term | Meaning |
|---|---|
| **Signature class** | An imprint a physical cause leaves on a recording (`sosa:ObservableProperty`). Classes form a hierarchy; a subclass inherits its parent's chain parts and the processing that mimics its absence. |
| **System** | A declared procedure that reads one class from the decoded samples. |
| **Finding** | One system's result on one class (`sosa:Observation`): an outcome, a reading, measures as bands, chain parts, depth. |
| **Chain part** | `microphone`, `converter`, `processing`, `room`, `mains_supply`. Findings that share a part are not independent witnesses of each other. |
| **Outcome** | `reading` (a measurement), `no_signal`, `precondition_unmet`, `below_resolution`. |
| **Reading** | `present` (there, and behaving as its cause does), `absent`, `incoherent` (there, but not behaving as its cause does), `open`. |
| **Element** | For each `absent` or `incoherent` finding: what a recording carries, its cause, and what was observed. |

All findings read the same microphone and converter, so none licenses another (geodcat
README §6). A report with every imprint present does not show the audio was recorded, and
one with imprints absent does not show it was generated.

## 2 Classes

```
imprint
├── chain_imprint
│   ├── noise_floor            [read]
│   └── bandwidth              [read]
└── environment_imprint
    ├── periodic_tonal
    │   ├── mains_hum          [read]
    │   └── blade_passing
    │       └── tonal_doppler
    ├── spatial_field          [read]
    ├── reverberation
    ├── propagated_impulse
    ├── known_recording_content
    └── enf_flicker            (image)
```

Classes without a system are declared and not run. To add one, write it in
`src/signatures.rs` as a subclass of the nearest class whose cause and chain it shares, and
add the same class in `schema/tsuchi.yaml`.

## 3 Systems

### 3.1 Mains hum — `hum:demodulated-harmonics`

Each harmonic `k f0`, with f0 ∈ {50, 60} Hz and k ≤ 4, is demodulated and block-averaged to
about 20 Hz. Hann-windowed 4 s frames (1 s hop) are searched on a 0.005 Hz grid within
±0.3·k Hz, and the peak is refined by a parabola. A frame is **read** when its peak stands
10 dB above the median and 6 dB above the strongest other component more than 0.5 Hz away.
That second test rejects a loop's line spectrum, which has lines at every multiple of its
repetition rate.

A harmonic forms a **track** when at least half of all frames are read, and when at least
60 % of time-adjacent read pairs differ by no more than 20 mHz.

| Test | Incoherent when |
|---|---|
| wander (track ≥ 30 s) | the frequency spans less than 1 mHz: a grid rarely holds that still |
| harmonic agreement (≥ 4 common frames) | two harmonics' tracks differ by more than 10 mHz RMS **and** the noisier regressed on the steadier has a slope below 0.5: one grid moves all harmonics together (slope ≈ 1 however noisy the weaker harmonic, −1 for opposite motion, 0 for unrelated); when the steadier track varies less than 5 mHz (standard deviation), agreement is untested |

The nominal frequency selects the areas whose grids run at it (`src/areas.rs`, stated).
`--claim-area` checks the claimed area: `consistent`, `contradicted` or `undecided`.

### 3.2 Noise floor — `floor:block-quantile`

Block levels over 20 ms; the floor is the 10th percentile.

- **Absent**: any interior run of exact digital silence of 5 ms or more (leading and trailing runs are ignored), or a floor below −120 dBFS.
- **Open**: the quietest blocks are above −50 dBFS, so the floor lies under the programme.
- **Present**: otherwise.

### 3.3 Bandwidth — `bandwidth:welch-edge`

Welch spectrum (4096 points), smoothed over 150 Hz. The deepest drop across 1 kHz above
3 kHz is an edge when it is 30 dB or more.

- **Absent**: the edge lies within 2 % of half a lower standard rate (8, 11.025, 12, 16, 22.05 or 24 kHz). The audio passed through that rate.
- **Open**: an edge elsewhere below 0.9·fs/2, in the range of codec low-pass filters.
- **Present**: an edge just below fs/2, or none.

### 3.4 Stereo field — `stereo:coherence`

Magnitude-squared coherence of the first two channels in 100–500 Hz, 500–2000 Hz and 2–8 kHz.

- **Absent**: sample-identical channels, or coherence ≥ 0.995 in every band (one source copied or panned).
- **Incoherent**: coherence < 0.1 below 500 Hz. Two microphones in one space share sound there.
- **Present**: otherwise.

## 4 Use

```bash
cargo build --release
cargo test --release

tsuchi inspect clip.mp4                    # text report
tsuchi inspect a.wav b.mp3 --json          # JSON (schema/tsuchi.yaml, class Report)
tsuchi inspect clip.mov --claim-area Germany
tsuchi classes                             # the class hierarchy
tsuchi config > cfg.json                   # defaults; pass a subset with --config cfg.json
tsuchi areas
```

Input files: `.wav`, `.flac`, `.mp3`, `.aac`, `.ogg`, and the first audio track of
`.mp4`, `.m4a` and `.mov` files. It makes no network requests. Exit status: 0 on success, 2 when a file
cannot be decoded or the configuration is invalid.

## 5 Scope and next systems

Elements compare the audio with physics, never with records of a particular place and time.
Matching hum against a grid-frequency record, or engine tones against flight tracks, is the
verification path of `gdc-geocode`; tsuchi does not hand those records to the maker of a
recording.

The next systems, in the order they reuse what exists:

1. `enf_flicker`, reading the image channel and checking it against the hum. It is the first finding with a disjoint chain (camera rather than microphone), so the first that can license another.
2. `reverberation`, checking that decay rates agree across impulses.
3. `known_recording_content`, using heihachi's matching engine to bound the earliest possible date.
4. `blade_passing` and `tonal_doppler`.
