#!/usr/bin/env python3
"""Generates Turbo Racers' low-fidelity placeholder assets with the Python standard library only.

    python tools/gen_assets.py          -> writes assets/textures/*.png, assets/sounds/*.wav, assets/music/*.wav

Sprites are tiny pixel art (white so the engine can tint them per car); all audio is synthesised.
"""
import math, os, random, struct, wave, zlib

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets")

def write_png(path, width, height, pixels):
    """pixels: list of rows, each a list of (r,g,b,a)."""
    raw = b"".join(b"\x00" + bytes(c for px in row for c in px) for row in pixels)
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)

def car_sprite():
    # 32x16, nose pointing right (+X). '#' body (tinted), 'w' window, 't' tyre, 'l' light, 'r' rear light, '.' empty
    art = [
        "................................",
        "....tttttt..........tttttt......",
        "...#######################.....l",
        "..##########################...l",
        ".r###########wwwwww##########ll.",
        ".r##########wwwwwwww##########..",
        ".###########wwwwwwww###########.",
        ".####ww#####wwwwwwww#####ww####.",
        ".####ww#####wwwwwwww#####ww####.",
        ".###########wwwwwwww###########.",
        ".r##########wwwwwwww##########..",
        ".r###########wwwwww##########ll.",
        "..##########################...l",
        "...#######################.....l",
        "....tttttt..........tttttt......",
        "................................",
    ]
    pal = {".": (0, 0, 0, 0), "#": (255, 255, 255, 255), "w": (40, 50, 70, 255), "t": (20, 20, 20, 255),
           "l": (255, 250, 200, 255), "r": (200, 30, 30, 255)}
    return [[pal[c] for c in row] for row in art]

def write_wav(path, samples, rate=44100):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(max(-1.0, min(1.0, s)) * 32000)) for s in samples))

def tone(freq, dur, rate=44100, vol=0.5, wave_fn=lambda p: 1.0 if p < 0.5 else -1.0, attack=0.005, release=0.05):
    n = int(dur * rate)
    out = []
    for i in range(n):
        t = i / rate
        env = min(1.0, t / attack) * min(1.0, (dur - t) / release)
        out.append(vol * env * wave_fn((freq * t) % 1.0))
    return out

def crash(rate=44100):
    random.seed(7)
    out, lp = [], 0.0
    n = int(0.6 * rate)
    for i in range(n):
        env = math.exp(-i / (0.12 * rate))
        lp += 0.25 * (random.uniform(-1, 1) - lp)
        thump = math.sin(2 * math.pi * 55 * i / rate) * math.exp(-i / (0.05 * rate))
        out.append(0.8 * env * lp * 2.0 + 0.6 * thump)
    return out

def sweep(f0, f1, dur, rate=44100, vol=0.4, noise=0.0, seed=1):
    """Frequency glide f0 -> f1 (square + optional noise), e.g. a launch whoosh or a boost."""
    random.seed(seed)
    out, phase, lp = [], 0.0, 0.0
    n = int(dur * rate)
    for i in range(n):
        t = i / rate
        f = f0 * (f1 / f0) ** (t / dur)
        phase = (phase + f / rate) % 1.0
        env = min(1.0, t / 0.01) * min(1.0, (dur - t) / 0.08)
        lp += 0.3 * (random.uniform(-1, 1) - lp)
        out.append(vol * env * ((1.0 if phase < 0.5 else -1.0) * (1 - noise) + lp * 3 * noise))
    return out

def arpeggio(freqs, step=0.06, vol=0.35):
    out = []
    for f in freqs:
        out += tone(f, step, vol=vol, release=0.02)
    return out

def explosion(rate=44100):
    random.seed(11)
    out, lp = [], 0.0
    for i in range(int(0.9 * rate)):
        t = i / rate
        lp += (0.05 + 0.4 * math.exp(-t * 8)) * (random.uniform(-1, 1) - lp)
        boom = math.sin(2 * math.pi * 45 * t * (1 + 2 * math.exp(-t * 20))) * math.exp(-t * 6)
        out.append(0.9 * math.exp(-t * 3.5) * lp * 2.5 + 0.7 * boom)
    return out

def music_loop(rate=22050):
    # 8 bars of a driving minor arpeggio + bass, 140 bpm, seamless loop.
    bpm, steps_per_beat = 140, 4
    step = 60.0 / bpm / steps_per_beat
    chords = [(57, 60, 64), (53, 57, 60), (55, 59, 62), (52, 55, 59)]  # Am F G Em
    midi = lambda m: 440.0 * 2 ** ((m - 69) / 12)
    out = []
    for bar in range(8):
        chord = chords[bar % 4]
        for s in range(16):
            n = int(step * rate)
            arp = midi(chord[s % 3] + 12 * (1 + (s // 8) % 2))
            bass = midi(chord[0] - 12)
            for i in range(n):
                t = i / rate
                env = math.exp(-t * 18)
                saw = 2 * ((arp * t) % 1.0) - 1
                sq = 1.0 if ((bass * t) % 1.0) < 0.5 else -1.0
                kick = math.sin(2 * math.pi * 60 * t * (1 + 3 * math.exp(-t * 40))) * math.exp(-t * 25) if s % 4 == 0 else 0.0
                out.append(0.18 * saw * env + 0.12 * sq + 0.5 * kick)
    return out

if __name__ == "__main__":
    write_png(os.path.join(ROOT, "textures", "car.png"), 32, 16, car_sprite())
    write_wav(os.path.join(ROOT, "sounds", "beep.wav"), tone(660, 0.18, vol=0.45))
    write_wav(os.path.join(ROOT, "sounds", "go.wav"), tone(1320, 0.5, vol=0.45))
    write_wav(os.path.join(ROOT, "sounds", "crash.wav"), crash())
    write_wav(os.path.join(ROOT, "music", "loop.wav"), music_loop(), rate=22050)
    # arcade mode
    write_wav(os.path.join(ROOT, "sounds", "pickup.wav"), arpeggio([523, 659, 784, 1047]))
    write_wav(os.path.join(ROOT, "sounds", "launch.wav"), sweep(900, 180, 0.45, noise=0.5, seed=3))
    write_wav(os.path.join(ROOT, "sounds", "boost.wav"), sweep(120, 700, 0.7, vol=0.35, noise=0.3, seed=4))
    write_wav(os.path.join(ROOT, "sounds", "explosion.wav"), explosion())
    write_wav(os.path.join(ROOT, "sounds", "splat.wav"), sweep(500, 90, 0.35, vol=0.35, noise=0.8, seed=5))
    write_wav(os.path.join(ROOT, "sounds", "shield.wav"), arpeggio([392, 523, 659, 784, 1047, 1319], step=0.05, vol=0.3))
    with open(os.path.join(ROOT, "manifest.txt"), "w") as f:
        f.write("# Preloaded at start-up (one URI per line)\ngame://textures/car.png\ngame://sounds/beep.wav\ngame://sounds/go.wav\ngame://sounds/crash.wav\ngame://sounds/pickup.wav\ngame://sounds/launch.wav\ngame://sounds/boost.wav\ngame://sounds/explosion.wav\ngame://sounds/splat.wav\ngame://sounds/shield.wav\ngame://models/driver.mnn\n")
    # files.txt: every asset, for platforms without directory listing (the WebAssembly build fetches these)
    listing = []
    for dirpath, _, names in os.walk(ROOT):
        for n in sorted(names):
            rel = os.path.relpath(os.path.join(dirpath, n), ROOT).replace(os.sep, "/")
            if rel != "files.txt":
                listing.append(rel)
    with open(os.path.join(ROOT, "files.txt"), "w") as f:
        f.write("\n".join(sorted(listing)) + "\n")
    print("assets written to", os.path.normpath(ROOT))
