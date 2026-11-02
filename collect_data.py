import ctypes
import time
import json
import numpy as np

user32 = ctypes.windll.user32

def capture_attempt(target=".tie5Roanl"):
    print(f"\nType '{target}' and press ENTER (Backspace discards attempt):")
    down_times, up_times, active_keys = [], [], {}
    typed_chars = []

    # Flush Enter key state
    while user32.GetAsyncKeyState(0x0D) & 0x8000:
        time.sleep(0.005)

    while True:
        now_ms = time.perf_counter() * 1000.0
        if user32.GetAsyncKeyState(0x08) & 0x8000: # Backspace
            print("  [!] Backspace detected - attempt discarded.")
            time.sleep(0.3)
            return None
        if (user32.GetAsyncKeyState(0x0D) & 0x8000) and len(down_times) >= len(target):
            break

        for vk in range(0x20, 0xDF):
            if vk in (0x10, 0xA0, 0xA1, 0x14): # Ignore Shift/CapsLock modifiers
                continue
            is_down = bool(user32.GetAsyncKeyState(vk) & 0x8000)
            if is_down and vk not in active_keys:
                active_keys[vk] = now_ms
                down_times.append(now_ms)
            elif not is_down and vk in active_keys:
                up_times.append((active_keys.pop(vk), now_ms))
        time.sleep(0.001)

    if len(up_times) < 2:
        return None

    dwells = [u - d for d, u in up_times]
    downs = [d for d, _ in up_times]
    ups = [u for _, u in up_times]
    ud = [downs[i] - ups[i-1] for i in range(1, len(downs))]
    dd = [downs[i] - downs[i-1] for i in range(1, len(downs))]
    uu = [ups[i] - ups[i-1] for i in range(1, len(ups))]

    vec = [float(np.mean(dwells)), float(np.mean(ud)), float(np.mean(dd)), float(np.mean(uu))]
    print(f"  [+] Captured Vector (ms): Dwell={vec[0]:.2f}, UD={vec[1]:.2f}, DD={vec[2]:.2f}, UU={vec[3]:.2f}")
    return vec

if __name__ == "__main__":
    samples = []
    target_count = 5
    print(f"=== LIVE KEYSTROKE COLLECTOR ({target_count} Demo Samples) ===")
    while len(samples) < target_count:
        v = capture_attempt()
        if v:
            samples.append(v)
    with open("live_collected_vectors.json", "w") as f:
        json.dump({"vectors": samples}, f, indent=2)
    print("Saved to live_collected_vectors.json")
