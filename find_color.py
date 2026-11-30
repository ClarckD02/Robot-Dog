#!/usr/bin/env python3
"""
PiDog color finder (v4): PATROL-STYLE search. It walks forward continuously, like the
patrol example, looks for the color with the camera while it walks, stops and reports
when it sees it, draws a MAP of where it was found, and can walk back to the start.

How it searches (this replaces the old "turn on the spot over and over" routine):
  1. Stand, then sweep the head once (looks for the color, measures distances).
  2. Turn toward the most open direction, then WALK forward continuously. Walking is
     queued back-to-back like patrol, so the gait never stops and restarts.
  3. While walking it watches the camera for the color. It stops if it sees it, or if
     something is closer than DANGER_CM, then sweeps the head and picks a new direction.

Run on the PiDog (from ~/pidog/examples):
    sudo python3 find_color.py red              # look for red, report + map, stay put
    sudo python3 find_color.py blue --return    # ...then walk back to the start
    sudo python3 find_color.py any --return     # look for ANY of the known colors
    sudo python3 find_color.py red --guard      # also stop if the IMU says it tipped over
    sudo python3 find_color.py red --no-stream  # skip the web video stream (less CPU)
    sudo python3 find_color.py red --no-camera  # WALK TEST: no camera at all, just walks and
                                                # avoids obstacles like patrol (never finds color)
    sudo python3 find_color.py red --watch-while-walking
                                                # keep color detection ON while walking
                                                # (default: detection is off while walking, on while looking)

Colors: red, orange, yellow, green, blue, purple (what vilib's detector knows).
Live camera view: http://<PiDog IP>:9000/mjpg   (not available with --no-stream)

The MAP (printed in the terminal, saved as found_map.png, and as found_color.json):
  * UP on the map is the direction the dog was FACING AT THE START.
  * Blue line = the way out, purple line = the way back, ring = start, dot+line = where
    the dog ended, X = the color it found, dark dots = walls/obstacles seen.
  * Position is dead reckoning (counted steps and turns), so it is APPROXIMATE and
    drifts. CALIBRATE CM_PER_FORWARD_STEP and DEG_PER_TURN_STEP below.
  * X's distance comes from the ultrasonic sensor pointing at the color. If the object
    is small or angled, the sensor may read the wall behind it instead.
"""
import json
import math
import sys
from statistics import median
from time import monotonic, sleep, strftime

from pidog import Pidog

try:
    from pidog.preset_actions import bark
except ImportError:          # older/newer library without the preset
    bark = None
from vilib import Vilib

# ---- Tunable settings -------------------------------------------------
KNOWN_COLORS = ['red', 'orange', 'yellow', 'green', 'blue', 'purple']
HEAD_SWEEP = [-60, -30, 0, 30, 60]   # head yaw angles to look at (degrees)
SETTLE_S = 0.4                       # wait after turning the head
MIN_BLOB_WIDTH = 20                  # ignore color specks smaller than this (px)
WALK_BURST_STEPS = 2                 # 'forward' steps per queued burst (patrol uses 2)
MAX_WALK_STEPS = 30                  # longest walk before it stops to look around again
MAX_SEGMENTS = 10                    # look-around + walk rounds before giving up
DANGER_CM = 15                       # stop walking if something is closer than this (patrol uses 15)
DANGER_HITS = 2                      # consecutive close readings needed (ignores one-off spikes)
WALK_HITS_NEEDED = 3                 # consecutive camera polls that must see the color
STAND_SPEED = 80                     # same as the patrol example
WALK_SPEED = 98                      # same as the patrol example
TURN_SPEED = 85                      # slower than walking: turning is where it tips
TURN_CHUNK_STEPS = 2                 # turn this many steps, then pause
TURN_PAUSE_S = 0.4                   # pause between chunks so the body stops rocking
SETTLE_AFTER_STOP_S = 0.3            # pause after stopping so the body stops rocking
RESULT_FILE = 'found_color.json'

# --- MAP / dead-reckoning: CALIBRATE THESE FOR YOUR DOG ---
CM_PER_FORWARD_STEP = 6.0            # cm the dog moves per 'forward' step (a guess!)
DEG_PER_TURN_STEP = 22.5             # degrees it turns per 'turn_left' step (a guess!)
MAX_RANGE_CM = 150                   # ignore ultrasonic readings beyond this
UNKNOWN_DISTANCE_DRAW_CM = 60        # where to draw X if the sensor got no echo
MAP_PNG = 'found_map.png'
ASCII_CELL_CM = 10                   # terminal map: one character is this many cm wide
# --------------------------------------------------------------------------

INVERSE = {'forward': 'backward', 'backward': 'forward',
           'turn_left': 'turn_right', 'turn_right': 'turn_left'}
COLOR_RGB = {'red': (220, 30, 30), 'orange': (255, 140, 0), 'yellow': (240, 210, 0),
             'green': (30, 170, 60), 'blue': (40, 90, 230), 'purple': (140, 60, 190)}

my_dog = Pidog()
sleep(0.1)
moves = []        # every body move taken: (action, step_count)
GUARD = False     # IMU tip-over guard, off by default (set by --guard)
CAMERA = True     # False with --no-camera (walk test)
WATCH = False     # True with --watch-while-walking

# Dead-reckoned pose. x = east, y = north (cm); h = compass heading in degrees,
# clockwise from the START direction (so UP on the map = where the dog started facing).
pose = {'x': 0.0, 'y': 0.0, 'h': 0.0}
path = [(0.0, 0.0, 'out')]     # points where the dog walked: (x, y, 'out' | 'back')
obstacles = []                 # ultrasonic hits: (x, y)
found = None                   # filled in when the color is found
_active_color = None           # which color vilib is currently set to detect


class Tipped(Exception):
    pass


def check_tilt():
    """Optional: stop if the body is tipped way over. Per SunFounder's IMU docs,
    ax is ~ -1g (-16384) when level, so a small |ax| means on its side or back."""
    if not GUARD:
        return
    try:
        ax, _, _ = my_dog.accData
    except Exception:
        return
    if abs(ax) < 9000:
        raise Tipped()


# ---------------------------------------------------------------- pose / map --
def update_pose(action, steps, phase):
    if action in ('forward', 'backward'):
        d = steps * CM_PER_FORWARD_STEP * (1 if action == 'forward' else -1)
        r = math.radians(pose['h'])
        pose['x'] += d * math.sin(r)
        pose['y'] += d * math.cos(r)
        path.append((pose['x'], pose['y'], phase))
    elif action == 'turn_left':
        pose['h'] -= steps * DEG_PER_TURN_STEP
    elif action == 'turn_right':
        pose['h'] += steps * DEG_PER_TURN_STEP


def world_point(dist_cm, head_yaw):
    """Where a reading of dist_cm lands, with the head turned to head_yaw
    (negative yaw looks right, as in SunFounder's ball-track example)."""
    b = math.radians(pose['h'] - head_yaw)
    return pose['x'] + dist_cm * math.sin(b), pose['y'] + dist_cm * math.cos(b)


def measure_distance(n=3):
    vals = []
    for _ in range(n):
        d = my_dog.read_distance()
        if d and d > 0:
            vals.append(d)
        sleep(0.03)
    return median(vals) if vals else -1


def describe(x, y):
    dist = math.hypot(x, y)
    ang = math.degrees(math.atan2(x, y))     # clockwise from the start direction
    if abs(ang) <= 10:
        where = 'straight ahead of'
    elif abs(ang) >= 170:
        where = 'directly behind'
    else:
        where = f'{abs(ang):.0f} degrees to the {"right" if ang > 0 else "left"} of straight ahead from'
    return f'about {dist:.0f} cm away, {where} the start'


def all_points():
    pts = [(x, y) for x, y, _ in path] + list(obstacles) + [(pose['x'], pose['y'])]
    if found:
        pts.append((found['x_cm'], found['y_cm']))
    return pts


def print_ascii_map():
    pts = all_points()
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    minx, maxx, miny, maxy = min(xs) - 10, max(xs) + 10, min(ys) - 10, max(ys) + 10
    cw = float(ASCII_CELL_CM)
    while (maxx - minx) / cw > 70 or (maxy - miny) / (2 * cw) > 28:
        cw *= 2
    ch = 2 * cw                                  # terminal characters are ~2x taller than wide
    cols, rows = int((maxx - minx) / cw) + 1, int((maxy - miny) / ch) + 1
    grid = [[' '] * cols for _ in range(rows)]

    def put(x, y, c):
        col, row = int((x - minx) / cw), int((maxy - y) / ch)
        if 0 <= row < rows and 0 <= col < cols:
            grid[row][col] = c

    for x, y in obstacles:
        put(x, y, '#')
    for x, y, ph in path:
        if ph == 'out':
            put(x, y, '.')
    for x, y, ph in path:
        if ph == 'back':
            put(x, y, ':')
    put(0, 0, 'S')
    put(pose['x'], pose['y'], 'D')
    if found:
        put(found['x_cm'], found['y_cm'], 'X')
    print('\nMAP  (up = direction the dog faced at the start)')
    print('+' + '-' * cols + '+')
    for row in grid:
        print('|' + ''.join(row) + '|')
    print('+' + '-' * cols + '+')
    print('S start   D dog now   X found   . way out   : way back   # wall/obstacle')
    print(f'one character = {cw:.0f} cm wide x {ch:.0f} cm tall (approximate, dead reckoning)')


def save_png():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print('Pillow is not installed, so no PNG map. (sudo apt install python3-pil)')
        return
    pts = all_points() + [(0.0, 0.0)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    minx, maxx, miny, maxy = min(xs) - 30, max(xs) + 30, min(ys) - 30, max(ys) + 30
    span = max(maxx - minx, maxy - miny, 100.0)
    S = min(8.0, 900.0 / span)                   # pixels per cm
    M, LEG = 50, 70
    W, H = int((maxx - minx) * S) + 2 * M, int((maxy - miny) * S) + 2 * M + LEG
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    def P(x, y):
        return M + (x - minx) * S, M + (maxy - y) * S

    gx = math.ceil(minx / 50) * 50
    while gx <= maxx:
        d.line([P(gx, miny), P(gx, maxy)], fill=(225, 225, 225), width=1)
        d.text((P(gx, miny)[0] + 2, P(gx, miny)[1] + 2), f'{gx:.0f}', fill=(150, 150, 150), font=font)
        gx += 50
    gy = math.ceil(miny / 50) * 50
    while gy <= maxy:
        d.line([P(minx, gy), P(maxx, gy)], fill=(225, 225, 225), width=1)
        d.text((P(minx, gy)[0] + 2, P(minx, gy)[1] - 11), f'{gy:.0f}', fill=(150, 150, 150), font=font)
        gy += 50

    for x, y in obstacles:
        px, py = P(x, y)
        d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(70, 70, 70))
    for i in range(1, len(path)):
        col = (40, 90, 230) if path[i][2] == 'out' else (150, 80, 200)
        d.line([P(path[i - 1][0], path[i - 1][1]), P(path[i][0], path[i][1])], fill=col, width=4)

    dx, dy = P(pose['x'], pose['y'])
    d.ellipse([dx - 8, dy - 8, dx + 8, dy + 8], fill=(40, 40, 40))
    r = math.radians(pose['h'])
    d.line([(dx, dy), (dx + 22 * math.sin(r), dy - 22 * math.cos(r))], fill=(40, 40, 40), width=3)

    sx, sy = P(0, 0)
    d.ellipse([sx - 17, sy - 17, sx + 17, sy + 17], outline=(30, 170, 60), width=5)
    d.text((sx + 20, sy - 24), 'START', fill=(30, 130, 50), font=font)

    if found:
        rgb = COLOR_RGB.get(found['color'], (200, 0, 0))
        fx, fy = P(found['x_cm'], found['y_cm'])
        ox, oy = P(found['seen_from_x_cm'], found['seen_from_y_cm'])
        d.line([(ox, oy), (fx, fy)], fill=rgb, width=2)
        d.ellipse([fx - 13, fy - 13, fx + 13, fy + 13], fill=rgb, outline='black', width=3)
        d.text((fx - 3, fy - 5), 'X', fill='white', font=font)
        d.text((fx + 17, fy - 6), found['color'].upper(), fill='black', font=font)

    ly = H - LEG + 8
    d.text((M, ly), 'UP = direction the dog faced at the start.  Grid lines = 50 cm.  '
                    'Blue = way out, purple = way back.', fill='black', font=font)
    d.text((M, ly + 16), 'ring = start   dot+line = dog now   X = found   dark dots = walls/obstacles seen.  '
                         'Dead reckoning: approximate.', fill='black', font=font)
    if found:
        d.text((M, ly + 32), f"{found['color'].upper()} found {found['summary']}"
               + ('' if found['distance_known'] else ' (direction only)'), fill='black', font=font)
    img.save(MAP_PNG)
    print(f'Map image saved to {MAP_PNG}')


def finish_map():
    print_ascii_map()
    save_png()
    with open(RESULT_FILE, 'w') as f:
        json.dump({'time': strftime('%Y-%m-%d %H:%M:%S'),
                   'found': found,
                   'final_pose': {'x_cm': round(pose['x'], 1), 'y_cm': round(pose['y'], 1),
                                  'heading_deg': round(pose['h'], 1)},
                   'path': [[round(x, 1), round(y, 1), ph] for x, y, ph in path],
                   'obstacles': [[round(x, 1), round(y, 1)] for x, y in obstacles],
                   'note': 'x east, y north, cm; 0 deg / up = direction the dog faced at the start'},
                  f, indent=1)
    print(f'Details saved to {RESULT_FILE}')


# ---------------------------------------------------------------- movement ----
def stand_up():
    my_dog.do_action('stand', speed=STAND_SPEED)
    my_dog.wait_all_done()
    sleep(0.5)


def settle_stand():
    """After an emergency stop, go to the same stand pose the patrol example uses."""
    try:
        stand = my_dog.legs_angle_calculation([[0, 80], [0, 80], [30, 75], [30, 75]])
        my_dog.legs_move([stand], speed=70)
    except Exception:
        my_dog.do_action('stand', speed=STAND_SPEED)
    my_dog.wait_all_done()
    sleep(SETTLE_AFTER_STOP_S)


def turn_by(deg_left):
    """Turn the body: positive = left, negative = right (about, by calibrated steps)."""
    steps = int(round(abs(deg_left) / DEG_PER_TURN_STEP))
    if steps < 1:
        return
    action = 'turn_left' if deg_left > 0 else 'turn_right'
    while steps > 0:                          # short chunks, pausing in between, so it can't build up a wobble
        n = min(TURN_CHUNK_STEPS, steps)
        my_dog.do_action(action, step_count=n, speed=TURN_SPEED)
        my_dog.wait_all_done()
        moves.append((action, n))
        update_pose(action, n, 'out')
        steps -= n
        sleep(TURN_PAUSE_S)
        check_tilt()


def legs_pending():
    """Frames still queued for the legs, or None if this library version hides it.
    (SunFounder's docs say legs_action_buffer can be read with len().)"""
    try:
        return len(my_dog.legs_action_buffer)
    except Exception:
        return None


def walk_until(max_steps, colors, watch=False):
    """PATROL-STYLE walking: keep the leg queue topped up so the gait never stops and
    restarts, and watch the camera and the ultrasonic sensor in the meantime.
    Returns ('found', color) | ('danger', None) | ('done', None)."""
    queued = 0.0                  # steps handed to the legs
    frames_per_burst = None       # learned the first time we queue a burst
    result, hit_color = 'done', None
    hits = 0
    close_hits = 0
    color_i = 0
    last_switch = monotonic()
    if watch:
        set_color(colors[0])
    else:
        detect_off()          # no color detection while walking = same load as patrol
    while True:
        pend = legs_pending()
        if pend is None:
            low = my_dog.is_legs_done()
        elif frames_per_burst:
            low = pend <= frames_per_burst          # keep ~2 bursts queued ahead
        else:
            low = pend == 0
        if queued < max_steps and low:
            before = pend or 0
            my_dog.do_action('forward', step_count=WALK_BURST_STEPS, speed=WALK_SPEED)
            queued += WALK_BURST_STEPS
            if frames_per_burst is None:
                after = legs_pending()
                if after is not None and after - before > 0:
                    frames_per_burst = after - before

        d = my_dog.read_distance()
        if 0 < d < DANGER_CM:
            close_hits += 1
            if close_hits >= DANGER_HITS:
                obstacles.append(world_point(d, 0))
                result = 'danger'
                break
        else:
            close_hits = 0

        if watch and len(colors) > 1 and monotonic() - last_switch > 0.5:
            color_i = (color_i + 1) % len(colors)   # 'any': take turns looking for each color
            set_color(colors[color_i])
            last_switch, hits = monotonic(), 0
        if watch and color_visible():
            hits += 1
            if hits >= WALK_HITS_NEEDED:
                result, hit_color = 'found', colors[color_i]
                break
        else:
            hits = 0

        if queued >= max_steps and (my_dog.is_legs_done() if pend is None else pend == 0):
            break
        sleep(0.05)

    # How many steps actually happened? (read the queue BEFORE stopping)
    if result == 'done':
        executed = queued
    else:
        remaining = legs_pending()
        if remaining is not None and frames_per_burst:
            executed = max(0.0, queued - remaining / (frames_per_burst / WALK_BURST_STEPS))
            my_dog.body_stop()
        else:
            my_dog.body_stop()
            executed = max(0.0, queued - WALK_BURST_STEPS)
        settle_stand()
    n = int(round(executed))
    if n >= 1:
        moves.append(('forward', n))
        update_pose('forward', n, 'out')
    check_tilt()
    return result, hit_color


# ---------------------------------------------------------------- vision ------
_warned_no_off = False


def detect_off():
    """Turn color detection off while walking, so the camera thread has less to do.
    (vilib has had `close_color_detection`; some versions use `color_detect_switch`.)"""
    global _active_color, _warned_no_off
    if not CAMERA or _active_color is None:
        return
    for name in ('close_color_detection', 'color_detect_switch'):
        fn = getattr(Vilib, name, None)
        if fn is None:
            continue
        try:
            fn(False) if name == 'color_detect_switch' else fn()
            _active_color = None
            return
        except Exception:
            pass
    if not _warned_no_off:
        _warned_no_off = True
        print('Note: this vilib has no way to switch color detection off; it stays on while walking.')


def set_color(color):
    global _active_color
    if not CAMERA or color == _active_color:
        return
    was_off = _active_color is None
    if hasattr(Vilib, 'color_detect'):
        Vilib.color_detect(color)
    elif hasattr(Vilib, 'color_detect_switch'):
        Vilib.color_detect_switch(True)
    else:
        print('No color detection method found. Available Vilib methods:')
        print([m for m in dir(Vilib) if 'color' in m.lower() or 'detect' in m.lower()])
        raise SystemExit(1)
    _active_color = color
    if was_off:
        sleep(0.5)           # let fresh frames arrive so old results aren't mistaken for a hit


def color_visible():
    p = Vilib.detect_obj_parameter
    n = p.get('color_n')
    return (n is None or n > 0) and p.get('color_w', 0) >= MIN_BLOB_WIDTH


def seen_stable(checks=5, delay=0.1):
    """Require the color in most of several quick checks to ignore flicker."""
    hits = 0
    for _ in range(checks):
        hits += color_visible()
        sleep(delay)
    return hits >= 3


def look_around(colors):
    """Sweep the head. Returns ((color, yaw) or None, [(yaw, distance), ...]).
    Also takes an ultrasonic reading at each angle (used for the map and to pick
    the most open direction)."""
    dists = []
    for yaw in HEAD_SWEEP:
        my_dog.head_move([[yaw, 0, 0]], immediately=True, speed=80)
        my_dog.wait_head_done()
        sleep(SETTLE_S)
        dist = measure_distance()
        dists.append((yaw, dist))
        if 0 < dist < MAX_RANGE_CM:
            obstacles.append(world_point(dist, yaw))
        for color in (colors if CAMERA else []):
            set_color(color)
            sleep(0.15)                       # let vilib switch colors
            if seen_stable():
                return (color, yaw), dists
    my_dog.head_move([[0, 0, 0]], immediately=True, speed=80)
    my_dog.wait_head_done()
    return None, dists


def choose_direction(dists):
    """Yaw (degrees, + = left) of the most open direction, preferring straight ahead.
    Returns 180 if the dog is boxed in (turn around)."""
    best_yaw, best_score, best_dist = 0, -1e9, 0
    for yaw, dist in dists:
        eff = MAX_RANGE_CM if dist < 0 else min(dist, MAX_RANGE_CM)   # -1 = no echo = open
        score = eff - 0.3 * abs(yaw)
        if score > best_score:
            best_yaw, best_score, best_dist = yaw, score, eff
    if best_dist < DANGER_CM * 1.5:
        return 180
    return best_yaw


def led(mode, color, bps):
    """Status LEDs, like the patrol example. Never let a LED problem stop the run."""
    try:
        my_dog.rgb_strip.set_mode(mode, color, bps=bps)
    except Exception:
        pass


def search(colors):
    for seg in range(MAX_SEGMENTS):
        print(f'Round {seg + 1}/{MAX_SEGMENTS}: looking around...')
        hit, dists = look_around(colors)
        if hit:
            return hit
        yaw = choose_direction(dists)
        if yaw:
            print(f'  turning {"left" if yaw > 0 else "right"} about {abs(yaw)} degrees toward open space')
            turn_by(yaw)
        print('  walking...')
        result, color = walk_until(MAX_WALK_STEPS, colors, WATCH and CAMERA)
        if result == 'found':
            return color, 0               # head is centered while walking
        if result == 'danger':
            print('  something close ahead, stopping to look again')
    return None


def report(color, yaw):
    """Stop, work out where the color is, announce it."""
    global found
    my_dog.body_stop()
    dist = measure_distance(5)                  # head is pointing at the color
    known = 0 < dist <= MAX_RANGE_CM
    fx, fy = world_point(dist if known else UNKNOWN_DISTANCE_DRAW_CM, yaw)
    found = {'color': color, 'head_yaw': yaw,
             'distance_from_dog_cm': round(dist, 1) if known else None,
             'distance_known': known,
             'x_cm': round(fx, 1), 'y_cm': round(fy, 1),
             'seen_from_x_cm': round(pose['x'], 1), 'seen_from_y_cm': round(pose['y'], 1),
             'summary': describe(fx, fy)}
    print(f'\n*** FOUND {color.upper()} ***')
    print(f'    {found["summary"]}')
    if known:
        print(f'    ({dist:.0f} cm in front of the dog when it saw it, head yaw {yaw} deg)')
    else:
        print('    (the ultrasonic sensor got no echo, so only the DIRECTION is known;')
        print(f'     X is drawn {UNKNOWN_DISTANCE_DRAW_CM} cm out along that direction)')
    led('bark', color, 2)
    if bark is not None:
        bark(my_dog, [yaw, 0, 0])            # same bark helper as the patrol example
    else:
        my_dog.speak('single_bark_1')
    my_dog.do_action('wag_tail', step_count=5, speed=99)
    my_dog.wait_all_done()


def go_back():
    print('Walking back to the start (approximate)...')
    led('breath', 'white', 0.5)
    for action, steps in reversed(list(moves)):
        inv = INVERSE[action]
        speed = WALK_SPEED if inv in ('forward', 'backward') else TURN_SPEED
        my_dog.do_action(inv, step_count=steps, speed=speed)
        my_dog.wait_all_done()
        update_pose(inv, steps, 'back')
        sleep(SETTLE_AFTER_STOP_S)
        check_tilt()
    moves.clear()
    my_dog.head_move([[0, 0, 0]], immediately=True, speed=80)
    my_dog.do_action('sit', speed=STAND_SPEED)
    my_dog.wait_all_done()
    print('Back at the start. Done.')


def main():
    global GUARD, CAMERA, WATCH
    args = [a.lower() for a in sys.argv[1:]]
    want_return = '--return' in args
    GUARD = '--guard' in args
    CAMERA = '--no-camera' not in args
    WATCH = '--watch-while-walking' in args
    stream = '--no-stream' not in args
    names = [a for a in args if not a.startswith('--')]
    target = names[0] if names else 'red'
    if target != 'any' and target not in KNOWN_COLORS:
        print(f'Unknown color "{target}". Use one of: {", ".join(KNOWN_COLORS)}, or any')
        raise SystemExit(1)
    colors = KNOWN_COLORS if target == 'any' else [target]

    if CAMERA:
        Vilib.camera_start(vflip=False, hflip=False)
        if stream:
            Vilib.display(local=False, web=True)   # local=False: no on-screen window loop
        sleep(0.5)
    else:
        print('WALK TEST: camera is off, so it cannot find the color; it only walks and avoids obstacles.')
    stand_up()
    led('breath', 'white', 0.5)
    print(f'Looking for: {target}' + ('  (will return to start)' if want_return else ''))

    try:
        hit = search(colors)
        if hit is None:
            print('Did not find that color. Giving up.')
        else:
            report(*hit)
        if want_return:
            go_back()
        finish_map()
    except Tipped:
        print('The dog tipped over! Stopping all movement.')
        try:
            my_dog.body_stop()
            my_dog.do_action('lie', speed=40)
        except Exception:
            pass
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f'\033[31mERROR: {e}\033[m')
    finally:
        if CAMERA:
            Vilib.camera_close()
        my_dog.close()


if __name__ == '__main__':
    main()
