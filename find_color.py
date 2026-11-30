#!/usr/bin/env python3
"""
PiDog color finder (v3): search for a color, stop and report it, draw a MAP of
where it was found, and optionally walk back to the start.

Movement follows the patrol example: stand at speed 80, walk 'forward' in
2-step bursts at speed 98, same wait_all_done() / pause pattern.

Run on the PiDog (from ~/pidog/examples):
    sudo python3 find_color.py red              # look for red, report + map, stay put
    sudo python3 find_color.py blue --return    # ...then walk back to the start
    sudo python3 find_color.py any --return     # look for ANY of the known colors
    sudo python3 find_color.py red --guard      # also stop if the IMU says it tipped over

Colors: red, orange, yellow, green, blue, purple (what vilib's detector knows).
Live camera view: http://<PiDog IP>:9000/mjpg

The MAP (printed in the terminal, saved as found_map.png, and as found_color.json):
  * UP on the map is the direction the dog was FACING AT THE START.
  * Blue line = the way out, purple line = the way back, S = start, D = where
    the dog ended, X = the color it found, dark dots = walls/obstacles the
    ultrasonic sensor saw during the head sweeps.
  * Position is dead reckoning (counted steps and turns), so it is APPROXIMATE
    and drifts. CALIBRATE CM_PER_FORWARD_STEP and DEG_PER_TURN_STEP below.
  * X's distance comes from the ultrasonic sensor pointing at the color. If the
    object is small or angled, the sensor may read the wall behind it instead.

How "go back" works: every move is logged, and returning replays the log in
reverse with each move undone (forward <-> backward, left <-> right).
"""
import json
import math
import sys
from statistics import median
from time import sleep, strftime

from pidog import Pidog

try:
    from pidog.preset_actions import bark
except ImportError:          # older/newer library without the preset
    bark = None
from vilib import Vilib

# ---- Tunable settings -------------------------------------------------
KNOWN_COLORS = ['red', 'orange', 'yellow', 'green', 'blue', 'purple']
HEAD_SWEEP = [-60, -30, 0, 30, 60]   # head yaw angles to look at (degrees)
SETTLE_S = 0.4                       # wait after changing head angle / color
MIN_BLOB_WIDTH = 20                  # ignore color specks smaller than this (px)
MAX_BODY_TURNS = 8                   # body turns per spot before walking on
TURN_STEPS = 2                       # 'turn_left' steps per body turn
MAX_LEGS = 3                         # how many times to walk on and search again
WALK_STEPS = 2                       # 'forward' steps per burst (patrol uses 2)
OBSTACLE_CM = 25                     # don't walk forward if closer than this
STAND_SPEED = 80                     # same as the patrol example
WALK_SPEED = 98                      # same as the patrol example
TURN_SPEED = 98
SETTLE_AFTER_MOVE_S = 0.3            # short pause so the body stops rocking before a scan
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

# Dead-reckoned pose. x = east, y = north (cm); h = compass heading in degrees,
# clockwise from the START direction (so UP on the map = where the dog started facing).
pose = {'x': 0.0, 'y': 0.0, 'h': 0.0}
path = [(0.0, 0.0, 'out')]     # points where the dog walked: (x, y, 'out' | 'back')
obstacles = []                 # ultrasonic hits during sweeps: (x, y)
found = None                   # filled in when the color is found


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
    back = [(x, y) for x, y, ph in path if ph == 'back']
    for x, y, ph in path:
        if ph == 'out':
            put(x, y, '.')
    for x, y in back:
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
    print(f'S start   D dog now   X found   . way out   : way back   # wall/obstacle')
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

    # 50 cm grid with labels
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

    # start drawn as a ring (so it still shows when the dog is back on top of it)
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
    d.text((M, ly + 16), 'S start   D(dot+line) dog now   X found   dark dots = walls/obstacles seen.  '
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


def move(action, steps, phase='out'):
    speed = WALK_SPEED if action in ('forward', 'backward') else TURN_SPEED
    my_dog.do_action(action, step_count=steps, speed=speed)
    my_dog.wait_all_done()
    moves.append((action, steps))
    update_pose(action, steps, phase)
    sleep(SETTLE_AFTER_MOVE_S)
    check_tilt()


# ---------------------------------------------------------------- vision ------
def set_color(color):
    if hasattr(Vilib, 'color_detect'):
        Vilib.color_detect(color)
    elif hasattr(Vilib, 'color_detect_switch'):
        Vilib.color_detect_switch(True)
    else:
        print('No color detection method found. Available Vilib methods:')
        print([m for m in dir(Vilib) if 'color' in m.lower() or 'detect' in m.lower()])
        raise SystemExit(1)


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


def look_for(colors):
    """Sweep the head. Returns (color, head_yaw) of the first hit, or None.
    At each head angle it also takes an ultrasonic reading to mark walls on the map."""
    for yaw in HEAD_SWEEP:
        my_dog.head_move([[yaw, 0, 0]], immediately=True, speed=80)
        my_dog.wait_head_done()
        sleep(SETTLE_S)
        dist = measure_distance()
        if 0 < dist < MAX_RANGE_CM:
            obstacles.append(world_point(dist, yaw))
        for color in colors:
            set_color(color)
            sleep(SETTLE_S)
            if seen_stable():
                return color, yaw
    my_dog.head_move([[0, 0, 0]], immediately=True, speed=80)
    my_dog.wait_head_done()
    return None


def led(mode, color, bps):
    """Status LEDs, like the patrol example. Never let a LED problem stop the run."""
    try:
        my_dog.rgb_strip.set_mode(mode, color, bps=bps)
    except Exception:
        pass


def search(colors):
    for leg in range(MAX_LEGS + 1):
        print(f'Searching from spot {leg + 1} of {MAX_LEGS + 1}...')
        for _ in range(MAX_BODY_TURNS + 1):
            hit = look_for(colors)
            if hit:
                return hit
            move('turn_left', TURN_STEPS)
        if leg < MAX_LEGS:
            d = my_dog.read_distance()
            if 0 < d < OBSTACLE_CM:
                print(f'Something is {d:.0f} cm ahead, turning instead of walking.')
                move('turn_left', TURN_STEPS * 2)
            else:
                move('forward', WALK_STEPS)
    return None


def report(color, yaw):
    """Stop, work out where the color is, announce it."""
    global found
    my_dog.body_stop()
    dist = measure_distance(5)                  # head is still pointing at the color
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
        sleep(SETTLE_AFTER_MOVE_S)
        check_tilt()
    moves.clear()
    my_dog.head_move([[0, 0, 0]], immediately=True, speed=80)
    my_dog.do_action('sit', speed=STAND_SPEED)
    my_dog.wait_all_done()
    print('Back at the start. Done.')


def main():
    global GUARD
    args = [a.lower() for a in sys.argv[1:]]
    want_return = '--return' in args
    GUARD = '--guard' in args
    names = [a for a in args if not a.startswith('--')]
    target = names[0] if names else 'red'
    if target != 'any' and target not in KNOWN_COLORS:
        print(f'Unknown color "{target}". Use one of: {", ".join(KNOWN_COLORS)}, or any')
        raise SystemExit(1)
    colors = KNOWN_COLORS if target == 'any' else [target]

    Vilib.camera_start(vflip=False, hflip=False)
    Vilib.display(local=True, web=True)
    sleep(0.5)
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
        Vilib.camera_close()
        my_dog.close()


if __name__ == '__main__':
    main()
    