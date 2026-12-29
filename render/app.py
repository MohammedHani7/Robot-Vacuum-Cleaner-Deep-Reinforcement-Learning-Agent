"""The demo window: the trained robot (or you) cleans the saved test rooms."""
import pygame

from utils.common import make_env
from utils.rooms import load_room, room_files
from . import report
from .renderer import Renderer, episode_frames

BAR = 66
KEYS = {pygame.K_UP: 0, pygame.K_DOWN: 1, pygame.K_LEFT: 2, pygame.K_RIGHT: 3}


def run_app(cfg, make_policy, titles, agent, seed, models):
    pygame.init()
    pygame.display.set_caption("Robot Vacuum Cleaner")
    font = pygame.font.Font(None, 30)
    clock = pygame.time.Clock()
    renderer = Renderer(cfg["env"]["size"])
    width, height = renderer.width // 2, renderer.height // 2
    screen = pygame.display.set_mode((width, height + BAR))
    rooms = room_files()
    if agent in models and not models[agent].exists():
        agent = "greedy"

    choices = [name for name, path in models.items() if path.exists()]  # the trained models
    state = {"agent": agent, "model": agent if agent in choices else "dqn", "room": 1,
             "paused": False, "move": None, "menu": False}

    def manual_policy(env, obs):
        action, state["move"] = state["move"], None
        return action

    def restart():
        name = state["agent"]
        policy, title = ((manual_policy, "Manual") if name == "manual"
                         else (make_policy(name), titles[name]))
        layout = load_room(rooms[state["room"] - 1]) if rooms else None
        state.update(move=None, paused=False, frames_left=0, report=None, done_ticks=0)
        state["env"] = make_env(cfg)
        state["stream"] = episode_frames(state["env"], policy, seed + state["room"], title,
                                         layout=layout, renderer=renderer)
        state["frame"] = next(state["stream"])

    labels = [("model", "Model"), ("manual", "Manual"), ("restart", "Restart"), ("next", "Next room")]
    w = (width - 10 * (len(labels) + 1)) // len(labels)
    rects = [pygame.Rect(10 + i * (w + 10), height + 12, w, 42) for i in range(len(labels))]

    # the list of models opens above the Model button
    options = [pygame.Rect(rects[0].x, height - 46 * (len(choices) - i), rects[0].w, 42)
               for i in range(len(choices))]

    def button(rect, text, on):
        pygame.draw.rect(screen, (90, 184, 240) if on else (58, 64, 80), rect, border_radius=8)
        label = font.render(text, True, (20, 24, 32) if on else (236, 240, 246))
        screen.blit(label, label.get_rect(center=rect.center))

    def press(key):
        if key == "model":
            state["menu"] = not state["menu"]
            return
        state["menu"] = False
        if key in choices:
            state["model"] = key
        if key == "next":
            state["room"] = state["room"] % max(len(rooms), 1) + 1
        elif key != "restart":
            state["agent"] = key
        restart()

    def drive(action):
        if state["agent"] == "manual" and state["frames_left"] == 0:
            state["move"] = action

    restart()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if state["report"]:  # the first click only closes the report
                    state["report"], state["done_ticks"] = None, -1
                    continue
                if state["menu"]:  # a click while the list is open only picks from it
                    for name, rect in zip(choices, options):
                        if rect.collidepoint(event.pos):
                            press(name)
                    state["menu"] = False
                    continue
                for (key, _), rect in zip(labels, rects):
                    if rect.collidepoint(event.pos):
                        press(key)
                for action, rect in enumerate(renderer.dpad):  # arrows on the panel
                    if rect.collidepoint(event.pos):
                        drive(action)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in KEYS:
                    drive(KEYS[event.key])
                elif event.key == pygame.K_SPACE:
                    state["paused"] = not state["paused"]
                elif event.key == pygame.K_g:  # hidden: the greedy planner, to compare
                    press("greedy")
                elif pygame.K_1 <= event.key <= pygame.K_9 and event.key - pygame.K_0 <= len(rooms):
                    state["room"] = event.key - pygame.K_0
                    restart()

        # in manual mode the episode only advances after an arrow
        manual = state["agent"] == "manual"
        waiting = manual and state["move"] is None and state["frames_left"] == 0
        if not state["paused"] and not waiting:
            if manual and state["frames_left"] == 0:
                state["frames_left"] = 4
            frame = next(state["stream"], None)
            if frame is not None:
                state["frame"] = frame
            elif state["done_ticks"] >= 0:  # the room is finished: wait a moment, then report
                state["done_ticks"] += 1
                if state["done_ticks"] == 24 and rooms:
                    you = state["env"]._info() if state["agent"] == "manual" else None
                    state["report"] = report.build(cfg, {n: make_policy(n) for n in choices},
                                                   rooms, state["room"], you)
            if manual:
                state["frames_left"] -= 1

        screen.fill((28, 32, 40))
        screen.blit(pygame.surfarray.make_surface(state["frame"].swapaxes(0, 1)), (0, 0))
        for (key, text), rect in zip(labels, rects):
            on = key == state["agent"] or (key == "model" and state["agent"] == state["model"])
            if key == "model":
                text = f"Model:  {titles[state['model']]}"
            elif key == "next" and rooms:
                text = f"Next room  ({state['room']}/{len(rooms)})"
            button(rect, text, on)
            if key == "model":  # small triangle: this button opens a list
                x, y = rect.right - 18, rect.centery
                pygame.draw.polygon(screen, (20, 24, 32) if on else (236, 240, 246),
                                    [(x - 6, y + 3), (x + 6, y + 3), (x, y - 5)])
        if state["report"]:
            report.draw(screen, state["report"], titles)
        if state["menu"]:
            for name, rect in zip(choices, options):
                button(rect.inflate(6, 6), "", False)
                button(rect, titles[name], name == state["model"])
        pygame.display.flip()
        clock.tick(24)
    pygame.quit()
