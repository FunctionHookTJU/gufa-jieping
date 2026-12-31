#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "pillow>=10.1"]
# ///
"""古法截屏：把截图变成拿手机拍电脑屏幕的照片。"""
import argparse
import ctypes
import io
import math
import os
import plistlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageGrab, ImageOps

F32 = np.float32
# degrees, how much of the frame the screen fills, hand shake in pixels, times forwarded
STYLES = {
    "稳拍": dict(roll=1.1, yaw=6.5, pitch=3, fill=.97, shake=.5),
    "手抖": dict(roll=4, yaw=6, pitch=5, fill=.97, shake=11),
    "凑近": dict(roll=1.6, yaw=7, pitch=5, fill=1.5, shake=.8),
    "歪头": dict(roll=12, yaw=11, pitch=6, fill=.97, shake=.8),
    "转三手": dict(roll=1.1, yaw=6.5, pitch=3, fill=.97, shake=.5, copies=3),
}


def linear(a):
    a = np.asarray(a, F32) / 255
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4).astype(F32)


def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055)


def look(tex, u, v):
    """Bilinear lookup, clamped to the edge."""
    h, w = tex.shape[:2]
    u, v = np.clip(u, 0, w - 1.001), np.clip(v, 0, h - 1.001)
    i, j = np.minimum(u.astype(np.int32), w - 2), np.minimum(v.astype(np.int32), h - 2)
    a, b = (u - i).astype(F32)[..., None], (v - j).astype(F32)[..., None]
    return (tex[j, i] * (1 - a) + tex[j, i + 1] * a) * (1 - b) + (tex[j + 1, i] * (1 - a) + tex[j + 1, i + 1] * a) * b


# ---- things in the room, in centimetres ----

KEYS = [["esc"] + ["F%d" % i for i in range(1, 13)] + [""], list("`1234567890-=") + ["delete"], ["tab"] + list("QWERTYUIOP[]\\"), ["caps"] + list("ASDFGHJKL;'") + ["return"],
        ["shift"] + list("ZXCVBNM,./") + ["shift"], ["fn", "ctrl", "opt", "cmd", " ", "cmd", "opt", "<", "^", ">"]]
WIDE = [[1] * 14, [1] * 13 + [1.5], [1.5] + [1] * 13, [1.8] + [1] * 11 + [1.7], [2.3] + [1] * 10 + [2.2], [1, 1, 1, 1.25, 5, 1.25, 1, 1, 1, 1]]


def blur(im, s):
    """Gaussian blur of a float picture; wide ones are done on a smaller copy."""
    f = max(1, int(s / 2))
    h, w = im.shape[:2]
    a = im.reshape(h, w, -1)
    if f > 1:
        size = (max(2, w // f), max(2, h // f))
        a = np.stack([np.asarray(Image.fromarray(a[..., c]).resize(size, Image.BOX)) for c in range(a.shape[2])], 2)
    r = max(1, math.ceil(2.6 * s / f))
    g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * max(s / f, .05) ** 2)).astype(F32)
    for ax in (0, 1):
        p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in range(3)], mode="edge")
        n = a.shape[ax]
        a = sum((p[i:i + n] if ax == 0 else p[:, i:i + n]) * v for i, v in enumerate(g / g.sum()))
    if f > 1:
        a = np.stack([np.asarray(Image.fromarray(a[..., c]).resize((w, h), Image.BILINEAR)) for c in range(a.shape[2])], 2)
    return a.reshape(im.shape)


font = lru_cache(None)(ImageFont.load_default)


def keyboard(width, depth, top, pitch, lap, metal, cap, ink, k=62):
    """A keyboard seen from above, as a picture with k pixels to the centimetre."""
    size, x0 = (int(width * k), int(depth * k)), (width - 14.5 * pitch) / 2
    dim = lambda c, f: tuple(min(255, int(v * f)) for v in c)
    im, gap = Image.new("RGB", size, metal), .26
    caps, y = [], top
    for names, widths in zip(KEYS, WIDE):
        x, h = x0, pitch * (.55 if names[0] == "esc" else 1)
        for n, w in zip(names, widths):
            caps.append((n, h, [x * k, y * k, (x + w * pitch - gap) * k, (y + h - gap) * k]))
            x += w * pitch
        y += h
    dark = Image.new("L", size)                         # the shade the keys cast on what is under them
    for _, _, b in caps:
        ImageDraw.Draw(dark).rounded_rectangle([b[0] - .03 * k, b[1], b[2] + .03 * k, b[3] + .10 * k], .2 * k, 255)
    im.paste(dim(metal, .22), mask=dark.filter(ImageFilter.GaussianBlur(.055 * k)))
    d = ImageDraw.Draw(im)
    for n, h, b in caps:
        d.rounded_rectangle([b[0], b[1] + .02 * k, b[2], b[3] + .075 * k], .19 * k, dim(cap, .5))      # the front wall of the key
        d.rounded_rectangle(b, .17 * k, dim(cap, 1.7))                                               # its far edge catches the screen
        d.rounded_rectangle([b[0] + 1, b[1] + 2.4, b[2] - 1, b[3]], .16 * k, cap)
        mx, my = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if not n and lap:                               # fingerprint key
            r = .36 * k
            d.ellipse([mx - r, my - r, mx + r, my + r], outline=dim(cap, 2.2), width=2)
        elif len(n) == 1:
            up = dict(zip("`1234567890-=[]\\;',./", "~!@#$%^&*()_+{}|:\"<>?")).get(n)
            f = font(int((.40 if not up else .30) * k))
            d.text((mx, my + (.24 * k if up else 0)), n, ink, font=f, anchor="mm")
            if up:
                d.text((mx, my - .26 * k), up, ink, font=f, anchor="mm")
        else:
            small = font(int(.22 * k))
            d.text((mx, b[3] - .10 * k) if h < pitch else (b[0] + .15 * k, b[3] - .16 * k), n, ink, font=small, anchor="ms" if h < pitch else "ls")
    if lap:
        d.rounded_rectangle([(width / 2 - 6.4) * k, (y + .7) * k, (width / 2 + 6.4) * k, (depth - .5) * k], .5 * k, fill=dim(metal, .98), outline=dim(metal, .66), width=2)
    pic, rng = linear(im), np.random.default_rng(4)     # always the same keyboard
    for n, h, b in caps:
        x0, y0, x1, y1 = (int(v) for v in b)
        x1, y1 = min(x1, size[0]), min(y1, size[1])
        y, x = np.mgrid[0:max(0, y1 - y0), 0:max(0, x1 - x0)].astype(F32)
        if x.size:
            x, y = x / k - rng.uniform(.4, .6) * (x1 - x0) / k, y / k - rng.uniform(.4, .6) * h
            dish = 1 + rng.uniform(-.10, .10) + .22 * y / h + rng.uniform(-.06, .06) * x
            used = rng.uniform(.3, 1) * (1 if n in tuple(" EASDTNIOL") + ("return", "delete", "cmd") else .25)
            shine = used * np.exp(-(x / rng.uniform(.38, .6)) ** 2 - (y / rng.uniform(.34, .5)) ** 2)      # rubbed smooth by fingers
            pic[y0:y1, x0:x1] = pic[y0:y1, x0:x1] * dish[..., None] + (.022 * shine)[..., None]
    dust = rng.random(pic.shape[:2], F32) > .9993
    pic += (blur(dust.astype(F32), 1.1) * .5)[..., None]
    return pic.astype(F32), k


def noise(rng, h, w, k):
    return np.asarray(Image.fromarray(rng.normal(0, 1, (h // k + 2, w // k + 2)).astype(F32)).resize((w, h), Image.BICUBIC))


def wood(rng, k=14, w=150, h=80):
    W, H = w * k, h * k
    fine = np.asarray(Image.fromarray(rng.normal(0, 1, (H // 2, W // 90)).astype(F32)).resize((W, H), Image.BICUBIC))
    broad = np.asarray(Image.fromarray(rng.normal(0, 1, (H // 40, W // 260 + 2)).astype(F32)).resize((W, H), Image.BICUBIC))
    tone = np.array([[.40, .27, .165], [.52, .43, .33], [.23, .145, .09], [.62, .61, .59]][rng.integers(4)], F32)
    grain = 1 + (.05 * fine + .08 * broad) * (.25 if tone[2] > .5 else 1)       # the last one is a white desk
    return (tone * grain[..., None]).astype(F32), k


def paint(rng, k=8, w=320, h=130):
    return (1 + .018 * noise(rng, h * k, w * k, 90) + .010 * noise(rng, h * k, w * k, 9) + .008 * noise(rng, h * k, w * k, 2)), k


def smooth(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def box(x, y, hx, hy, r):
    """Signed distance to a rounded rectangle."""
    q, p = np.abs(x) - hx + r, np.abs(y) - hy + r
    return np.hypot(np.maximum(q, 0), np.maximum(p, 0)) + np.minimum(np.maximum(q, p), 0) - r


class Device:
    """The screen is the plane z = 0, x to the right, y down, z towards the viewer."""

    def __init__(self, kind, aspect, rng, bare=False):
        self.kind, self.lap = kind, kind == "笔记本"
        self.w = 30.4 if self.lap else 53.
        self.h = self.w / aspect
        if bare:                                        # nothing of the rest will show
            return
        self.desk, self.dk = wood(rng)
        self.wall, self.wk = paint(rng)
        self.tint = np.array([[.50, .47, .42], [.46, .47, .47], [.41, .46, .48], [.56, .55, .52]][rng.integers(4)], F32)
        self.metal = np.array([[.44, .445, .46], [.44, .445, .46], [.12, .125, .135]][rng.integers(3)], F32)
        s = rng.choice([-1, 1])
        self.sun = (rng.uniform(-60, 60), rng.uniform(.5, 1.1) * s, rng.uniform(.10, .45))
        self.mug = (-s * (self.w / 2 + rng.uniform(6, 13)), rng.uniform(-24, -12), np.array([[.62, .60, .56], [.10, .16, .24], [.42, .10, .07], [.05, .05, .055]][rng.integers(4)], F32))
        self.books = (s * (self.w / 2 + rng.uniform(10, 20)), rng.uniform(-34, -24), (rng.uniform(.05, .42, (4, 1)) * rng.uniform(.55, 1.2, (4, 3))).astype(F32), rng.uniform(-2, 2, 4), rng.uniform(1.4, 3.2, 4).cumsum())
        self.socket = (s * rng.uniform(.75, 1.25) * self.w, rng.uniform(16, 34))
        self.cable = rng.uniform(-5, 5, 4)
        if self.lap:
            self.side, self.top, self.chin, self.round, self.thick, a = .50, .80, 1.25, .95, .42, math.radians(rng.uniform(106, 118))
            self.u = np.array([0, -math.cos(a), math.sin(a)])       # along the keyboard, towards the viewer
            self.keys, self.kk = keyboard(self.w + 2 * self.side, 21.5, 1.75, 1.88, True, tuple(int(v * 255) for v in srgb(self.metal)), (30, 30, 33), (200, 200, 200))
        else:
            self.side, self.top, self.chin, self.round, self.thick = .85, .85, 2.0, .30, 1.7
            self.u = np.array([0, 0, 1.])
            self.keys, self.kk = keyboard(29.5, 11.6, .9, 1.9, False, (30, 30, 32), (52, 52, 56), (185, 185, 185))
        self.n = np.array([0, self.u[2], -self.u[1]])                # down, out of the desk
        self.foot = self.h / 2 + self.chin
        self.drop = .9 if self.lap else 11.

    def rect(self, x, y):
        """Signed distance to the outline of the screen housing."""
        return box(x, y - (self.chin - self.top) / 2, self.w / 2 + self.side, (self.h + self.top + self.chin) / 2, self.round)

    def room(self, C, d, room, glow):
        """Everything but the screen and its housing, and how far away it is."""
        n, u = self.n.astype(F32), self.u.astype(F32)
        dn, du = d @ n, d @ u
        dn, du = np.where(np.abs(dn) < 1e-6, 1e-6, dn), np.where(np.abs(du) < 1e-6, 1e-6, du)

        def level(drop):        # where the ray meets a level surface that far below the hinge
            t = (self.foot * n[1] + drop - C @ n) / dn
            p = C + t[..., None] * d
            return np.where(t > 0, t, 1e9), p[..., 0], (p - np.array([0, self.foot, 0], F32)) @ u

        def upright(s):         # and an upright one that far behind it: x, height above the desk
            t = (s + self.foot * u[1] - C @ u) / du
            p = C + t[..., None] * d
            return np.where(t > 0, t, 1e9), p[..., 0], self.foot * n[1] + self.drop - p @ n
        far, lap = np.full(d.shape[:-1], 1e8, F32), self.lap
        out = np.zeros(d.shape, F32)

        def put(where, t, colour):
            nonlocal out, far
            where = where & (t < far)
            out, far = np.where(where[..., None], colour, out), np.where(where, t, far)
        tw, x, y = upright(-62)
        light = .62 + .30 * np.clip(y / 80, 0, 1) + self.sun[2] * smooth(x * self.sun[1] + y * .8 + self.sun[0], -18, 18) + 0
        halo = np.exp(-((x / (self.w * .9)) ** 2 + ((y - self.h * .6 - self.drop) / (self.h * 1.0)) ** 2))
        wall = self.tint * (room * light[..., None] * look(self.wall[..., None], (x + 160) * self.wk, (y + 20) * self.wk) + glow * .05 * halo[..., None])
        sx, sy = x - self.socket[0], y - self.socket[1]
        plate = box(sx, sy, 4.3, 4.3, .5)
        holes = np.minimum(box(sx - 1, sy - 1.3, .3, .75, .1), np.minimum(box(sx + 1, sy - 1.3, .3, .75, .1), box(sx, sy + 1.6, .25, .7, .1)))
        wall = wall * (1 - .35 * np.exp(-np.maximum(plate, 0) / .5))[..., None]
        wall = np.where((plate < 0)[..., None], np.array([.70, .69, .66], F32) * room * light[..., None] * np.where(holes < 0, .12, 1)[..., None], wall)
        put(tw < 1e8, tw, wall)
        # desk, with what stands on it leaving a shade
        t, x, s = level(self.drop)
        if lap:
            shade = .70 * np.exp(-np.maximum(box(x, s - 10.7, self.w / 2 + self.side, 10.8, 1), 0) / 1.0)
        else:
            shade = .72 * np.exp(-np.maximum(box(x, s + 3.5, 12, 10.5, 2), 0) / .9) + .30 * np.exp(-np.maximum(box(x, s + 2, self.w / 2, 7, 3), 0) / 9)
            shade = np.maximum(shade, .6 * np.exp(-np.maximum(box(x + 3, s - 18.8, 14.75, 5.8, .8), 0) / .7))
        for ox, os, r in ((self.mug[0], self.mug[1], 4.2), (self.books[0], self.books[1], 11)):
            shade = np.maximum(shade, .62 * np.exp(-np.maximum(np.hypot(x - ox, (s - os) * (1 if r < 5 else 2)) - r, 0) / 1.6))
        lit = room * (1 - np.minimum(shade, .92))[..., None] + glow * (.24 * np.exp(-np.hypot(np.maximum(s, 0), np.maximum(np.abs(x) - self.w / 3, 0)) / 15))[..., None]
        fresnel = .05 + .5 * np.clip(1 - np.abs(dn) / np.linalg.norm(d, axis=-1), 0, 1) ** 4
        put((s > -62) & (t < 1e8), t, look(self.desk, (x + 75) * self.dk, (s + 62) * self.dk) * lit + (self.tint * room * .5 * fresnel[..., None]))
        # a mug, some books, cables
        cx, cs, tone = self.mug
        t, x, y = upright(cs)
        q = np.clip((x - cx) / 4.1, -1, 1)
        ring = np.abs(np.hypot((x - cx - 4.6), (y - 5) * .8) - 2.1) < .55
        put(((np.abs(x - cx) < 4.1) & (y > 0) & (y < 9.6 + .5 * (1 - q * q))) | (ring & (x > cx + 4)), t, tone * room * (.35 + .75 * np.clip(1 - (q + .35 * np.sign(self.sun[1])) ** 2, 0, 1) + .9 * np.exp(-((q + .5) / .07) ** 2) * smooth(y, 1, 3))[..., None] * (1 - .5 * np.exp(-np.maximum(y, 0) / .6))[..., None])
        cx, cs, tones, slip, tops = self.books
        t, x, y = upright(cs)
        for i in range(4):
            low = tops[i - 1] if i else 0
            f = (y - low) / (tops[i] - low)
            put((np.abs(x - cx - slip[i]) < 11.5) & (f > 0) & (f < 1), t, tones[i] * room * (.35 + .5 * np.clip(f * (1 - f) * 5, 0, 1))[..., None])
        if not lap:
            t, x, y = upright(-9)
            way = self.cable[0] + 3 * np.sin(y / 5 + self.cable[1])
            put((np.abs(x - way) < .3) & (y > 0) & (y < 24), t, np.array([.012, .012, .013], F32) * room)
            t, x, y = upright(-6)                       # neck, in the shade of the panel
            put((np.abs(x) < 3.3) & (y > 0) & (y < 30), t, np.array([.055, .055, .058], F32) * room * ((.20 + .8 * smooth(self.drop - y, .5, 7)) * (1.1 - .35 * np.abs(x / 3.3) ** 3))[..., None] * (1 - .5 * np.exp(-np.maximum(y - .6, 0) / .5))[..., None])
            for drop, c in ((self.drop - .15, .35), (self.drop - .6, 1)):          # base: its edge, then its top
                t, x, s = level(drop)
                e = box(x, s + 3.5, 12, 10.5, 2)
                put(e < 0, t, np.array([.060, .060, .064], F32) * room * (c * (1 - .72 * np.exp(-np.maximum(box(x, s + 6, 3.4, .8, .3), 0) / 1.6)) * (1 - .35 * smooth(-s, 0, 8)) * (1 + 1.6 * smooth(e, -.22, -.05)))[..., None] + glow * .010 * c)
            for drop, c in ((self.drop - .3, .4), (self.drop - 1.5, 1)):
                t, x, s = level(drop)
                put(box(x + 3, s - 18.8, 14.75, 5.8, .7) < 0, t, look(self.keys, (x + 17.75) * self.kk, (s - 13) * self.kk) * (room + glow * (.20 * np.exp(-np.maximum(s, 0) / 20))[..., None]) * c)
        else:
            for drop, c in ((.75, .30), (0, 1)):
                t, x, s = level(drop)
                e = box(x, s - 10.65, self.w / 2 + self.side, 10.85, .95)
                s = np.clip(s, -1, 60)
                lit = room * (1 - .80 * np.exp(-np.maximum(s, 0) / .7))[..., None] + glow * (.70 * np.exp(-np.maximum(s, 0) / 8) * smooth(s, .2, 2.2) * (1 - .5 * smooth(np.abs(x), self.w * .3, self.w * .55)))[..., None]
                deck = look(self.keys, (x + self.w / 2 + self.side) * self.kk, np.maximum(s, 0) * self.kk)
                put(e < 0, t, deck * lit * c * (1 + .5 * smooth(e, -.12, -.03))[..., None])
            t, x, s = level(-.12)                       # hinge
            put((np.abs(x) < self.w * .39) & (np.abs(s - .1) < .42), t, np.array([.010, .010, .011], F32) * room * (1 + 1.4 * np.exp(-((s - .28) / .10) ** 2))[..., None])
        return out, far

    def housing(self, C, d, room, glow, mirror):
        """The frame round the screen: colour and whether the ray hits it."""
        dz = np.where(np.abs(d[..., 2]) < 1e-6, -1e-6, d[..., 2])
        t = -C[2] / dz
        X, Y = C[0] + t * d[..., 0], C[1] + t * d[..., 1]
        e, hit = self.rect(X, Y), np.zeros(d.shape[:-1], bool)
        out = np.zeros(d.shape, F32)
        shell = self.metal if self.lap else np.array([.040, .040, .043], F32)
        for z in np.linspace(self.thick, 0, 7)[:-1]:        # the edge of the panel, seen at an angle
            q = (-z - C[2]) / dz
            x, y = C[0] + q * d[..., 0], C[1] + q * d[..., 1]
            f = self.rect(x, y)
            up = np.clip(-y / self.h, -.5, .5)
            out = np.where((f < 0)[..., None], shell * room * (.42 + .5 * up + .35 * (1 - z / self.thick))[..., None], out)
            hit |= f < 0
        glass = np.array([.0045, .0045, .005], F32) * room + mirror
        near = np.maximum(np.abs(X) - self.w / 2, np.abs(Y) - self.h / 2)          # distance from the lit part
        glass = glass + glow * (.010 * np.exp(-np.maximum(near, 0) / .25))[..., None]
        if self.lap:
            r = np.hypot(X, Y + self.h / 2 + self.top / 2)
            glass = np.where((r < .17)[..., None], np.array([.010, .012, .020], F32) * room + mirror * .4, glass)
            glass = np.where((np.hypot(X + .05, Y + self.h / 2 + self.top / 2 + .05) < .045)[..., None], np.array([.16, .19, .26], F32) * room, glass)
            glass = np.where((np.hypot(X - .75, Y + self.h / 2 + self.top / 2) < .06)[..., None], np.array([.002, .002, .002], F32), glass)
            rim = [(-.05, shell * room * (.75 + .9 * np.clip(.5 - Y / self.h + .5 * X / self.w * self.sun[1], 0, 1))[..., None]), (-.13, np.array([.004, .004, .004], F32) * room)]
        else:
            plastic = np.array([.034, .034, .036], F32) * room * (1 + .12 * np.clip(-Y / self.h, -.5, .5))[..., None] + mirror * .35 + glow * (.012 * np.exp(-np.maximum(near, 0) / .35))[..., None]
            glass = np.where((near > .28)[..., None], plastic, glass * .8)
            glass = np.where((np.abs(near - .28) < .035)[..., None], plastic * .15, glass)
            led = np.hypot(np.maximum(np.abs(X - self.w / 2 + 1.6) - .2, 0), Y - self.h / 2 - 1.2)
            glass = glass + np.array([.45, .75, 1.], F32) * (.9 * smooth(-led, -.09, -.03) + .05 * np.exp(-led / .18))[..., None]
            rim = [(-.05, shell * room * (.9 + 2 * np.clip(.5 - Y / self.h, 0, 1))[..., None])]
        for lim, c in reversed(rim):
            glass = np.where((e > lim)[..., None], c, glass)
        return np.where((e < 0)[..., None], glass, out), hit | (e < 0)


# ---- the viewer, seen in the glass ----

def curve(points, n=8):
    """Closed smooth line through the points (Catmull-Rom)."""
    p, out = np.asarray(points, float), []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return out


class Mirror:
    """A picture of what the dark glass reflects towards the lens, on the plane of the screen.

    The lens sees itself straight in front of it. Anything z cm behind the lens is as far behind the glass as in front of it,
    so it shows up smaller by D / (2D + z)."""
    K = 18

    def __init__(self, dev, C, room, glow, rng, wide, roll):
        k, self.x0, self.y0 = self.K, -dev.w / 2 - 3, -dev.h / 2 - 3
        self.size = (int((dev.w + 6) * k), int((dev.h + 6) * k))
        self.C, self.D, self.rng, self.roll = C, C[2], rng, roll
        w, h = self.size
        yy = np.linspace(0, 1, h, dtype=F32)[:, None, None]
        self.im = np.broadcast_to(np.array([.62, .59, .54], F32) * room * (1.12 - .45 * yy), (h, w, 3)).copy()
        self.paint(room, glow, wide)
        im = blur(self.im, (.095 if dev.lap else .22) * k)               # a laptop is glossy, a monitor is matt
        shift = int(.09 * k)
        im = .74 * im + .26 * np.roll(im, (shift, shift // 2), (0, 1))      # front and back of the glass
        self.im = (im * (.060 if dev.lap else .042) + (0 if dev.lap else .010) * room).astype(F32)

    def at(self, x, y, z=0.):
        if z < 3:                                       # what is in the hands tilts with the photo
            c, s = math.cos(self.roll), math.sin(self.roll)
            x, y = x * c - y * s, x * s + y * c
        s = self.D / (2 * self.D + z)
        return ((self.C[0] + x * s - self.x0) * self.K * 2, (self.C[1] + y * s - self.y0) * self.K * 2)

    def mask(self, blur, draw):
        m = Image.new("L", (self.size[0] * 2, self.size[1] * 2))
        draw(ImageDraw.Draw(m))
        return np.asarray(m.resize(self.size, Image.BOX).filter(ImageFilter.GaussianBlur(blur * self.K)), F32)[..., None] / 255

    def put(self, blur, colour, draw, add=False):
        m = self.mask(blur, draw)
        self.im = self.im + m * colour if add else self.im * (1 - m) + m * colour

    def round_light(self, x, y, a, b, z, room, glow):
        """Light on an egg of half-width a and half-height b: the lamp is above, the screen in front and a little below."""
        (u0, v0), (u1, v1) = self.at(x, y, z), self.at(x + a, y + b, z)
        v, u = np.mgrid[0:self.size[1], 0:self.size[0]].astype(F32) * 2
        u, v = (u - F32(u0)) / F32(u1 - u0), (v - F32(v0)) / F32(v1 - v0)
        far = np.maximum(np.sqrt(u * u + v * v), 1e-3)
        u, v = u / np.maximum(far, 1), v / np.maximum(far, 1)
        out = np.sqrt(np.maximum(1 - u * u - v * v, 0))
        above, front = np.clip(.45 * out - .75 * v + .30 * self.lamp * u, 0, 1), np.clip(.92 * out + .30 * v, 0, 1)
        return room * (.42 + 1.15 * above)[..., None] + glow * (.10 + .70 * front)[..., None]

    def shape(self, pts, z, blur, colour, line=0):
        def draw(d):
            p = [self.at(x, y, z) for x, y in curve(pts)]
            if line:
                d.line(p + p[:2], 255, max(1, round(line * self.D / (2 * self.D + z) * self.K * 2)), "curve")
            else:
                d.polygon(p, 255)
        self.put(blur, colour, draw)

    def limb(self, pts, blur, colour):
        """pts: x, y, z, thickness"""
        def draw(d):
            for a, b in zip(pts, pts[1:]):
                for t in np.linspace(0, 1, 40):
                    x, y, z, r = [p + (q - p) * t for p, q in zip(a, b)]
                    (u, v), s = self.at(x, y, z), r * self.D / (2 * self.D + z) * self.K
                    d.ellipse([u - s, v - s, u + s, v + s], 255)
        self.put(blur, colour, draw)

    def disc(self, d, x, y, r):
        (u, v), r = self.at(x, y), r * self.K
        d.ellipse([u - r, v - r, u + r, v + r], 255)

    def quad(self, x0, y0, x1, y1, z, blur, colour, add=False):
        self.put(blur, colour, lambda d: d.polygon([self.at(x, y, z) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], 255), add)

    def paint(self, room, glow, wide):
        r, skin = self.rng, np.array([.46, .31, .235], F32)
        front = room * .95 + glow * .55                 # light falling on what faces the screen
        # ceiling with a lamp, a door or a window, a shelf
        self.quad(-900, -900, 900, -118, 230, .25, room * .80)
        lx = r.uniform(-95, 95)
        self.lamp = lx / 95
        self.quad(lx - 48, -168, lx + 48, -140, 150, .16, np.array([13., 12.6, 11.6], F32) * room / room.mean() * .22)
        side = r.choice([-1, 1])
        if r.random() < .5:
            sky = np.array([.62, .78, 1.], F32) * room.mean() * r.uniform(2.2, 5)
            skyline = [(-58, r.uniform(-45, -5)), (r.uniform(-34, -22), r.uniform(-60, 0)), (r.uniform(-2, 8), r.uniform(-45, 5)), (r.uniform(24, 36), r.uniform(-60, 0)), (56, 0)]
            for i in (0, 1):
                self.quad(side * 120 - 58 + i * 60, -100, side * 120 - 4 + i * 60, 30, 230, .14, sky)
            for (p, y), (q, _) in zip(skyline, skyline[1:]):
                self.quad(side * 120 + p, y, side * 120 + q, 30, 230, .20, sky * r.uniform(.30, .62))
            self.quad(side * 120 - 4, -100, side * 120 + 2, 30, 230, .10, room * .35)
        else:
            self.quad(side * 125 - 46, -90, side * 125 + 46, 240, 230, .16, np.array([.27, .19, .13], F32) * room)
        self.quad(-side * 150 - 60, 20, -side * 150 + 60, 240, 220, .16, np.array([.20, .19, .19], F32) * room)
        # the phone: its lens is the origin, its back is towards the glass
        g = r.choice([-1, 1])
        a, b = (15.2, 7.4) if wide else (7.4, 15.2)
        px, py = (sorted((-1.7 * g, (a - 1.7) * g)), (-1.7, b - 1.7))
        cx = sum(px) / 2
        cloth = np.array(r.choice([[.055, .06, .075], [.10, .10, .105], [.05, .075, .06], [.17, .16, .15], [.20, .06, .055], [.38, .37, .35]]), F32)
        hx, hy, hz = cx + r.uniform(-2.5, 2.5), r.uniform(-17, -13), 26
        tilt = r.uniform(-.13, .13)
        P = lambda pts: [(hx + x - (y - 12) * tilt * (y < 12), hy + y + x * tilt * (y < 12)) for x, y in pts]
        both = lambda pts: P(pts + [(-x, y) for x, y in reversed(pts)])
        # body, then neck and head, then arms in front
        body, face = self.round_light(hx, hy + 48, 27, 34, hz + 8, room, glow), self.round_light(hx, hy - 1, 9.2, 13.5, hz, room, glow)
        strands = np.asarray(Image.fromarray(r.normal(1, .38, (5, self.size[0] // 5)).astype(F32)).resize(self.size, Image.BICUBIC))[..., None]
        self.shape(both([(6, 13.5), (13, 17.5), (20, 20.5), (24, 27), (24, 42), (22, 80)]), hz + 8, .10, cloth * body)
        self.shape(both([(4.5, 14), (8.5, 16.5), (6, 22), (1, 25)]), hz + 7, .10, cloth * front * .6)
        self.shape(both([(5.2, 5), (5.4, 13), (7, 17), (2, 21)]), hz + 4, .10, skin * face * .42)
        hair, long = np.array([.022, .018, .016], F32), r.random() < .4
        if long:
            self.shape(both([(1.5, -14), (6.5, -12.5), (9.4, -6), (10, 4), (10.8, 15), (8, 21), (4.5, 20)]), hz + 4, .07, hair * face * strands)
        self.shape(both([(1.6, 11.2), (4.6, 9), (6.6, 4), (7.6, 1.4), (8.5, -1), (8.2, -3.6), (7.3, -4.5), (7.2, -9), (3.5, -12.6)]), hz, .06, skin * face)
        for s in (-1, 1):                                # cheeks, and the shade beside the nose and under the lip
            self.shape(P([(s * 1.9, 1), (s * 4.6, .2), (s * 5.2, 2.6), (s * 3, 4.4)]), hz - 3, .16, skin * face * 1.13)
            self.shape(P([(s * .9, -1.5), (s * 1.7, 1.5), (s * 1.9, 3.4), (s * 1.1, 3.2)]), hz - 4, .10, skin * face * .84)
        self.shape(P([(-1.9, 7.9), (0, 7.5), (1.9, 7.9), (0, 8.6)]), hz - 4, .12, skin * face * .82)
        fringe = [(7.7, -2.5), (6.5, -5.8), (3.5, -7.2 if not long else -6), (.5, -6.4), (-3, -7.6), (-6.4, -5.6), (-7.7, -2.5), (-8.1, -8), (-5.6, -12.6), (0, -14.2), (5.6, -12.8), (8.1, -8)]
        fringe = [(x + r.uniform(-.45, .45), y + r.uniform(-.7, .7) * (y > -8)) for x, y in fringe]
        self.shape(P(fringe), hz - 1, .09, hair * face * strands * 1.15)
        for s in (-1, 1):
            self.shape(P([(s * 1.4, -1.6), (s * 3.2, -2.5), (s * 5, -1.5), (s * 3.2, -.2)]), hz - 4, .14, skin * face * .62)
            self.shape(P([(s * 1.3, -3.1), (s * 3.3, -3.9), (s * 5.3, -2.9), (s * 3.3, -3.1)]), hz - 4, .09, hair * face * 3.4)
        self.shape(P([(-1.5, 3), (0, 2.2), (1.5, 3), (0, 3.7)]), hz - 5, .13, skin * face * .78)
        self.shape(P([(-2.4, 6.2), (0, 5.8), (2.4, 6.2), (0, 6.7)]), hz - 4, .12, skin * face * np.array([.80, .62, .60], F32))
        if r.random() < .55:                             # glasses, with the screen in them
            for s in (-1, 1):
                rim = [(s * 1.1, -2.4), (s * 3.2, -2.7), (s * 5.5, -2.5), (s * 5.7, -.9), (s * 4.9, .9), (s * 2.9, 1.1), (s * 1.4, .5)]
                self.shape(P(rim), hz - 5, .06, skin * face * .8 + glow * .05)
                self.shape(P(rim), hz - 5, .03, hair * front, line=.32)
            self.limb([(hx - 1.2, hy - 1.7, hz - 5, .16), (hx + 1.2, hy - 1.7, hz - 5, .16)], .03, hair * front)
        low = {s: r.uniform(-.9, 1.3) for s in (-1, 1)}
        for s in (-1, 1):
            grip = (max(px) if s > 0 else min(px), sum(py) / 2 + (0 if wide else 4) + low[s])
            self.limb([(hx + s * 20, hy + 26, hz + 5, 5.6), (hx + s * (26 + low[s] * 2), hy + 40 + low[s] * 2, 14, 5), (grip[0] + s * 7, grip[1] + 10, 6, 3.6)], .08, cloth * body * 1.3)
            self.limb([(grip[0] + s * 6.4, grip[1] + 9, 6, 2.9), (grip[0] + s * 2.6, grip[1] + 2.5, 2, 3.4)], .06, skin * front * .95)
        phone = [(x + 1.05 * math.cos(q), y + 1.05 * math.sin(q)) for x, y, a0 in ((px[1] - 1.05, py[1] - 1.05, 0), (px[0] + 1.05, py[1] - 1.05, 1), (px[0] + 1.05, py[0] + 1.05, 2), (px[1] - 1.05, py[0] + 1.05, 3)) for q in np.linspace(a0, a0 + 1, 7) * math.pi / 2]
        back = np.array(r.choice([[.62, .62, .64], [.70, .64, .55], [.42, .52, .62], [.10, .10, .11]]), F32)
        self.put(.03, back * front, lambda d: d.polygon([self.at(x, y) for x, y in phone], 255))
        for s in (-1, 1):                                # fingers round its back
            ex = max(px) if s > 0 else min(px)
            slope = r.uniform(-.22, .22)
            for i in range(4 if wide else 3):
                y = py[0] + (1.3 + 1.5 * i if wide else 6.5 + 1.7 * i) + low[s] * .7
                reach = (2.7 - .35 * abs(i - 1)) * (1 if wide else .7) * r.uniform(.8, 1.2)
                joint, tip = (ex - s * reach * .45, y + .15 + slope * .5, -.9, .80), (ex - s * reach, y + slope * 1.6, -.6, .66)
                self.limb([(ex + s * .3, y + .75, 0, .8), (joint[0], joint[1] + .45, 0, .8), (tip[0], tip[1] + .4, 0, .66)], .09, back * front * .45)      # the shade it casts
                self.limb([(ex + s * 1.3, y + .6, 0, .9), joint, tip], .045, skin * front * (1.0 - .09 * i))
        for x, y in ((0, 0), (0, 2.6), (2.3 * g, 1.3)):
            self.put(.02, np.array([.008, .008, .010], F32) * front, lambda d: self.disc(d, x, y, .72))
            self.put(.02, np.array([.25, .27, .34], F32) * front, lambda d: self.disc(d, x - .3, y - .3, .2), add=True)

    def __call__(self, X, Y):
        return look(self.im, (X - self.x0) * self.K, (Y - self.y0) * self.K)


# ---- the camera ----

def jpeg(photo, quality=88):
    f = io.BytesIO()
    photo.save(f, "JPEG", quality=quality, comment=b"gufa-jieping: simulated photo of a screen")
    return f.getvalue()


def turn(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axis])


SCREENS = (4 / 3, 1.5, 1.538, 1.547, 1.6, 16 / 9, 2.37, 2.389)


def opaque(image):
    """Upright, eight bits, and white where it was see-through."""
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I"):
        image = Image.fromarray(np.clip(np.asarray(image, np.float64) / 257, 0, 255).astype(np.uint8))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    return image.convert("RGB")


def is_whole(image):
    """Does this look like a picture of an entire screen?"""
    return image.width >= 1200 and min(abs(image.width / image.height / a - 1) for a in SCREENS) < .004


def shoot(image, style="稳拍", device=None, thumb=False, seed=None, whole=None):
    """image: a PIL picture of the screen, or of part of it. Returns the photo and the figures behind it."""
    s, rng = STYLES[style], np.random.default_rng(seed)
    image = opaque(image)
    bare = not (is_whole(image) if whole is None else whole)                    # part of a screen: nothing but that part
    bare = bare or min(image.size) < 100 or not .4 < image.width / image.height < 4         # nor is there a screen of such a shape
    k = min(1, 1920 / image.width, 1920 / image.height)
    if bare:                                                                  # a small part is shown by finer pixels
        k = max(k, min(4, 1300 / max(image.size)))
    pw, ph = max(2, round(image.width * k)), max(2, round(image.height * k))
    screen = linear(image.resize((pw, ph), Image.LANCZOS) if k != 1 else image)
    aspect = pw / ph
    lap = rng.random() < .65 and (bare or 1.3 < aspect < 1.9)
    dev = Device(device or ("笔记本" if lap else "显示器"), 1.6 if bare else aspect, rng, bare)
    if bare:
        dev.w, dev.h = (dev.w * v / k / max(1920, *image.size) for v in (pw, ph))
        m = max(24, int(.12 * max(pw, ph)))                                   # past the edge there is more of the same colour
        whole_, screen = screen, np.empty((ph + 2 * m, pw + 2 * m, 3), F32)
        screen[:] = np.median(np.concatenate([whole_[0], whole_[-1], whole_[:, 0], whole_[:, -1]]), 0)
        screen[m:-m, :m], screen[m:-m, -m:] = np.median(whole_[:, 0], 0), np.median(whole_[:, -1], 0)
        screen[:m, m:-m], screen[-m:, m:-m] = np.median(whole_[0], 0), np.median(whole_[-1], 0)
        screen[m:-m, m:-m] = whole_
    else:
        m = 0
    near = lambda v: v * rng.uniform(.6, 1.35) * rng.choice([-1, 1])
    yaw, pitch, roll = near(s["yaw"]), near(s["pitch"]), near(s["roll"])
    if bare:
        yaw, pitch, roll = yaw * .8, pitch * .8, roll * .6
    else:
        pitch = abs(pitch)
    close = s["fill"] > 1
    frame = float(np.clip(aspect, .4, 3)) if bare else 4 / 3
    fw, fh = (.80, .80 / frame) if frame >= 1 else (.80 * frame, .80)          # the frame, for a focal length of .8 of its long side
    fw, fh = 1.25 * fw, 1.25 * fh                                             # now for a focal length of .8
    R = turn("y", yaw) @ turn("x", -pitch)
    a = math.radians(roll)
    right, down, ahead = R @ [math.cos(a), math.sin(a), 0], R @ [-math.sin(a), math.cos(a), 0], R @ [0, 0, -1]
    room_below = 0 if bare else (dev.chin - dev.top) / 2 + (1.3 if dev.lap else 1.8)
    aim = np.array([rng.uniform(-.012, .012) * dev.w, rng.uniform(-.012, .012) * dev.h + room_below, 0])
    if close:                                                                 # too close to fit: the top left matters most
        aim = np.array([-(1 - .92 / s["fill"]) * dev.w / 2, -(1 - .85 / s["fill"]) * dev.h / 2, 0])
    D = .8 * max(dev.w / fw, dev.h / fh) / (s["fill"] if not bare else max(1, s["fill"] * .87))
    if not close:                                                             # step back until all of it is in the picture
        for _ in range(60):
            corners = np.array([[x * dev.w / 2, y * dev.h / 2, 0] for x in (-1, 1) for y in (-1, 1)]) - (aim - ahead * D)
            q = np.abs(corners @ np.stack([right / fw, down / fh], 1)) * .8 / (corners @ ahead)[:, None]
            if q.max() < .5 * (.985 if bare else .99):
                break
            D *= 1.01
    # one photosite to a pixel of the screen: there the two grids beat in the widest bands
    long = rng.uniform(.985, 1.015) * pw / dev.w * D / .8
    if long > 2400 and not bare:
        k = 2400 / long
        pw, ph, long = round(pw * k), round(ph * k), 2400
        screen = linear(image.resize((pw, ph), Image.LANCZOS))
    W, H = (max(4, int(v / max(fw, fh) * long) // 4 * 4) for v in (fw, fh))
    F = .8 * max(W, H)
    if D < 16:                                                                # a phone cannot focus any closer, so it zooms in
        F, D = F * 16 / D, 16.
    C = (aim - ahead * D).astype(F32)
    right, down, ahead = (right / F).astype(F32), (down / F).astype(F32), ahead.astype(F32)
    room = np.array([1.06, 1., .91], F32) * rng.uniform(.20, .42)
    mean = screen.mean((0, 1))
    gain = float(np.clip(.60 / (mean.mean() + .12), .70, 2.9))                # what the phone's metering does
    mirror = Mirror(dev, C, room, mean, rng, W >= H, a)
    lamp = None
    if rng.random() < .6:                                                     # a lamp, smeared by the surface of the screen
        lamp = (rng.uniform(-.1, .36) * dev.w, rng.uniform(-.36, -.12) * dev.h, rng.uniform(.09, .12) * dev.w, rng.uniform(.2, .5), rng.uniform(.35, .6) / gain ** 1.5)
    shake, turnby = s["shake"] * rng.uniform(.8, 1.3) * W / 2000, rng.uniform(0, 2 * math.pi)
    barrel, bend = rng.uniform(.025, .045), rng.uniform(-.8, .8)
    N = 6
    n = N * N
    t = (np.arange(n) + .5) / n
    psf = .42 * np.sqrt(-2 * np.log(1 - t * .98)) * np.exp(2j * np.pi * rng.permutation(n) * .61803)
    path = rng.permutation(n) / n - .5
    sx, sy = shake * (math.cos(turnby) * path + math.sin(turnby) * bend * (path ** 2 - .08)), shake * (math.sin(turnby) * path - math.cos(turnby) * bend * (path ** 2 - .08))
    dx, dy = (np.arange(n) % N + .5) / N - .5 + psf.real + sx, (np.arange(n) // N + .5) / N - .5 + psf.imag + sy

    order = np.argsort(path)

    def rays(x, y):
        x, y = x - W / 2, y - H / 2
        q = 1 + barrel * (x * x + y * y) / max(W, H) ** 2
        return x * q, y * q

    def on_screen(x, y):
        x, y = rays(x, y)
        q = C[2] / -(ahead[2] + x * right[2] + y * down[2])
        return C[0] + q * (ahead[0] + x * right[0] + y * down[0]), C[1] + q * (ahead[1] + x * right[1] + y * down[1])

    def strip(y0):
        yy, xx = np.mgrid[y0:min(y0 + 64, H), 0:W].astype(F32) + F32(.5)
        light, cover = np.zeros(xx.shape + (3,), F32), np.zeros(xx.shape, F32)
        for ox, oy in zip(dx.astype(F32), dy.astype(F32)):
            X, Y = on_screen(xx + ox, yy + oy)
            u, v = (X / dev.w + F32(.5)) * pw + m, (Y / dev.h + F32(.5)) * ph + m
            i, j = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
            c = (u - i) * 3
            sub = c.astype(np.int32)
            c -= sub
            v -= j
            on = (c > .12) & (c < .88) & (v > .08) & (v < .92)
            if not bare:
                inside = (i >= 0) & (i < pw) & (j >= 0) & (j < ph)
                cover += inside
                on &= inside
            hit = np.nonzero(on)
            i, j, sub = np.clip(i[hit], 0, screen.shape[1] - 1), np.clip(j[hit], 0, screen.shape[0] - 1), np.minimum(sub[hit], 2)
            light[hit[0], hit[1], sub] += screen[j, i, sub]
        X, Y = on_screen(xx, yy)
        slant = C[2] / np.sqrt((X - C[0]) ** 2 + (Y - C[1]) ** 2 + C[2] ** 2)     # panels dim off their axis
        light *= (3 / (.76 * .84) / n * slant ** 1.3)[..., None]
        cover = cover / n if not bare else cover + 1
        seen = mirror(X, Y)
        if shake > 2:                                                         # the reflection is smeared along with the rest
            for o in range(8):
                X, Y = on_screen(xx + F32(sx[order[o * n // 8]]), yy + F32(sy[order[o * n // 8]]))
                seen = seen * F32(o / (o + 1)) + mirror(X, Y) * F32(1 / (o + 1))
            X, Y = on_screen(xx, yy)
        if lamp:
            lx, ly, size, tilt, power = lamp
            a, b = (X - lx) * math.cos(tilt) + (Y - ly) * math.sin(tilt), (Y - ly) * math.cos(tilt) - (X - lx) * math.sin(tilt)
            e, soft = box(a, b, size * .85, size * .17, size * .10) / size, .12 if dev.lap else .18
            seen = seen + (power * (.62 * smooth(-e, -soft, soft) + .38 * np.exp(-np.maximum(e, 0) / .22)))[..., None] * np.array([.95, 1, 1.05], F32)
        return light + seen * cover[..., None], cover
    with ThreadPoolExecutor(min(12, os.cpu_count() or 4)) as pool:
        light, cover = (np.concatenate(v) for v in zip(*pool.map(strip, range(0, H, 64))))
        if not bare:
            # the rest has no fine grid to it, so fewer rays do; what is out of focus is blurred by its distance
            left = np.nonzero(cover < 1)                                      # the screen itself has been done

            def around(at):
                yy, xx = (v[at:at + 60000] for v in left)
                body, solid, back, deep = np.zeros((yy.size, 3), F32), np.zeros(yy.size, F32), np.zeros((yy.size, 3), F32), np.full(yy.size, D, F32)
                x0, y1 = xx.astype(F32), yy.astype(F32)
                spots = [(i / 7 - .5, .25 + .5 * (i % 2), .25 + .5 * (i // 2 % 2)) for i in range(8)] if shake > 4 else [(0, x, y) for x in (.25, .75) for y in (.25, .75)]
                n, rest = len(spots), []
                for p, ox, oy in spots:
                    x, y = rays(x0 + F32(ox + math.cos(turnby) * shake * p), y1 + F32(oy + math.sin(turnby) * shake * p))
                    d = ahead + x[..., None] * right + y[..., None] * down
                    X, Y = on_screen(x0 + F32(ox), y1 + F32(oy))
                    c, hit = dev.housing(C, d, room, mean, mirror(X, Y))
                    body, solid = body + c * hit[..., None], solid + hit
                    rest.append(d)
                free = solid < n                                              # and nothing shows behind the housing
                if free.any():
                    seen = [dev.room(C, d[free], room, mean) for d in rest]
                    back[free], deep[free] = sum(b for b, _ in seen) / n, sum(z for _, z in seen) / n
                return body / n, solid / n, back, deep
            found = zip(*pool.map(around, range(0, left[0].size, 60000)))
            body, solid, back, deep = (np.full((H, W) + e, v, F32) for e, v in (((3,), 0), ((), 1), ((3,), 0), ((), D)))
            for whole_, a in zip((body, solid, back, deep), found):
                whole_[left] = np.concatenate(a)
            steps, open_ = [0, 1.5, 3, 6, 12, 24], (1 - solid)[..., None]

            both = np.concatenate([back * open_, open_], 2)

            def soft(q):
                v = blur(both, q)
                v[..., :3] /= np.maximum(v[..., 3:], 1e-3)
                return v[..., :3]
            layers = [back, *pool.map(soft, steps[1:])]
    if not bare:
        wide = .36 / 4 * np.abs(deep - D) / deep * F / D * 1.15              # aperture .36 cm across
        mixed = np.zeros_like(back)
        for i, q in enumerate(steps):
            lo, hi = steps[max(i - 1, 0)], steps[min(i + 1, 5)]
            up = np.clip((wide - lo) / max(q - lo, 1e-6), 0, 1) if i else 1
            mixed += layers[i] * (up * (1 - (np.clip((wide - q) / max(hi - q, 1e-6), 0, 1) if i < 5 else 0)))[..., None]
        light += (body + mixed * open_) * (1 - cover)[..., None]
        small = light.reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3))
        spill = sum(blur(small, q * W / 2000 / 4) * v for q, v in ((11, .035), (45, .030), (150, .022)))
        del body, solid, back, deep, layers, mixed, open_, wide, both
        light = light * .913 + np.repeat(np.repeat(spill, 4, 0), 4, 1)           # stray light in a smudged lens
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    L = max(W, H)
    x, y = (xx - W / 2) / L, (yy - H / 2) / L
    if thumb:
        way, inn, fat, soft = rng.uniform(.35, 1.1), rng.uniform(.10, .16), rng.uniform(.065, .085), rng.uniform(.008, .014)
        fx, fy = x - W / L / 2 - .06, y - H / L / 2 - rng.uniform(-.06, .03)
        q = np.clip(-(fx * math.cos(way) + fy * math.sin(way)) / inn, 0, 1)
        e = np.hypot(fx + inn * q * math.cos(way), fy + inn * q * math.sin(way)) - fat * (1 - .16 * q * q)
        tip = 1 / (1 + np.exp(np.clip(e / soft, -30, 30)))[..., None]
        light = light * (1 - tip) + tip * np.array([.42, .20, .13], F32) * (.45 + np.clip(-e / .075, 0, 1) + 3 * np.clip(-fy, -.05, .15))[..., None] * (room.mean() + .3 * mean.mean()) * 2
    light *= gain * (1 - .55 * (x * x + y * y))[..., None]
    # one colour per photosite, noise, then the missing two are filled in
    red, blue = np.zeros((H, W), F32), np.zeros((H, W), F32)
    red[0::2, 0::2] = blue[1::2, 1::2] = 1
    raw = light[..., 1].copy()
    raw[0::2, 0::2], raw[1::2, 1::2] = light[0::2, 0::2, 0], light[1::2, 1::2, 2]
    del light, x, y
    raw = np.clip(raw, 0, 1.15)
    raw += rng.standard_normal(raw.shape, F32) * np.sqrt(raw * .0007 * gain + .000014 * gain * gain)

    def spread(a):
        a = np.pad(a, 1, mode="reflect")
        a = a[:-2] + 2 * a[1:-1] + a[2:]
        return a[:, :-2] + 2 * a[:, 1:-1] + a[:, 2:]
    rgb = np.stack([spread(raw * a) / spread(a) for a in (red, 1 - red - blue, blue)], 2)
    rgb = np.clip(rgb, 0, None)
    rgb = np.where(rgb > .85, .85 + .15 * (1 - np.exp(-(rgb - .85) / .15)), rgb)      # highlights roll off
    lit, fix = rgb[::4, ::4][cover[::4, ::4] > .99], np.ones(3, F32)
    X, Y = on_screen(xx[::4, ::4] + F32(.5), yy[::4, ::4] + F32(.5))
    u, v = ((X / dev.w + .5) * pw + m).astype(np.int32), ((Y / dev.h + .5) * ph + m).astype(np.int32)
    seen = screen[np.clip(v, 0, screen.shape[0] - 1), np.clip(u, 0, screen.shape[1] - 1)][cover[::4, ::4] > .99].mean(0)
    for _ in range(4):                                                        # white balance, set by the screen
        cast = np.minimum(lit * fix, 1).mean(0) / (seen + .02)
        fix *= np.clip(cast[1] / cast, .8, 1.25)
    rgb = rgb * fix * np.array([rng.uniform(.93, .99), 1, rng.uniform(1.01, 1.08)], F32)
    grey = rgb @ np.array([.3, .59, .11], F32)
    calm = (.65 * (1 - smooth(blur(grey, 2.5), .02, .10)))[..., None]
    tint = rgb - grey[..., None]
    rgb = grey[..., None] + tint * (1 - calm) + blur(tint, .95) * calm
    v = srgb(rgb)
    v = np.clip(v + .12 * v * (1 - v) * (2 * v - .9), 0, 1)                   # phones like contrast, and colour
    grey = v.mean(2, keepdims=True)
    v = np.clip(grey + (v - grey) * 1.06, 0, 1)
    photo = Image.fromarray((v * 255 + .5).astype(np.uint8)).filter(ImageFilter.UnsharpMask(1.2, 30, 2))
    if max(photo.size) < 1000:
        k = 1000 / max(photo.size)
        photo = photo.resize((round(photo.width * k), round(photo.height * k)), Image.BICUBIC)
    for i in range(s.get("copies", 0)):                                       # each hand it passes through shrinks it and saves it again
        shrink = rng.uniform(.66, .78)
        photo = Image.open(io.BytesIO(jpeg(photo.resize([max(1, int(v * shrink)) for v in photo.size], Image.BILINEAR), int(rng.integers(48, 58)) - 12 * i)))
    return photo, dict(style=style, device="" if bare else dev.kind, roll=float(roll), yaw=float(yaw), pitch=float(pitch), shake=float(shake), size=photo.size)


# ---- taking the screenshot, and handing over the photo ----

MAC, WINDOWS = sys.platform == "darwin", sys.platform == "win32"


def under_mouse(cg):
    """screencapture's option for the display the mouse is on."""
    class Rect(ctypes.Structure):
        _fields_ = [(n, ctypes.c_double) for n in "xywh"]

    class Point(ctypes.Structure):
        _fields_ = [(n, ctypes.c_double) for n in "xy"]
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cg.CGEventCreate.restype, cg.CGEventCreate.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
    cg.CGEventGetLocation.restype, cg.CGEventGetLocation.argtypes = Point, [ctypes.c_void_p]
    cg.CGDisplayBounds.restype, cg.CGDisplayBounds.argtypes = Rect, [ctypes.c_uint32]
    cg.CGGetDisplaysWithPoint.argtypes = [Point, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
    event, found, n = cg.CGEventCreate(None), ctypes.c_uint32(), ctypes.c_uint32()
    if not event:
        return ["-m"]
    where = cg.CGEventGetLocation(event)
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease(event)
    if cg.CGGetDisplaysWithPoint(where, 1, ctypes.byref(found), ctypes.byref(n)) or not n.value or found.value == cg.CGMainDisplayID():
        return ["-m"]
    b = cg.CGDisplayBounds(found)
    return ["-R%d,%d,%d,%d" % (b.x, b.y, b.w, b.h)]


def grab(area):
    """A picture of the screen, or None if the user backed out."""
    if MAC:
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGPreflightScreenCaptureAccess.restype = cg.CGRequestScreenCaptureAccess.restype = ctypes.c_bool
        if not cg.CGPreflightScreenCaptureAccess():
            cg.CGRequestScreenCaptureAccess()
            raise RuntimeError("没有录屏权限。到“系统设置 → 隐私与安全性 → 录屏与系统录音”里允许你用的终端，再重开终端")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, "s.png")
            if area:
                cg.CGEventSourceFlagsState.restype = ctypes.c_uint64
                for _ in range(300):
                    if not cg.CGEventSourceFlagsState(0) & 0x40000:           # with Control held it would go to the clipboard instead
                        break
                    time.sleep(.03)
                else:
                    raise RuntimeError("Control 一直按着")
            subprocess.run(["screencapture", *(["-i", "-o"] if area else ["-C", *under_mouse(cg)]), str(f)], check=False)
            if not f.exists():
                return None
            with Image.open(f) as im:
                im.load()
                return im
    if not WINDOWS:
        raise RuntimeError("Linux 上请先截好图，再运行 gufa.py 图片")
    from ctypes import wintypes
    u = ctypes.windll.user32
    if not area:
        class Info(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("all", wintypes.RECT), ("work", wintypes.RECT), ("flags", wintypes.DWORD)]
        at, info = wintypes.POINT(), Info(ctypes.sizeof(Info))
        u.MonitorFromPoint.restype, u.MonitorFromPoint.argtypes = ctypes.c_void_p, [wintypes.POINT, wintypes.DWORD]
        u.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.POINTER(Info)]
        if u.GetCursorPos(ctypes.byref(at)) and u.GetMonitorInfoW(u.MonitorFromPoint(at, 2), ctypes.byref(info)):
            b = info.all
            return ImageGrab.grab((b.left, b.top, b.right, b.bottom), all_screens=True)
        return ImageGrab.grab()
    count = u.GetClipboardSequenceNumber
    before = count()
    subprocess.run(["explorer.exe", "ms-screenclip:"], check=False)          # the system's own selection, it ends up on the clipboard
    for _ in range(150):
        time.sleep(.2)
        if count() != before:
            before = count()
            time.sleep(.2)
            try:
                im = ImageGrab.grabclipboard()
            except OSError:                                                   # still being written
                before = None
                continue
            if isinstance(im, Image.Image):                                   # anything else is some other program's
                return im
    raise RuntimeError("30 秒没等到截图")


def copy(photo, path):
    if MAC:
        with tempfile.TemporaryDirectory() as d:
            photo.save(Path(d, "p.tiff"))
            subprocess.run(["osascript", "-e", COPY, str(path), str(Path(d, "p.tiff"))], check=True, timeout=20, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif WINDOWS:
        f = io.BytesIO()
        photo.save(f, "BMP")
        dib = f.getvalue()[14:]
        k, u = ctypes.windll.kernel32, ctypes.windll.user32
        k.GlobalAlloc.restype = k.GlobalLock.restype = ctypes.c_void_p
        k.GlobalAlloc.argtypes, k.GlobalLock.argtypes, k.GlobalUnlock.argtypes = [ctypes.c_uint, ctypes.c_size_t], [ctypes.c_void_p], [ctypes.c_void_p]
        u.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
        k.GlobalFree.argtypes = [ctypes.c_void_p]
        u.CreateWindowExW.restype = u.SetClipboardData.restype = ctypes.c_void_p
        u.CreateWindowExW.argtypes = [ctypes.c_uint, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint] + [ctypes.c_int] * 4 + [ctypes.c_void_p] * 4
        u.OpenClipboard.argtypes = u.DestroyWindow.argtypes = [ctypes.c_void_p]
        k.GlobalFree.restype = ctypes.c_void_p
        h = k.GlobalAlloc(2, len(dib))                                       # have the picture ready before emptying the clipboard
        at = h and k.GlobalLock(h)
        if not at:
            k.GlobalFree(h)
            raise RuntimeError("内存不够")
        ctypes.memmove(at, dib, len(dib))
        k.GlobalUnlock(h)
        owner = u.CreateWindowExW(0, "STATIC", "", 0, 0, 0, 0, 0, None, None, None, None)     # the clipboard wants an owner
        try:
            for _ in range(20):
                if owner and u.OpenClipboard(owner):
                    break
                time.sleep(.05)
            else:
                raise RuntimeError("剪贴板被别的程序占着")
            try:
                if u.EmptyClipboard() and u.SetClipboardData(8, h):
                    h = None                                                 # it belongs to the system now
                else:
                    raise RuntimeError("剪贴板写不进去")
            finally:
                u.CloseClipboard()
        finally:
            if h:
                k.GlobalFree(h)
            if owner:
                u.DestroyWindow(owner)


COPY = """on run {j, t}
set the clipboard to {JPEG picture:(read (POSIX file j) as JPEG picture), TIFF picture:(read (POSIX file t) as TIFF picture)}
end run"""


def save(photo, path):
    """Write it whole or not at all, and never over something that is there already."""
    data, first, n = jpeg(photo), Path(path), 1
    path = first
    while True:
        try:
            path.open("xb").close()                                           # the name is ours from here on
            break
        except FileExistsError:
            n += 1
            path = first.with_name("%s %d%s" % (first.stem, n, first.suffix))
    part = path.with_name(".%s.%d" % (path.name, os.getpid()))
    try:
        part.write_bytes(data)
        part.replace(path)
    except BaseException:
        for f in (part, path):
            if f.exists():
                f.unlink()
        raise
    return path


def take(area, options, im=None):
    """Returns whether there is a photo. im: a screenshot somebody else took."""
    im = im or grab(area)
    if im is None:
        print("没拍", flush=True)
        return False
    photo, info = shoot(im, options.style, options.device, options.thumb, options.seed, not area)
    if options.o:
        path = Path(options.o).with_suffix(".jpg")
    else:
        folder = Path.home() / "Pictures" / "古法截屏"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / time.strftime("%Y-%m-%d %H.%M.%S.jpg")
    path = save(photo, path)
    try:
        copy(photo, path)
        done = "已复制"
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        done = "没复制成（%s）" % (e if isinstance(e, RuntimeError) else type(e).__name__)
    print("%s  歪 %.1f°  偏 %.1f°  %s  %s" % (info["style"], abs(info["roll"]), abs(info["yaw"]), done, path), flush=True)
    return True


def on_leave(busy):
    """Ctrl+C lets the photo in hand be finished; a second one does not wait."""
    def finish():
        busy.acquire()
        os._exit(0)

    def first():
        waiting = busy.locked()
        threading.Thread(target=finish, daemon=True).start()
        if waiting:
            try:
                print("拍完这张就收工，再按一次马上走", flush=True)
            except OSError:                                                   # nobody is reading
                pass
    if WINDOWS:
        asked = []

        @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint32)
        def handler(kind):
            if kind or asked:                                                 # not Ctrl+C, or not the first
                return 0
            asked.append(1)
            first()
            return 1
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, 1)
        return handler
    out, into = os.pipe()                                                     # the main thread is away in the system's event loop, so
    os.set_blocking(into, False)                                              # the signal is passed on through a pipe
    signal.signal(signal.SIGINT, lambda *_: None)
    signal.set_wakeup_fd(into, warn_on_full_buffer=False)

    def wait():
        os.read(out, 1)
        first()
        os.read(out, 1)
        os._exit(1)
    threading.Thread(target=wait, daemon=True).start()


def mark(path, name):
    """What macOS noted down about a screenshot it saved, or None."""
    get = ctypes.CDLL(None).getxattr
    get.restype = ctypes.c_ssize_t
    get.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int]
    data = ctypes.create_string_buffer(1024)
    n = get(os.fsencode(path), b"com.apple.metadata:" + name, data, len(data), 0, 0)
    try:
        return plistlib.loads(data.raw[:n]) if n > 0 else None
    except (plistlib.InvalidFileException, ValueError):
        return None


def screenshots():
    """The folder macOS saves its own screenshots in."""
    said = subprocess.run(["defaults", "read", "com.apple.screencapture", "location"], capture_output=True, text=True, check=False)
    folder = Path(said.stdout.strip() or "~/Desktop").expanduser()
    return folder if folder.is_dir() else Path.home() / "Desktop"


def watch(folder, found):
    """Call found(path, area) for every screenshot macOS puts in the folder from now on."""
    since, seen = time.time(), set()
    while True:
        try:
            with os.scandir(folder) as files:
                new = [(f.stat().st_birthtime, f.inode(), f.path) for f in files if f.name[0] != "." and f.is_file()]
        except FileNotFoundError:                                             # one went away as we looked
            new = []
        except OSError as e:
            return print("看不了 %s（%s），⌘⇧3、⌘⇧4 不会出照片" % (folder, e.strerror), flush=True)
        for born, inode, path in sorted(new):
            if born >= since and not seen & {inode, path} and mark(path, b"kMDItemIsScreenCapture"):
                seen |= {inode, path}                                         # saved again after an edit it is a new file, or renamed, a new path
                time.sleep(.2)                                                # the other marks may still be on their way
                if not path.lower().endswith(".mov"):                         # a recording carries the mark as well
                    found(path, mark(path, b"kMDItemScreenCaptureType") != "display")
        time.sleep(.3)


def listen(act):
    """Call act(1) on Ctrl+Shift+3 and act(2) on Ctrl+Shift+4, for as long as the program runs."""
    taken = "%s%d 被别的程序占了"
    if WINDOWS:
        from ctypes import wintypes
        u, m, got = ctypes.windll.user32, wintypes.MSG(), 0
        for i, key in ((1, 0x33), (2, 0x34)):
            if u.RegisterHotKey(None, i, 0x4006, key):
                got += 1
            else:
                print(taken % ("Ctrl+Shift+", i + 2), flush=True)
        if not got:
            sys.exit(1)
        while u.GetMessageW(ctypes.byref(m), None, 0, 0) > 0:
            if m.message == 0x312:
                act(m.wParam)
        return
    c = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
    P, U = ctypes.c_void_p, ctypes.c_uint32

    class Pair(ctypes.Structure):
        _fields_ = [("a", U), ("b", U)]
    call = ctypes.CFUNCTYPE(ctypes.c_int32, P, P, P)
    c.GetApplicationEventTarget.restype = P
    c.InstallEventHandler.argtypes = [P, call, ctypes.c_ulong, ctypes.POINTER(Pair), P, P]
    c.RegisterEventHotKey.argtypes = [U, U, Pair, P, U, ctypes.POINTER(P)]
    c.GetEventParameter.argtypes = [P, U, U, P, ctypes.c_ulong, P, P]
    code = lambda s: int.from_bytes(s, "big")

    @call
    def pressed(_, event, __):
        key = Pair()
        c.GetEventParameter(event, code(b"----"), code(b"hkid"), None, ctypes.sizeof(key), None, ctypes.byref(key))
        if key.b in (1, 2):
            act(key.b)
        return 0
    target = c.GetApplicationEventTarget()
    c.InstallEventHandler(target, pressed, 1, ctypes.byref(Pair(code(b"keyb"), 5)), None, None)
    for i, key in ((1, 20), (2, 21)):
        if c.RegisterEventHotKey(key, 0x1000 | 0x200, Pair(code(b"GUFA"), i), target, 1, ctypes.byref(P())):
            print(taken % ("Control+Shift+", i + 2), flush=True)
    c.RunApplicationEventLoop()


def main():
    if WINDOWS:
        u = ctypes.windll.user32
        try:                                                                  # every display with its own scaling, from Windows 10 1703
            u.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            if not u.SetProcessDpiAwarenessContext(-4):
                u.SetProcessDPIAware()
        except AttributeError:
            u.SetProcessDPIAware()
        for f in (sys.stdout, sys.stderr):
            if hasattr(f, "reconfigure"):
                f.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("picture", nargs="?", metavar="图片", help="已有的截图；不给就等快捷键")
    p.add_argument("-o", metavar="照片", help="存到哪里，总是 JPEG；默认放在原图旁边，现拍的放在“图片/古法截屏”")
    p.add_argument("-s", dest="style", choices=STYLES, default="稳拍", help="手法")
    p.add_argument("-d", dest="device", choices=["笔记本", "显示器"], help="默认随机")
    p.add_argument("--thumb", action="store_true", help="手指入镜")
    part = p.add_mutually_exclusive_group()
    part.add_argument("--full", action="store_true", help="马上拍整屏；带图片时表示它是整屏")
    part.add_argument("--area", action="store_true", help="马上拍一块；带图片时表示它只是一块")
    p.add_argument("--seed", type=lambda v: abs(int(v)), help="同一张截图、同一个数，拍出来一样")
    o = p.parse_args()
    if o.picture:
        try:
            with Image.open(o.picture) as im:
                photo, _ = shoot(im, o.style, o.device, o.thumb, o.seed, True if o.full else False if o.area else None)
            path = Path(o.o).with_suffix(".jpg") if o.o else Path(o.picture).with_name(Path(o.picture).stem + "-古法.jpg")
            path = save(photo, path)
        except (OSError, Image.DecompressionBombError) as e:
            sys.exit("读写不了：%s" % e)
        return print(path)
    busy = threading.Lock()

    def act(which):
        def work():
            if busy.acquire(blocking=False):
                try:
                    take(which == 2, o)
                except Exception as e:
                    print("没拍成：%s" % e, flush=True)
                finally:
                    busy.release()
            else:
                print("上一张还没拍完", flush=True)
        threading.Thread(target=work, daemon=True).start()
    if o.full or o.area:
        try:
            sys.exit(0 if take(o.area, o) else 1)
        except (OSError, RuntimeError) as e:
            sys.exit(str(e))
    if not (MAC or WINDOWS):
        p.error("Linux 上没有快捷键，请给一张图片")

    def found(path, area):
        with busy:
            try:
                with Image.open(path) as im:
                    im.load()
                take(area, o, im)
            except Exception as e:
                print("没拍成：%s" % e, flush=True)
    if MAC:
        print("⌘⇧3 或 Control+Shift+3 拍整屏   ⌘⇧4 或 Control+Shift+4 拍一块   Control+C 收工", flush=True)
        threading.Thread(target=watch, args=(screenshots(), found), daemon=True).start()
    else:
        print("Ctrl+Shift+3 拍整屏   Ctrl+Shift+4 拍一块   Ctrl+C 收工", flush=True)
    keep = on_leave(busy)                                                     # noqa: F841, Windows calls it later
    listen(act)


if __name__ == "__main__":
    main()
