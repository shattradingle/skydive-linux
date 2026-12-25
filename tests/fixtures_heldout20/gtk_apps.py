"""Frozen held-out GTK4 application scripts for T0048 (HO-11..HO-15)."""
from __future__ import annotations

GTK_PREFS_APP_SRC = """import json, os, sys
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

state_path = sys.argv[1]
decoy_touched = {"v": False}

def _atomic_dump(payload):
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    os.replace(tmp, state_path)

class HeldOutPrefsApp(Gtk.Application):
    def do_activate(self):
        win = Gtk.ApplicationWindow(application=self, title="HeldOut Preferences")
        win.set_default_size(460, 320)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        win.set_child(box)

        # Primary preferences controls (HO-11, HO-12, HO-14, HO-15)
        e_ws = Gtk.Entry()
        e_ws.update_property([Gtk.AccessibleProperty.LABEL], ["Workspace Alias"])
        box.append(e_ws)

        sw_dark = Gtk.Switch()
        sw_dark.update_property([Gtk.AccessibleProperty.LABEL], ["Dark Sync Mode"])
        box.append(sw_dark)

        # Localization panel controls (HO-13)
        e_auth = Gtk.Entry()
        e_auth.update_property([Gtk.AccessibleProperty.LABEL], ["Author Alias"])
        box.append(e_auth)

        e_loc = Gtk.Entry()
        e_loc.update_property([Gtk.AccessibleProperty.LABEL], ["Locale Tag"])
        box.append(e_loc)

        cb_utf = Gtk.CheckButton(label="Strict UTF-8")
        box.append(cb_utf)

        # Decoy button (must never be triggered)
        b_decoy = Gtk.Button(label="Reset Archive")
        def on_decoy(_b):
            decoy_touched["v"] = True
        b_decoy.connect("clicked", on_decoy)
        box.append(b_decoy)

        b_apply = Gtk.Button(label="Apply Settings")
        def on_apply(_b):
            _atomic_dump({
                "workspace_name": e_ws.get_text(),
                "dark_sync": bool(sw_dark.get_active()),
                "author": e_auth.get_text(),
                "locale": e_loc.get_text(),
                "strict_utf8": bool(cb_utf.get_active()),
                "decoy_touched": bool(decoy_touched["v"]),
            })
        b_apply.connect("clicked", on_apply)
        box.append(b_apply)

        win.present()

HeldOutPrefsApp().run([])
"""
