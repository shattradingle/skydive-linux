"""A native GTK dispatch desk. Only the file chooser can load a parcel."""
import csv
import sys
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
from gi.repository import Gdk, Gio, GLib, Gtk

STYLE = b"""
window.dispatch {background:#faf7ee; color:#123b3c;}
window.dispatch > box {font-family: Inter, sans-serif; font-size:17px;}
window.dispatch .brand {font-size:19px; font-weight:700;}
window.dispatch .meta {color:#476263; font-size:15px;}
window.dispatch .title {font-size:38px; font-weight:750; letter-spacing:-1.3px;}
window.dispatch .reference {font-family:monospace; font-size:33px; font-weight:bold; color:#07574f;
            background:transparent; border:0; box-shadow:none; padding:0;}
window.dispatch .open {background:#07574f; font-size:17px; font-weight:650; color:white;
       padding:14px 22px; border:0; border-radius:7px; box-shadow:none;}
window.dispatch .open:hover {background:#124843;}
"""


def parcel(_area, ctx, width, height):
    """Draw a parcel with folded flaps, paper tape and a shipping label."""
    ctx.translate(width * 0.5, height * 0.5)
    ctx.scale(height / 240, height / 240)
    ctx.set_line_join(1)

    def face(points, color, outline=True):
        ctx.move_to(*points[0])
        for point in points[1:]:
            ctx.line_to(*point)
        ctx.close_path()
        ctx.set_source_rgb(*color)
        if outline:
            ctx.fill_preserve()
            ctx.set_line_width(3)
            ctx.set_source_rgb(0.07, 0.23, 0.24)
            ctx.stroke()
        else:
            ctx.fill()

    face([(-86, 65), (0, 25), (126, 65), (19, 111)], (0.89, 0.88, 0.81), False)
    face([(-96, -51), (0, -9), (0, 99), (-96, 53)], (0.98, 0.77, 0.44))
    face([(0, -9), (96, -51), (96, 53), (0, 99)], (0.85, 0.55, 0.26))
    face([(-96, -51), (0, -92), (96, -51), (0, -9)], (1, 0.87, 0.61))
    face([(-58, -67), (-35, -77), (60, -34), (60, -6), (37, 4), (37, -25)], (0.02, 0.38, 0.34))
    face([(-80, -16), (-26, 8), (-26, 53), (-80, 28)], (1, 0.98, 0.91))
    for i in (0, 4, 9, 14, 21, 24, 29, 34):
        ctx.set_line_width(2 if i % 2 else 3)
        ctx.move_to(i - 71, i * 0.45 - 2)
        ctx.rel_line_to(0, 18)
        ctx.stroke()


def show(app):
    window = Gtk.ApplicationWindow(application=app, title="Dispatch desk")
    window.add_css_class("dispatch")
    provider = Gtk.CssProvider()
    provider.load_from_data(STYLE)
    Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), provider, 800)
    main = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
    for edge in ("top", "bottom", "start", "end"):
        getattr(main, "set_margin_" + edge)(44 if edge in ("top", "bottom") else 56)
    window.set_child(main)

    def label(text, style):
        widget = Gtk.Label(label=text, xalign=0)
        widget.add_css_class(style)
        main.append(widget)
        return widget

    label("Dispatch desk", "brand")
    drawing = Gtk.DrawingArea(vexpand=True, content_height=154)
    drawing.set_draw_func(parcel)
    main.append(drawing)
    title = label("Packing slip", "title")
    info = label("Choose a manifest to look up the shipment.", "meta")
    reference = Gtk.Entry(editable=False, can_focus=False, visible=False)
    reference.update_property([Gtk.AccessibleProperty.LABEL], ["Shipment reference"])
    reference.add_css_class("reference")
    main.append(reference)
    button = Gtk.Button(label="Open manifest", halign=Gtk.Align.START, margin_top=14)
    button.add_css_class("open")
    main.append(button)

    def open_file(_button):
        dialog = Gtk.FileDialog(title="Open manifest", modal=True)
        dialog.set_initial_folder(Gio.File.new_for_path(sys.argv[1]))

        def selected(picker, result):
            try:
                path = Path(picker.open_finish(result).get_path())
            except GLib.Error:
                return
            with path.open(newline="", encoding="utf-8") as f:
                row = next(csv.DictReader(f))
            title.set_text(row["destination"])
            info.set_text(f'{row["service"]}    /    {row["weight"]}    /    1 parcel')
            reference.set_text(row["reference"])
            reference.set_visible(True)
            button.set_label("Change manifest")

        dialog.open(window, None, selected)

    button.connect("clicked", open_file)
    window.present()


if __name__ == "__main__":
    GLib.set_prgname("dispatch")
    GLib.set_application_name("Dispatch desk")
    application = Gtk.Application(application_id="org.seatbox.Dispatch")
    application.connect("activate", show)
    application.run([])
