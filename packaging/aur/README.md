# AUR Packaging (`seatbox-git`)

Test locally on Arch / CachyOS / EndeavourOS:

```bash
cd packaging/aur
makepkg -si
```

To generate `.SRCINFO` before pushing to the Arch User Repository:

```bash
makepkg --printsrcinfo > .SRCINFO
```
