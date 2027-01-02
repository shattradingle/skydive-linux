{
  description = "Low-latency Wayland/wlroots computer-use engine, isolated multi-seat runtime, and MCP server";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      supportedSystems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;
    in {
      packages = forAllSystems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};

          seatbox-native = pkgs.stdenv.mkDerivation {
            pname = "seatbox-native";
            version = "0.7.0";
            src = ./native;

            nativeBuildInputs = [
              pkgs.pkg-config
              pkgs.wayland-scanner
            ];

            buildInputs = [
              pkgs.wayland
              pkgs.libxkbcommon
              pkgs.libjpeg_turbo
              pkgs.cairo
            ];

            buildPhase = ''
              make -j$NIX_BUILD_CORES all
            '';

            installPhase = ''
              install -Dm755 seatbox_wl "$out/bin/seatbox_wl"
              if [ -f seatbox_overlay ]; then
                install -Dm755 seatbox_overlay "$out/bin/seatbox_overlay"
              fi
            '';

            meta = with pkgs.lib; {
              description = "Persistent C99 Wayland screencopy and virtual input daemon for seatbox";
              license = licenses.mit;
              platforms = platforms.linux;
            };
          };

          seatbox = pkgs.python312Packages.buildPythonApplication {
            pname = "seatbox";
            version = "0.7.0";
            pyproject = true;
            src = ./.;

            build-system = [ pkgs.python312Packages.setuptools ];

            dependencies = with pkgs.python312Packages; [
              httpx
              fastapi
              pydantic
              uvicorn
              pillow
              numpy
              websockets
            ];

            makeWrapperArgs = [
              "--set SEATBOX_WL_BIN ${seatbox-native}/bin/seatbox_wl"
              "--prefix PATH : ${pkgs.lib.makeBinPath [ seatbox-native pkgs.wl-clipboard pkgs.tesseract ]}"
            ];

            doCheck = false;

            meta = with pkgs.lib; {
              description = "Low-latency Wayland/wlroots computer-use engine, isolated multi-seat runtime, and MCP server";
              homepage = "https://github.com/zerofd/seatbox";
              license = licenses.mit;
              platforms = platforms.linux;
              mainProgram = "seatbox";
            };
          };
        in {
          inherit seatbox seatbox-native;
          default = seatbox;
        });

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.seatbox}/bin/seatbox";
        };
      });

      devShells = forAllSystems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
        in {
          default = pkgs.mkShell {
            packages = [
              pkgs.gcc
              pkgs.gnumake
              pkgs.pkg-config
              pkgs.wayland
              pkgs.wayland-protocols
              pkgs.wayland-scanner
              pkgs.libxkbcommon
              pkgs.libjpeg_turbo
              pkgs.cairo
              pkgs.sway
              pkgs.wl-clipboard
              pkgs.tesseract
              pkgs.python312
              pkgs.python312Packages.pytest
              pkgs.python312Packages.pytest-asyncio
              pkgs.ruff
            ];
          };
        });
    };
}
