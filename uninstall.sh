#!/usr/bin/env bash
set -euo pipefail

# Uninstall pdftrans binary and ~/.pdftrans (or $PDFTRANS_HOME) data directory.
YES=0
KEEP_DATA=0

for arg in "$@"; do
    case "$arg" in
        -y|--yes) YES=1 ;;
        --keep-data) KEEP_DATA=1 ;;
        -h|--help)
            cat <<'EOF'
Penggunaan: ./uninstall.sh [opsi]

Opsi:
  -y, --yes     Hapus tanpa konfirmasi interaktif
  --keep-data   Hapus binary saja, pertahankan ~/.pdftrans (atau $PDFTRANS_HOME)
  -h, --help    Tampilkan bantuan ini
EOF
            exit 0
            ;;
        *)
            echo "Opsi tidak dikenal: $arg (jalankan --help)" >&2
            exit 1
            ;;
    esac
done

DATA_DIR="${PDFTRANS_HOME:-$HOME/.pdftrans}"
CANDIDATE_BINS=(
    "$HOME/.local/bin/pdftrans"
    "$HOME/.cargo/bin/pdftrans"
    "/usr/local/bin/pdftrans"
)

FOUND_BINS=()
for bin in "${CANDIDATE_BINS[@]}"; do
    if [[ -e "$bin" || -L "$bin" ]]; then
        FOUND_BINS+=("$bin")
    fi
done

REMOVE_DATA=0
if [[ "$KEEP_DATA" -eq 0 && -d "$DATA_DIR" ]]; then
    # Refuse dangerous paths if PDFTRANS_HOME was misconfigured.
    RESOLVED_DATA="$(realpath -m "$DATA_DIR")"
    RESOLVED_HOME="$(realpath -m "$HOME")"
    if [[ -z "$RESOLVED_DATA" || "$RESOLVED_DATA" == "/" || "$RESOLVED_DATA" == "$RESOLVED_HOME" ]]; then
        echo "Batal: path data tidak aman untuk dihapus: $DATA_DIR" >&2
        exit 1
    fi
    REMOVE_DATA=1
fi

if [[ "${#FOUND_BINS[@]}" -eq 0 && "$REMOVE_DATA" -eq 0 ]]; then
    echo "Tidak ada binary atau data pdftrans yang ditemukan."
    exit 0
fi

echo "Item berikut akan dihapus:"
for bin in "${FOUND_BINS[@]}"; do
    echo "  - $bin"
done
if [[ "$REMOVE_DATA" -eq 1 ]]; then
    echo "  - $DATA_DIR/"
fi

if [[ "$YES" -eq 0 ]]; then
    read -r -p "Lanjutkan penghapusan? [y/N] " reply
    case "$reply" in
        [yY]|[yY][eE][sS]) ;;
        *)
            echo "Dibatalkan."
            exit 0
            ;;
    esac
fi

for bin in "${FOUND_BINS[@]}"; do
    if [[ -w "$(dirname "$bin")" ]]; then
        rm -f "$bin"
    else
        sudo rm -f "$bin"
    fi
    echo "Terhapus: $bin"
done

if [[ "$REMOVE_DATA" -eq 1 ]]; then
    rm -rf "$DATA_DIR"
    echo "Terhapus: $DATA_DIR/"
fi

echo "Uninstall pdftrans selesai."
