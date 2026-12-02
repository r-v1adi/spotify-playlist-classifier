#!/usr/bin/env bash
# Spotify AI Sorter: arranque para Mac y Linux.
#
# Haz doble clic en «iniciar.command» (Mac) o ejecuta ./iniciar.sh (Linux).
# 1. Instala uv la primera vez (gestiona Python y las dependencias).
# 2. Si la carpeta se descargó con git, busca actualizaciones y las aplica solo si
#    es seguro (avance rápido). Tu configuración (.env) y tus datos (data/) nunca
#    se tocan: Git los ignora.
# 3. Abre la app. Las dependencias solo se descargan la primera vez o cuando una
#    actualización las cambia (uv.lock).

set -u
cd "$(dirname "$0")" || exit 1

fail() {
    echo
    echo "❌ $1"
    echo
    read -r -p "Pulsa Intro para cerrar esta ventana…" _
    exit 1
}

echo "🎧 Spotify AI Sorter"
echo

# ── 1. uv ────────────────────────────────────────────────────
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "📦 Instalando uv (solo la primera vez)…"
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        fail "Necesitas curl o wget para instalar uv."
    fi
    command -v uv >/dev/null 2>&1 \
        || fail "No se pudo instalar uv. Comprueba tu conexión a internet y vuelve a intentarlo."
fi

# ── 2. Actualizaciones (solo si se descargó con git) ─────────
if [ -d .git ] && command -v git >/dev/null 2>&1; then
    echo "🔄 Buscando actualizaciones…"
    if GIT_TERMINAL_PROMPT=0 git fetch --quiet 2>/dev/null; then
        upstream=$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true)
        if [ -z "$upstream" ]; then
            :
        elif [ "$(git rev-parse HEAD)" = "$(git rev-parse "$upstream")" ]; then
            echo "✅ Ya tienes la última versión."
        elif git merge-base --is-ancestor HEAD "$upstream"; then
            if git merge --ff-only --quiet "$upstream" 2>/dev/null; then
                echo "✅ Actualizado a la última versión."
            else
                echo "⚠️  No se pudo actualizar (¿has modificado algún archivo del programa?)."
                echo "    Sigues con tu versión actual; tu configuración no se ha tocado."
            fi
        elif ! git merge-base --is-ancestor "$upstream" HEAD; then
            echo "ℹ️  Tu copia tiene cambios propios: no se actualiza automáticamente."
        fi
    else
        echo "⚠️  Sin conexión con GitHub: sigo sin actualizar."
    fi
fi

# ── 3. Abrir la app ──────────────────────────────────────────
echo
echo "🚀 Abriendo la app en tu navegador… (la primera vez tarda unos minutos)"
echo "   Para cerrarla, usa el botón «Salir y cerrar la app» de la barra lateral."
echo
uv run --frozen spotify-sorter
status=$?
# 130 = Ctrl+C, also a normal way to close it.
if [ "$status" -ne 0 ] && [ "$status" -ne 130 ]; then
    fail "La app se cerró con un error. Si necesitas ayuda, copia el texto de arriba."
fi
echo
echo "👋 App cerrada. Ya puedes cerrar esta ventana."
