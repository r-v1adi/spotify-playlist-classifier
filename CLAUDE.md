# CLAUDE.md — Spotify AI Sorter

## Visión del Producto
Aplicación web interactiva construida con **Streamlit** que permite a cualquier usuario sin conocimientos técnicos conectar su propia app de Spotify Developer, descargar sus canciones guardadas ("Liked Songs") y clasificarlas automáticamente en playlists usando Inteligencia Artificial a partir de descripciones en lenguaje natural.

## Stack Técnico
- **Python 3.11+**
- **UI:** Streamlit (`streamlit run src/spotify_sorter/ui/app.py`)
- **Spotify API:** `spotipy` (flujo Authorization Code con `http://127.0.0.1:8888/callback`)
- **Validación y Modelos:** `pydantic` y `python-dotenv`
- **IA / LLM:** Soporte modular para Google Gemini (`google-genai`) y OpenAI (`openai`) mediante Structured Outputs (JSON Schema).

## Principios de Arquitectura
1. **Separación estricta:**
   - `spotify/` y `ai/` contienen lógica pura en Python. Prohibido importar `streamlit` o usar `input()`/`print()` dentro de estos paquetes.
   - `ui/` gestiona el estado de sesión (`st.session_state`), barras de progreso (`st.progress`) y renderizado.
2. **Privacidad y Seguridad (Repositorio Público):**
   - Nunca almacenar credenciales, tokens (`.cache`) ni bibliotecas de usuario (`data/*.json`) dentro de carpetas trackeadas por Git.
   - Todo almacenamiento local de sesión o biblioteca debe ir exclusivamente a `data/` (ignorado en `.gitignore`).
3. **Flujo de Usuario (4 Pasos en la UI):**
   - **Paso 1 — Configuración Guiada (`setup_wizard.py`):** Si faltan credenciales en `.env` o fallan al validar, mostrar una guía visual paso a paso con capturas/instrucciones exactas para crear una app en `developer.spotify.com/dashboard` (copiando el Redirect URI con un botón) y configurar la API Key de IA. Validar y guardar en `.env`.
   - **Paso 2 — Sincronización de Biblioteca:** Extraer Liked Songs y playlists existentes (migrando la lógica de `legacy_scripts/`) guardando una versión compacta en `data/library.json`.
   - **Paso 3 — Clasificación con IA:** Permitir definir playlists destino con nombre + descripción en lenguaje natural (o auto-sugerir playlists). Clasificar en lotes de 50 canciones enviando solo metadatos mínimos (`id`, `title`, `artist`, `year`, `genres`) con barra de progreso y caché local para no re-procesar canciones ya clasificadas.
   - **Paso 4 — Revisión y Subida Segura:** Mostrar una tabla editable (`st.data_editor`) donde el usuario pueda reasignar o desmarcar canciones antes de pulsar "Aplicar cambios en Spotify". Soporte obligatorio de `dry_run=True` por defecto en `uploader.py`.

## Convenciones de Código
- Código, nombres de variables, funciones y docstrings en **inglés**.
- Textos de interfaz, guías de ayuda y mensajes de error para el usuario en **español claro y cercano**.
- Mantener `legacy_scripts/` solo como referencia durante la migración y eliminarlo cuando los módulos en `src/` estén operativos.
