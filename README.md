# 🎧 Spotify AI Sorter

Ordena tus canciones de **«Me gusta»** de Spotify en playlists de forma automática.
Empieza con 6 playlists recomendadas o describe las tuyas con tus palabras ("canciones
tranquilas para estudiar", "reggaetón de los 2000", "rock para el gimnasio"…) y la app reparte
tus canciones. Antes de tocar nada en Spotify puedes revisarlo todo y corregir lo que quieras.

Todo funciona **en tu ordenador** y **sin claves de IA**: la clasificación se hace en local.
Si quieres, puedes añadir una clave de Gemini u OpenAI para usar IA en la nube.

---

## ✅ Qué necesitas

- **Spotify Premium.** Desde febrero de 2026, Spotify exige Premium para crear la "app de
  desarrollador" que usa este programa. Si no tienes Premium, alguien con Premium puede crear
  la app y añadirte como usuario (te lo explica la propia aplicación).
- **Unos 2 GB libres en el disco.** Incluyen el modelo de IA local, que se descarga solo la
  primera vez que lo usas.
- *(Opcional)* **Una clave de IA en la nube**, solo si quieres la máxima precisión o que la IA
  te sugiera playlists:
  - **Google Gemini**: tiene uso gratuito y solo necesitas una cuenta de Google.
  - **OpenAI**: de pago, necesitas saldo en tu cuenta.
- **Git**, para descargar el programa. En Mac y Linux suele venir instalado. En Windows,
  instálalo desde [git-scm.com](https://git-scm.com/download/win).
  *¿No quieres instalar Git?* Mira [Sin Git](#sin-git) más abajo.

No hace falta instalar Python: el primer comando instala [uv](https://docs.astral.sh/uv/),
y uv se encarga de todo lo demás.

---

## 🚀 Instalación y uso: doble clic

1. **Descarga el programa**, de una de estas dos formas:
   - **Con Git (recomendado, recibe las mejoras automáticamente):**
     ```bash
     git clone https://github.com/r-v1adi/spotify-playlist-classifier.git
     ```
   - **Sin Git:** en GitHub pulsa **Code → Download ZIP** y descomprímelo. Funciona igual,
     pero para recibir mejoras tendrás que descargar el ZIP de nuevo.
2. **Haz doble clic** en el archivo de tu sistema, dentro de la carpeta:

   | Sistema | Archivo | Si no se abre con doble clic |
   |---|---|---|
   | 🍎 Mac | `iniciar.command` | La primera vez: clic derecho → **Abrir** → **Abrir** (macOS avisa porque no viene de la App Store). |
   | 🪟 Windows | `iniciar.bat` | Si aparece «Windows protegió su PC»: **Más información** → **Ejecutar de todas formas**. |
   | 🐧 Linux | `iniciar.sh` | Clic derecho → **Ejecutar como programa**, o en una terminal: `./iniciar.sh`. |

3. Se abre una ventana negra (no la cierres mientras usas la app) y después tu navegador con
   la aplicación. Si el navegador no se abre solo, entra en **http://127.0.0.1:8501**.

**Para cerrar la app**, pulsa **⏻ Salir y cerrar la app** en la barra lateral. Tus datos y tu
configuración quedan guardados.

### Qué hace el archivo de inicio

- **La primera vez** instala [uv](https://docs.astral.sh/uv/) y descarga lo necesario.
  **No hace falta tener Python:** si no tienes Python 3.13, uv descarga uno propio solo para
  esta app (no toca el del sistema ni pide permisos de administrador). Tarda unos minutos y
  ocupa unos 2 GB.
- **Las siguientes veces** no descarga nada: arranca en unos segundos.
- **Busca mejoras** (si lo descargaste con Git) y las aplica solo si es seguro. Tu
  configuración (`.env`) y tus datos (`data/`) **nunca se tocan**. Si una mejora necesita
  dependencias nuevas, solo descarga esas.
- Si ya tenías la app abierta, no abre otra: te lleva a la que ya está en marcha.

### Desde la terminal (opcional)

Si prefieres no usar el doble clic, dentro de la carpeta: `uv run spotify-sorter`
(para cerrarla, el botón de la app o `Ctrl+C`).

---

## 🧭 Cómo se usa

La aplicación te guía en 4 pasos (los tienes en el menú de la izquierda):

1. **Configuración.** Crea tu app gratuita en el
   [Dashboard de Spotify](https://developer.spotify.com/dashboard) siguiendo las instrucciones
   de la pantalla. La dirección de redirección que tienes que pegar es exactamente
   `http://127.0.0.1:8888/callback` (hay un botón para copiarla). Después conecta tu cuenta.
   Todo se comprueba al momento. La clave de IA en la nube es opcional.
2. **Biblioteca.** Descarga tus canciones de «Me gusta». La primera vez puede tardar unos
   minutos si tienes muchas, porque Spotify obliga a consultar los artistas uno a uno.
3. **Playlists.** Empiezas con 6 playlists recomendadas: *Energía / Workout*, *Chill / Relax*,
   *Fiesta / Urbano*, *Focus / Instrumental*, *Clásicos Throwback* e *Indie / Alternativo*.
   Cámbialas o añade las tuyas con una descripción. Elige cómo clasificar y pulsa
   **Clasificar**:

   | Modo | Cómo funciona | Necesita |
   | --- | --- | --- |
   | 🧠 **Local inteligente** (por defecto) | Un modelo de IA pequeño que se ejecuta en tu ordenador y entiende tus descripciones, ayudado por los géneros de Spotify. | Nada. La primera vez descarga el modelo (unos 470 MB). |
   | ⚡ **Local rápido** | Reglas con los géneros de Spotify y el año de cada canción. Instantáneo. | Nada. |
   | ☁️ **IA en la nube** | Gemini, OpenAI, Groq u OpenRouter (eliges proveedor y modelo en un desplegable), en grupos de 100 canciones con una pausa de 6,5 s entre peticiones para respetar el plan gratuito. El botón **🔁 Clasificar solo las sin asignar** vuelve a preguntar solo por las canciones que no entraron en ninguna playlist. Lo ya clasificado se guarda, así que no se gasta IA dos veces en lo mismo. Con clave, también puedes pulsar **✨ Sugerir 5 playlists**. | Una clave de IA. |
4. **Revisar y subir.** Verás una tabla con cada canción y sus playlists. Cambia lo que
   quieras o desmarca canciones. Pulsa **🔍 Simular** para ver qué pasaría sin tocar nada y,
   cuando lo tengas claro, **✅ Aplicar cambios en Spotify**.

### 🔍 Canciones repetidas

En el menú, en **Herramientas → Canciones repetidas**, puedes buscar canciones repetidas en
tus «Me gusta» y en tus playlists. También detecta las que tienen otro título por coletillas
como *Remastered 2011*, *feat.*, *Radio Edit* o *(Live)*:

- 🔴 **Seguro**: la misma pista está más de una vez en la playlist.
- 🟠 **Muy probable**: la misma canción con otro ID o con una coletilla que no cambia la
  grabación (remaster, feat., edit…), y con la misma duración.
- 🟡 **Posible**: otra versión (directo, remix, acústica…), una duración muy distinta o
  títulos casi iguales.

Cada canción tiene un enlace para escucharla en Spotify y puedes descargar el informe en CSV.
Spotify solo deja leer tus playlists y las colaborativas, no las que solo sigues.

**Tú decides qué se borra.** Cada copia tiene una casilla **Borrar**. En los grupos 🔴 y 🟠
vienen marcadas todas menos la primera; en los 🟡 no viene ninguna. Si decides que un grupo
no son la misma canción, desmarca todas sus filas. Después pulsa **🔍 Simular** y, tras
marcar la casilla de confirmación, **🗑️ Borrar seleccionadas**.

Spotify borra todas las copias de una pista a la vez. Si conservas alguna copia de esa misma
pista, la app la vuelve a añadir en su sitio; solo cambia su fecha de añadido. Antes de borrar
comprueba que la playlist no haya cambiado desde la búsqueda; si cambió, no toca nada.

### ⚖️ Comparar playlists

En **Herramientas → Comparar playlists** eliges dos colecciones (dos playlists, o una playlist
y tus «Me gusta») y ves:

- **En ambas**, con los mismos niveles que las canciones repetidas: 🔴 la misma pista,
  🟠 la misma canción con otro ID o con coletillas como *Remastered* o *feat.*, y 🟡 otra
  versión (directo, remix…) o un título casi igual.
- **Solo en A** y **Solo en B**.

Si en B hay varias versiones de una canción de A, salen todas (por ejemplo, la de estudio
como 🟠 y la en directo como 🟡). Puedes descargar la comparación en CSV.

**Copiar a B lo que le falta:** en la pestaña *Solo en A* desmarca las que no quieras, pulsa
**🔍 Simular** para ver cuántas se añadirían y, tras marcar la casilla de confirmación,
**✅ Añadir**. Se añaden al final de B, en el orden de A, sin duplicar las que ya estén y sin
borrar nada. B tiene que ser una playlist tuya o colaborativa (no «Me gusta»).

**Al subir playlists (Paso 4) y al copiar canciones nunca se borra nada**; solo se borran las
copias que tú marques en *Canciones repetidas*. Si ya tienes una playlist tuya con el mismo nombre, solo
se le añaden las canciones que falten.

---

## 🔒 Privacidad

- Tus claves se guardan en el archivo `.env` de la carpeta del programa. En Mac y Linux la
  aplicación lo crea con permisos solo para tu usuario.
- Tu biblioteca, la sesión de Spotify y los resultados de la IA se guardan en la carpeta
  `data/`.
- Ninguno de los dos se sube nunca a GitHub (están en `.gitignore`).
- En los modos locales **no se envía nada** de tu música a ningún sitio. La primera vez se
  descarga el modelo local desde Hugging Face y se guarda en `data/models/`.
- Con la IA en la nube solo se envía **título, artista, año y géneros** de cada canción.
  Nada sobre ti.
- La aplicación solo es accesible desde tu propio ordenador (`127.0.0.1`), no desde tu red.

---

## 🆘 Problemas frecuentes

| Mensaje o síntoma | Solución |
| --- | --- |
| `INVALID_CLIENT: Invalid redirect URI` en Spotify | En tu app del Dashboard, la Redirect URI debe ser **exactamente** `http://127.0.0.1:8888/callback` (con `127.0.0.1`, no `localhost`). Pulsa **Save** tras añadirla. |
| «Spotify ha rechazado el Client ID o el Client Secret» | Vuelve a copiarlos desde **Settings** de tu app. El secret aparece al pulsar **View client secret**. |
| «Spotify no permite el acceso a esta cuenta» | Si la app es de otra persona, debe añadir tu email de Spotify en **Settings → User Management**. Si es tuya, comprueba que tu Premium está activo. |
| «El puerto 8888 está ocupado» | Otro programa usa ese puerto. Cierra otras copias de esta app o reinicia el ordenador. |
| «Se agotó el tiempo de espera» al conectar | Pulsa de nuevo **Conectar con Spotify** y acepta en la ventana de Spotify en menos de 3 minutos. |
| «No se pudo descargar el modelo local» | Hace falta internet solo la primera vez. Comprueba tu conexión y pulsa **Clasificar** otra vez, o usa el modo **Local rápido** mientras tanto. |
| El modo rápido deja muchas canciones sin playlist | Spotify no tiene géneros para todos los artistas. Usa el modo **Local inteligente**, que también entiende títulos y descripciones. |
| «Se ha agotado tu cuota» de la IA | Espera un rato (Gemini gratuito tiene límites por minuto y por día) y pulsa **Clasificar** otra vez: continúa donde se quedó. |
| Al borrar de «Me gusta»: «Spotify no ha dado permiso» | Borrar de «Me gusta» necesita un permiso nuevo. En el Paso 1 pulsa **Cerrar sesión de Spotify** y vuelve a conectar. |
| La ventana de inicio dice que no encuentra `uv` | La primera instalación a veces necesita reiniciar la sesión: cierra la ventana y vuelve a hacer doble clic en el archivo de inicio. |
| «La app ya está abierta» | Ya la tenías en marcha: se abre en tu navegador. Para cerrarla usa **⏻ Salir y cerrar la app**. |

Para empezar de cero, borra el archivo `.env` y la carpeta `data/` dentro de la carpeta del
programa. Si borras `data/`, el modelo local se volverá a descargar.

---

## 🛠️ Para desarrolladores

```bash
uv sync --extra dev          # o: pip install -e ".[dev]"
uv run pytest                # tests sin red: Spotify y la IA están simulados
uv run ruff check src tests
```

> Los archivos de inicio usan `uv run --frozen`: instalan exactamente lo que fija `uv.lock`.
> Si cambias dependencias en `pyproject.toml`, ejecuta `uv lock` y sube también `uv.lock`;
> si no, tus usuarios no recibirán las dependencias nuevas.

- `src/spotify_sorter/auth/`: OAuth con Spotify (token guardado en `data/.cache`).
- `src/spotify_sorter/spotify/`: descarga de la biblioteca, modelos Pydantic y subida
  (`dry_run=True` por defecto).
- `src/spotify_sorter/classifiers/`: clasificadores intercambiables sobre `BaseClassifier`:
  `rule_based` (taxonomía de géneros, década y popularidad, sin internet), `local_embeddings`
  (`paraphrase-multilingual-MiniLM-L12-v2` con sentence-transformers, en local) y `llm_cloud`
  (Gemini/OpenAI). `presets.py` define las 6 playlists recomendadas.
- `src/spotify_sorter/ai/`: proveedores Gemini/OpenAI con salida JSON estructurada,
  clasificador por lotes con caché y sugerencias de playlists.
- `src/spotify_sorter/spotify/duplicates.py`: detección de canciones repetidas (títulos
  normalizados, coletillas neutras o de versión, duración y títulos parecidos).
- `src/spotify_sorter/spotify/cleanup.py`: borrado de las copias elegidas (`dry_run=True`
  por defecto; vuelve a añadir las copias conservadas en su posición).
- `src/spotify_sorter/spotify/compare.py`: comparación de dos colecciones con el mismo
  criterio (`duplicates.compare_tracks`).
- `src/spotify_sorter/ui/`: la aplicación Streamlit.

Con `uv`, PyTorch se instala en su versión solo-CPU en Linux y Windows (ver
`[tool.uv.sources]` en `pyproject.toml`), mucho más ligera que la versión con CUDA.

Variables opcionales de `.env`:

- `GEMINI_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`: puedes tener
  varias a la vez; `AI_PROVIDER` dice cuál se usa.
- `AI_MODEL`: modelo del proveedor activo. Por defecto `gemini-3.5-flash-lite`, `gpt-5-mini`,
  `openai/gpt-oss-120b` (Groq) y `openai/gpt-5-mini` (OpenRouter).
- `SPOTIFY_SORTER_HOME`: cambia dónde se guardan `.env` y `data/`.

## Licencia

[MIT](LICENSE)
