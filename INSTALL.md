# Galerna Anon · Instalación en español

[English](README.md) · [Paquetes y sumas SHA-256](https://github.com/luckeyfaraday/galerna-anon-client/releases/tag/v0.1.1) · [Evaluación y límites](https://huggingface.co/spaces/galerna/galerna-anon-writeup)

**Empieza con datos ficticios.** El sistema puede dejar visibles nombres, rutas e identificadores, confundir personas y restaurar valores incorrectos. El proveedor de IA recibe lo que no se detecta. Si trabajas con información sensible, revisa una copia enmascarada en local antes de decidir qué compartir.

## 1. Instala el cliente

Necesitas [uv](https://docs.astral.sh/uv/getting-started/installation/) y Claude Code o Codex con tu propia sesión. En PowerShell o en una terminal de Linux, ejecuta los comandos siguientes. Esta versión se ha probado en Linux. Windows es compatible a nivel de código y macOS queda sin probar.

```sh
uv tool install --python 3.12 --torch-backend cpu "https://github.com/luckeyfaraday/galerna-anon-client/releases/download/v0.1.1/galerna_anon-0.1.1-py3-none-any.whl"
galerna-anon setup
galerna-anon serve
```

Si el sistema no encuentra el comando, ejecuta `uv tool update-shell` y abre otra terminal. La configuración descarga GLiNER y el tokenizador. Reserva varios GB de espacio. Deja abierto el proceso local.

## 2. Comprueba el servicio y elige un agente

Abre otra terminal en una carpeta de confianza. Ejecuta `galerna-anon status`. Deberías ver `"ok": true` y el modo `gliner` en la primera instalación. Esta consulta es local. Elige uno de estos comandos para iniciar una sesión.

```sh
galerna-anon run claude
galerna-anon run codex
galerna-anon run codex --api-key
```

El último comando usa la API de OpenAI en lugar de la sesión de ChatGPT. Tu proveedor puede cobrar por el uso. Los agentes iniciados directamente, las herramientas externas y las búsquedas web pueden enviar información fuera del proxy.

## 3. Herramientas MCP opcionales

Para Codex, añade esta sección una sola vez a `~/.codex/config.toml` y reinicia el agente.

```toml
[mcp_servers.galerna-anon]
command = "galerna-anon"
args = ["mcp"]
startup_timeout_sec = 30
tool_timeout_sec = 900
```

Para Claude Code, `galerna-anon install-claude` registra MCP y añade controles globales. Haz antes una copia de `~/.claude.json` y `~/.claude/settings.json`. El comando `galerna-anon install-codex` solo añade controles a `~/.codex/hooks.json`. Estos controles pueden bloquear solicitudes si el servicio está apagado.

MCP ofrece `status`, `anonymize_file`, `vault_entities` y `restore_file`. Activarlo por sí solo no redirige el tráfico. Usa una carpeta de proyecto de confianza. Las herramientas de archivo trabajan dentro de la raíz del repositorio Git o de la carpeta de trabajo si no hay repositorio. La restauración necesita un archivo de destino nuevo. Revisa los resultados y excluye del control de versiones las copias restauradas y `.galerna-anon/`.

## 4. Modelo 8B opcional

Instala e inicia [Ollama](https://ollama.com/download). Detén el servicio local antes de cambiar la configuración. La versión Q4_K_M ocupa unos 5,2 GB y necesita memoria adicional para el contexto.

```sh
galerna-anon setup --model --quant Q4_K_M
galerna-anon serve
```

Comprueba el modo en otra terminal con `galerna-anon status`. La política predeterminada usa el 8B de forma selectiva. Con el modelo configurado, puedes iniciar el servicio con `galerna-anon serve --policy strict`. Para volver temporalmente al modo ligero, usa `galerna-anon serve --mode gliner`.

## Datos locales y desinstalación

Usa un equipo de confianza con un único usuario. No expongas el puerto local 8742. Las correspondencias se guardan en texto plano. Protege las copias de seguridad y deja desactivada la captura de solicitudes. En Linux, las rutas predeterminadas son `~/.config/galerna-anon` y `~/.local/share/galerna-anon`. En Windows son `%APPDATA%\galerna-anon` y `%LOCALAPPDATA%\galerna-anon`.

Detén el servicio con Ctrl+C. El comando `galerna-anon forget` elimina de forma irreversible las correspondencias del proyecto actual. Conserva los archivos, las copias locales y los modelos. Para desinstalar, retira las entradas de MCP y los controles que añadiste y ejecuta `uv tool uninstall galerna-anon`.

La [licencia del cliente](LICENSE) permite el uso personal y empresarial interno gratuito. La redistribución y la reventa requieren permiso. Los pesos del modelo tienen su propia licencia.
