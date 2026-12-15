# Отдельный C++ потребитель

Пример подключает исходный проект через `add_subdirectory` и линкуется с публичной CMake-целью `LLM::Orchestrator`. [main.cpp](main.cpp) загружает временный `.env` по переданному пути, вызывает `CloudProvider::generate()` и `CloudProvider::stream()`, затем проверяет локальную ошибку конфигурации. Проверка ниже использует локальный HTTP-сервер из стандартной библиотеки Python. Она выполняет два запроса и не требует внешней модели или API-ключа.

## Сборка и запуск

Из корня репозитория в PowerShell или Bash выполните команды.

```
cmake -S tests/consumer -B build/consumer -G Ninja -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=OFF "-DLLM_ORCHESTRATOR_SOURCE_DIR=$PWD"
cmake --build build/consumer --target orchestrator_consumer --parallel 3
```

Для проверки нужен Python 3. Сохраните следующий код в `build/consumer/mock.py`.

```python
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import json
import subprocess
import sys

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        size = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(size))
        if request.get("stream") is True:
            body = (
                'data: {"choices":[{"delta":{"content":"streamed"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                'data: [DONE]\n\n'
            ).encode()
            content_type = "text/event-stream"
        else:
            body = json.dumps({"choices":[{"message":{"role":"assistant","content":"generated"},"finish_reason":"stop"}]}).encode()
            content_type = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass

server = HTTPServer(("127.0.0.1", 0), Handler)
thread = Thread(target=server.serve_forever, daemon=True)
thread.start()
try:
    with TemporaryDirectory(prefix="orchestrator-consumer-") as temp_dir:
        config = Path(temp_dir) / ".env"
        config.write_text(
            f"BASE_URL=http://127.0.0.1:{server.server_port}/v1\nMODEL_NAME=test-model\nAPI_KEY=\n",
            encoding="ascii",
        )
        subprocess.run([sys.argv[1], str(config)], check=True)
finally:
    server.shutdown()
    server.server_close()
    thread.join()
```

Запуск из корня репозитория в Windows, PowerShell.

```powershell
python build/consumer/mock.py ./build/consumer/orchestrator_consumer.exe
```

Запуск в Linux, Bash.

```bash
python3 build/consumer/mock.py ./build/consumer/orchestrator_consumer
```

Сервер привязывается к loopback и выбирает свободный порт. Конфигурация создаётся во временном каталоге, путь к executable и файлу передаётся Python как отдельные аргументы. `generate` получает обычный JSON, `stream` — SSE с текстовым фрагментом и `[DONE]`. Consumer завершится с кодом 0 после проверки обоих вызовов. При успешном запуске проверка ничего не выводит. Пример проверяет подключение исходников через `add_subdirectory`. Установка пакета и `find_package()` не настроены.
